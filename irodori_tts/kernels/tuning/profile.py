"""Versioned GPU profiles shared by online tuning and offline distribution."""

import json
import os
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import torch

SCHEMA = 1
FIELDS = {
    "gemm": "dtype m n k fp16_accum",
    "swiglu": "dtype m fp16_accum",
    "qkvg": "dtype m fp16_accum",
    "duration_readout": "dtype rows d",
    "duration_modulation": "dtype n",
    "attention": "dtype batch time length heads encoder fp16_accum",
    "upsample": "dtype batch time c stride wide",
    "conv": "dtype batch time c dilation pointwise wide",
    "decoder_residual": "dtype batch time c dilation wide",
    "qk": "dtype rows",
    "snake": "dtype rows c biased",
}

PARAM_COUNTS = {
    "gemm": {
        "torch": 0,
        "cublas": 0,
        "cutedsl": 6,
        "cutedsl_tma": 8,
        "triton": 2,
        "triton_split": 3,
        "triton_atomic": 3,
    },
    "swiglu": {"gemm": 0, "triton": 4, "triton_tma": 4, "cutedsl": 4, "cutedsl_tma": 8},
    "qkvg": {"gemm": 0, "triton": 6, "triton_tma": 6, "cutedsl": 6},
    "duration_readout": {"triton": 1},
    "duration_modulation": {"triton": 1, "torch": 0},
    "attention": {"triton": 3, "cutedsl": 1},
    "upsample": {"triton": 2, "cudnn": 0},
    "conv": {"triton": 3, "cudnn": 0},
    "decoder_residual": {"conv": 0, "cutedsl": 0},
    "qk": {"triton": 0, "cutedsl": 1},
    "snake": {"triton": 0, "cutedsl": 1},
}

# These kernels can visit either axis first without changing the tile.
_ORDERED = {
    "gemm": ("triton", "cutedsl", "cutedsl_tma"),
    "qkvg": ("cutedsl",),
    "swiglu": ("cutedsl", "cutedsl_tma"),
}


@cache
def projection_options(op, options, orders):
    """Expand only the tiles whose traversal is selectable."""
    if orders == (0,):
        return options
    result = []
    for backend, tile in options:
        if backend in _ORDERED[op]:
            result.extend((backend, (*tile, order)) for order in orders)
        elif op == "swiglu" and backend in ("triton", "triton_tma") and tile[-1] == 0:
            # Triton already encodes traversal in its row grouping parameter.
            result.extend((backend, (*tile[:-1], order)) for order in orders)
        else:
            result.append((backend, tile))
    return tuple(dict.fromkeys(result))


def split_order(op, choice):
    backend, tile = choice
    if backend in _ORDERED[op] and len(tile) > PARAM_COUNTS[op][backend]:
        return tile[:-1], bool(tile[-1])
    return tile, False


@dataclass(frozen=True)
class Device:
    name: str
    sm: tuple[int, int]
    multiprocessors: int


@cache
def identify(device):
    p = torch.cuda.get_device_properties(device)
    return Device(p.name.removeprefix("NVIDIA "), (p.major, p.minor), p.multi_processor_count)


def dimensions(signature):
    op, *shape = signature
    return dict(zip(FIELDS[op].split(), shape, strict=True))


def _matches(value, condition):
    if isinstance(condition, list):
        lo, hi = condition
        return type(value) is int and (lo is None or value >= lo) and (hi is None or value <= hi)
    return type(value) is type(condition) and value == condition


def _validate(op, rule):
    fields = FIELDS[op].split()
    if not isinstance(rule, dict) or set(rule) != {"when", "backend", "param"}:
        raise ValueError(f"Expected when, backend and param for {op}")
    when, backend, param = rule["when"], rule["backend"], rule["param"]
    if not isinstance(when, dict) or when.keys() - set(fields):
        raise ValueError(f"Invalid match fields for {op}")
    for key, test in when.items():
        if key == "dtype":
            if test not in ("fp16", "bf16"):
                raise ValueError("Expected fp16 or bf16")
        elif key in ("fp16_accum", "encoder", "wide", "pointwise", "biased"):
            if type(test) is not bool:
                raise ValueError(f"Expected a boolean for {key}")
        elif isinstance(test, list):
            lo, hi = test
            if any(v is not None and type(v) is not int for v in test):
                raise ValueError("Expected integer range bounds")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError("Reversed range")
        elif type(test) not in (int, bool):
            raise ValueError("Expected an integer, boolean or range")
    if backend not in PARAM_COUNTS[op]:
        raise ValueError(f"Unknown backend {backend!r} for {op}")
    count = PARAM_COUNTS[op][backend]
    ordered = backend in _ORDERED.get(op, ())
    if (
        not isinstance(param, list)
        or (
            len(param) != count
            and not (ordered and len(param) == count + 1 and param[-1] in (0, 1))
        )
        or any(type(v) is not int or not 0 <= v < 2**31 for v in param)
    ):
        raise ValueError(f"Expected {count} integer parameters for {op}/{backend}")
    if backend in ("triton_split", "triton_atomic") and param[2] < 2:
        raise ValueError("Split-K requires at least two partitions")


def read_profile(path):
    try:
        doc = json.loads(path.read_text(encoding="utf8"))
        if doc["schema"] != SCHEMA:
            raise ValueError("Unknown schema version")
        gpu = doc["device"]
        device = Device(gpu["name"], tuple(gpu["sm"]), gpu["multiprocessors"])
        if (
            not isinstance(device.name, str)
            or not device.name
            or len(device.sm) != 2
            or any(type(v) is not int or v < 0 for v in device.sm)
            or type(device.multiprocessors) is not int
            or device.multiprocessors < 1
        ):
            raise ValueError("Invalid device")
        rules = doc["rules"]
        if not isinstance(rules, dict) or not rules:
            raise ValueError("Missing rules")
        for op, rows in rules.items():
            if op not in FIELDS or not isinstance(rows, list) or not rows:
                raise ValueError(f"Invalid operation {op}")
            for row in rows:
                _validate(op, row)
                row["when"].setdefault("dtype", "fp16")
        return device, rules
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid profile {path}: {exc}") from exc


def registry(directory):
    if not directory.is_dir():
        raise ValueError(f"Missing tuning profile directory {directory}")
    result = {}
    for path in sorted(directory.glob("*.json")):
        device, rules = read_profile(path)
        if device in result:
            raise ValueError(f"Duplicate profile for {device} in {directory}")
        result[device] = rules
    return result


@cache
def _profiles():
    bundled = registry(Path(__file__).with_name("profiles"))
    directory = os.getenv("IRODORI_TUNING_DIR")
    custom = registry(Path(directory)) if directory else {}
    return custom, bundled


@cache
def lookup(device, signature, options=None):
    gpu = identify(device)
    values = dimensions(signature)
    op = signature[0]
    for profiles in _profiles():
        for rule in profiles.get(gpu, {}).get(op, ()):
            if all(_matches(values[k], v) for k, v in rule["when"].items()):
                choice = (rule["backend"], tuple(rule["param"]))
                if options is None or choice in options:
                    return choice
                # Keep the profiled tile when an open-ended rule crosses the
                # cache boundary or leaves the traversal order unspecified.
                backend, tile = choice
                if backend in _ORDERED.get(op, ()):
                    base, _ = split_order(op, choice)
                    for candidate in options:
                        if candidate[0] == backend and split_order(op, candidate)[0] == base:
                            return candidate
                elif op == "swiglu" and backend in ("triton", "triton_tma") and tile[-1] == 0:
                    column_first = (backend, (*tile[:-1], 1))
                    if column_first in options:
                        return column_first
    return None


def document(gpu, environment, entries):
    rules = {}
    for signature, (backend, param) in entries:
        op = signature[0]
        rule = {"when": dimensions(signature), "backend": backend, "param": list(param)}
        _validate(op, rule)
        rules.setdefault(op, []).append(rule)
    if not rules:
        raise ValueError("No measured configurations for this device and software stack")
    return {"schema": SCHEMA, "device": asdict(gpu), "environment": environment, "rules": rules}
