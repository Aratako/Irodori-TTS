"""Versioned GPU profiles shared by online tuning and offline distribution."""

import json
import os
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import torch

from ..blas import inplace_reduction

SCHEMA = 1
FIELDS = {
    "gemm": "dtype m n k version fp16_accum",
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

# cuBLASLt split-K plans append the partition count and reduction scheme.
PARAM_COUNTS = {
    "gemm": {
        "torch": 0,
        "cublas": 0,
        "cublaslt": (4, 6),
        "triton": 2,
        "triton_split": 3,
        "triton_atomic": 3,
    },
    "swiglu": {"gemm": 0, "triton": 4, "triton_tma": 4, "cutedsl": 4},
    "qkvg": {"gemm": 0, "triton": 6, "triton_tma": 6},
    "duration_readout": {"triton": 1},
    "duration_modulation": {"triton": 1, "torch": 0},
    "attention": {"triton": 3, "cutedsl": 1},
    "upsample": {"triton": 2},
    "conv": {"triton": 3},
    "decoder_residual": {"conv": 0, "cutedsl": 0},
    "qk": {"triton": 0, "cutedsl": 1},
    "snake": {"triton": 0, "cutedsl": 1},
}


@dataclass(frozen=True)
class Device:
    name: str
    sm: tuple[int, int]
    multiprocessors: int


@cache
def identify(device):
    p = torch.cuda.get_device_properties(device)
    return Device(p.name.removeprefix("NVIDIA "), (p.major, p.minor), p.multi_processor_count)


def uses_atomics(backend, param):
    return backend == "triton_atomic" or (backend == "cublaslt" and inplace_reduction(param))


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
    if (
        not isinstance(param, list)
        or len(param) not in (count if isinstance(count, tuple) else (count,))
        or any(type(v) is not int or not 0 <= v < 2**31 for v in param)
    ):
        raise ValueError(f"Expected {count} integer parameters for {op}/{backend}")
    if backend == "cublaslt":
        if len(param) == 6 and (param[4] < 2 or param[5] not in (1, 2, 4)):
            raise ValueError("Invalid cuBLASLt split count or reduction scheme")
        if type(when.get("version")) is not int or when["version"] <= 0:
            raise ValueError("cuBLASLt requires an exact library version")
        if "dtype" not in when or "fp16_accum" not in when:
            raise ValueError("cuBLASLt requires explicit dtype and fp16_accum")
        if when["dtype"] == "bf16" and when["fp16_accum"]:
            raise ValueError("BF16 projections require FP32 accumulation")
    elif "version" in when:
        raise ValueError("Only cuBLASLt algorithms are pinned to a library version")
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
def lookup(device, signature, options=None, dynamic=None):
    gpu = identify(device)
    values = dimensions(signature)
    op = signature[0]
    for profiles in _profiles():
        for rule in profiles.get(gpu, {}).get(op, ()):
            if all(_matches(values[k], v) for k, v in rule["when"].items()):
                choice = (rule["backend"], tuple(rule["param"]))
                if (
                    options is None
                    or choice in options
                    or (dynamic is not None and dynamic.supports(choice))
                ):
                    return choice
    return None


def document(gpu, environment, entries):
    rules = {}
    for signature, (backend, param) in entries:
        op = signature[0]
        rule = {"when": dimensions(signature), "backend": backend, "param": list(param)}
        if backend != "cublaslt":
            rule["when"].pop("version", None)
        _validate(op, rule)
        rules.setdefault(op, []).append(rule)
    if "gemm" in rules:
        # Aligned and unaligned inputs can have the same shape. Keep their
        # version-specific plans ahead of the general fallback on export.
        rules["gemm"].sort(key=lambda row: row["backend"] != "cublaslt")
    if not rules:
        raise ValueError("No measured configurations for this device and software stack")
    return {"schema": SCHEMA, "device": asdict(gpu), "environment": environment, "rules": rules}
