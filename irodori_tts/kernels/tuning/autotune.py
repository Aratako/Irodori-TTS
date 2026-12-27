"""Tune CUDA launches before graph capture and export measured GPU profiles."""

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import asdict
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from itertools import cycle
from pathlib import Path
from statistics import median
from threading import RLock

import torch
import triton
from triton.runtime.errors import OutOfResources

from ..flash import is_hopper
from .profile import SCHEMA, document, identify, lookup

_log = logging.getLogger(__name__)
# Timing separate GEMM and SwiGLU launches can itself tune the GEMM.
_lock = RLock()
# Increment when the implementation changes without a change in shape or choices.
KERNEL_REVISION = 31
_DTYPES = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float8_e4m3fn: "mxfp8"}


@cache
def _mode():
    mode = os.getenv("IRODORI_AUTOTUNE", "auto").lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError("IRODORI_AUTOTUNE must be auto, on or off")
    return mode


@cache
def _environment():
    try:
        cutlass = version("nvidia-cutlass-dsl")
    except PackageNotFoundError:
        cutlass = None
    return {
        "schema": SCHEMA,
        "revision": KERNEL_REVISION,
        "platform": sys.platform,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "cutlass": cutlass,
    }


def _key(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


class Results:
    """SQLite serializes updates from independent inference workers."""

    def __init__(self, device):
        self.gpu = identify(device)
        self.environment = _environment()
        self.scope = _key((asdict(self.gpu), self.environment))
        self.path = Path(
            os.getenv("IRODORI_TUNING_CACHE", Path.home() / ".cache" / "irodori" / "tuning.sqlite3")
        )
        self.enabled = True

    def _query(self, sql, *args):
        if not self.enabled:
            return []
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS results (
                    scope TEXT, signature TEXT, candidates TEXT, choice TEXT, milliseconds REAL,
                    PRIMARY KEY(scope, signature, candidates))""")
                return db.execute(sql, (self.scope, *args)).fetchall()
        except (OSError, sqlite3.Error) as exc:
            self.enabled = False
            _log.warning("Using memory only. Cannot access %s (%s)", self.path, exc)
            return []

    def get(self, signature, options):
        rows = self._query(
            "SELECT choice FROM results WHERE scope=? AND signature=? AND candidates=?",
            _key(signature),
            _key(options),
        )
        if rows:
            return next((v for v in options if _key(v) == rows[0][0]), None)
        return None

    def put(self, signature, options, choice, milliseconds):
        self._query(
            "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?)",
            _key(signature),
            _key(options),
            _key(choice),
            milliseconds,
        )

    def export(self):
        rows = self._query(
            "SELECT signature, choice FROM results WHERE scope=? ORDER BY signature, rowid DESC"
        )
        entries = [(json.loads(sig), json.loads(choice)) for sig, choice in rows]
        return document(self.gpu, self.environment, entries)


@cache
def _results(device):
    return Results(device)


class ProjectionTrial:
    """Rotate through layer-sized weights when timing short GEMMs."""

    def __init__(self, run, weight, rows):
        self.run = run
        self.weight = weight
        self.rows = rows
        self.weights = None
        self.repeats = 8

    def _prepare(self):
        weight = self.weight
        tensors = weight if isinstance(weight, tuple) else (weight,)
        size = sum(t.nbytes for t in tensors)
        if (
            self.rows > 512
            or not size
            or any(t.nbytes % 256 or t.data_ptr() % 256 for t in tensors)
        ):
            return (weight,)
        # Consecutive DiT blocks read different weights. Reusing a single
        # matrix in L2 overestimates the benefit of parallel K partitions.
        props = torch.cuda.get_device_properties(tensors[0].device)
        target = min(2 * props.L2_cache_size, 128 << 20)
        count = min(48, target // size)
        if count < 2 or torch.cuda.mem_get_info(tensors[0].device)[0] < target + (256 << 20):
            return (weight,)
        # Move E8M0 scales with their matrix.
        copies = []
        for tensor in tensors:
            data = tensor.detach().view(torch.uint8)
            copies.append(data.expand(count, *data.shape).contiguous().view(tensor.dtype).unbind())
        self.repeats = count
        return tuple(zip(*copies, strict=True)) if isinstance(weight, tuple) else copies[0]

    def __call__(self, option):
        if self.weights is None:
            self.weights = cycle(self._prepare())
        return self.run(option, next(self.weights))


def _time_launches(launch):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    for event in events:
        event.record()
        if event is not events[-1]:
            for _ in range(3):
                launch()
    events[-1].synchronize()
    return (
        median(begin.elapsed_time(end) for begin, end in zip(events, events[1:], strict=False)) / 3
    )


@cache
def _timing_resources(device):
    # Trials run serially under the tuning lock and complete before returning.
    # Separate pools would reserve a waveform-sized workspace per decoder
    # candidate. The allocator cannot reclaim retired pools during capture.
    stream = torch.cuda.Stream(device=device)
    # The allocator retires a pool when its last captured graph is destroyed.
    with torch.cuda.stream(stream):
        owner = torch.cuda.CUDAGraph()
        owner.capture_begin(capture_error_mode="thread_local")
        try:
            torch.zeros(1, device=device)
        finally:
            owner.capture_end()
    return stream, owner


def _measure(run, option, *, rows=None, repeats=None):
    if isinstance(run, ProjectionTrial):
        rows = run.rows
    if rows is None and repeats is None:
        run(option)
        return _time_launches(lambda: run(option))

    # Small GEMMs can finish faster than a Python dispatch. Include
    # initialization and reduction kernels in every replay of a split plan.
    stream, owner = _timing_resources(torch.cuda.current_device())
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(option)
        if rows is not None:
            # A single large projection already amortizes graph replay overhead.
            repeats = run.repeats if isinstance(run, ProjectionTrial) else 8
            if rows >= 8192:
                repeats = 1
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=owner.pool(), capture_error_mode="thread_local")
        try:
            for _ in range(repeats):
                run(option)
        finally:
            graph.capture_end()
        graph.replay()
        return _time_launches(graph.replay) / repeats


def _choose(device, signature, options, run):
    mode = _mode()
    if mode != "on":
        selected = lookup(device, signature, options)
        if selected is not None:
            return selected
        if mode == "off":
            return options[0]
    if torch.cuda.is_current_stream_capturing():
        return None
    results = _results(device)
    selected = results.get(signature, options)
    if selected is not None:
        return selected
    timings = {}
    decoder = signature[0] in ("conv", "upsample", "decoder_residual", "snake") and any(
        backend in ("cutedsl", "sm90_cute", "sm10x_cute") for backend, _ in options
    )
    for option in options:
        try:
            if isinstance(run, ProjectionTrial) or signature[0] in (
                "gemm",
                "swiglu",
                "qkvg",
                "mx_swiglu",
            ):
                timings[option] = _measure(run, option, rows=signature[2])
            elif signature[0] in ("int8_attention", "mx_attention"):
                timings[option] = _measure(run, option, rows=signature[2] * signature[3])
            elif signature[0] == "modulated_rms" or (
                signature[0] == "paged_attention" and is_hopper(device)
            ):
                timings[option] = _measure(run, option, repeats=8)
            elif decoder:
                timings[option] = _measure(run, option, repeats=3)
            else:
                timings[option] = _measure(run, option)
        except OutOfResources:
            continue
        except torch.cuda.OutOfMemoryError:
            # A cuDNN trial can need an additional full-length activation and workspace.
            if option[0] != "cudnn":
                raise
            _log.debug("Skipping cuDNN for %s due to insufficient memory", signature)
    if not timings:
        raise RuntimeError(f"No feasible kernel configuration for {signature}")
    best = min(timings, key=timings.get)
    results.put(signature, options, best, timings[best])
    _log.debug("Tuned %s to %s", signature, best)
    return best


_choices = {}


def measurements(device):
    return [(sig, choice) for (gpu, sig, _), choice in _choices.items() if gpu == device]


def dispatch(x, signature, options, run, *, trial=None):
    with torch.cuda.device(x.device):
        if len(options) == 1:
            return run(options[0])
        signature = (signature[0], _DTYPES[x.dtype], *signature[1:])
        key = x.device, signature, options
        best = _choices.get(key)
        if best is None:
            with _lock:
                best = _choices.get(key)
                if best is None:
                    best = _choose(x.device, signature, options, run if trial is None else trial)
                    if best is not None:
                        _choices[key] = best
        return run(options[0] if best is None else best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--tune",
        choices=("quick", "full", "mx-quick", "mx-full"),
        help="Measure v5 Small kernels and export range rules",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        nargs="+",
        action="extend",
        metavar="N",
        help="Model batch sizes before guidance expansion (default: 1)",
    )
    parser.add_argument(
        "--generalize", action="store_true", help="Extend cached measurements to nearby shapes"
    )
    parser.add_argument("--export", required=True, type=Path, help="New JSON profile path")
    args = parser.parse_args()
    if args.batch_size and not args.tune:
        parser.error("--batch-size requires --tune")
    batches = tuple(sorted(set(args.batch_size or (1,))))
    if batches[0] < 1:
        parser.error("--batch-size must be positive")
    if args.export.exists():
        parser.error(f"Output already exists: {args.export}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.version.cuda or not torch.cuda.is_available():
        parser.error("CUDA is required for tuning profiles")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    start = time.perf_counter()
    if args.tune:
        if args.tune.startswith("mx-"):
            from .mx_sweep import run
        else:
            from .sweep import run

        # A sweep should be reproducible with profiles installed, even when
        # the user's inference environment normally disables tuning.
        os.environ["IRODORI_AUTOTUNE"] = "on"
        _mode.cache_clear()
        _choices.clear()
        run(device, args.tune.endswith("full"), batches)
        # Export only the requested workload. The database may also contain
        # unrelated requests or measurements for different candidate lists.
        results = _results(device)
        # The packed decoder also measures FP16 projections of window means.
        profile = document(results.gpu, results.environment, measurements(device))
    else:
        profile = Results(device).export()
    measured = {op: len(rules) for op, rules in profile["rules"].items()}
    if args.tune or args.generalize:
        from .generalize import generalize

        profile = generalize(profile)
    args.export.parent.mkdir(parents=True, exist_ok=True)
    with args.export.open("x", encoding="utf8", newline="\n") as f:
        json.dump(profile, f, indent=2)
        f.write("\n")
    print(f"{'Operation':24} {'Measured':>9} {'Rules':>8}")
    for op, rules in sorted(profile["rules"].items()):
        print(f"{op:24} {measured[op]:9} {len(rules):8}")
    count = sum(map(len, profile["rules"].values()))
    print(
        f"Wrote {count} rules from {sum(measured.values())} measurements to {args.export} in {time.perf_counter() - start:.1f} s"
    )
