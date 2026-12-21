"""Tune CUDA launches before graph capture and export measured GPU profiles."""

import argparse
import json
import logging
import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from threading import Lock

import torch
import triton
from triton.runtime.errors import OutOfResources

from .profile import SCHEMA, document, identify, lookup

_log = logging.getLogger(__name__)
_lock = Lock()
# Increment when the implementation changes without a change in shape or choices.
KERNEL_REVISION = 10
_DTYPES = {torch.float16: "fp16", torch.bfloat16: "bf16"}


class UnsupportedCandidate(Exception):
    """A candidate was rejected at launch for this layout."""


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


def _measure(run, option):
    run(option)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    for event in events:
        event.record()
        if event is not events[-1]:
            for _ in range(3):
                run(option)
    events[-1].synchronize()
    return (
        median(begin.elapsed_time(end) for begin, end in zip(events, events[1:], strict=False)) / 3
    )


def _choose(device, signature, options, run, dynamic):
    mode = _mode()
    if mode != "on":
        selected = lookup(device, signature, options, dynamic)
        if selected is not None:
            return selected
        if mode == "off":
            return options[0]
    if torch.cuda.is_current_stream_capturing():
        return None
    if dynamic is not None:
        options += dynamic.candidates()
    results = _results(device)
    selected = results.get(signature, options)
    if selected is not None:
        return selected
    timings = {}
    for option in options:
        try:
            timings[option] = _measure(run, option)
        except (OutOfResources, UnsupportedCandidate):
            continue
    if not timings:
        raise RuntimeError(f"No feasible kernel configuration for {signature}")
    best = min(timings, key=timings.get)
    results.put(signature, options, best, timings[best])
    _log.debug("Tuned %s to %s", signature, best)
    return best


_choices = {}


def dispatch(x, signature, options, run, *, trial=None, dynamic=None):
    """Check profiled launches before enumerating dynamic candidates for tuning."""
    if len(options) == 1 and dynamic is None:
        return run(options[0])
    signature = (signature[0], _DTYPES[x.dtype], *signature[1:])
    key = x.device, signature, options, dynamic
    best = _choices.get(key)
    if best is None:
        with torch.cuda.device(x.device), _lock:
            best = _choices.get(key)
            if best is None:
                best = _choose(
                    x.device, signature, options, run if trial is None else trial, dynamic
                )
                if best is not None:
                    _choices[key] = best
    return run(options[0] if best is None else best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--export", required=True, type=Path, help="New JSON profile path")
    args = parser.parse_args()
    profile = Results(torch.device(args.device)).export()
    args.export.parent.mkdir(parents=True, exist_ok=True)
    with args.export.open("x", encoding="utf8", newline="\n") as f:
        json.dump(profile, f, indent=2)
        f.write("\n")
