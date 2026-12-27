"""Turn exact measurements into ordered schema-v1 rules for nearby shapes."""

from collections import Counter, defaultdict

from . import (
    HOPPER_GLU_LIMITS,
    HOPPER_LONG_PAGED,
    SM10X_CLUSTER_TILE,
    SM10X_SINGLE_LIMITS,
    SM10X_SINGLE_TILES,
    SM10X_WIDE_MIN,
)
from .profile import _validate

# Keep the weight geometry, arithmetic mode and layout in separate groups.
# Batch changes the number of independent decoder rows, not their strides.
_ATTENTION = ("attention", "paged_attention", "int8_attention", "mx_attention")
_AXIS = {
    "mxfp8": "m",
    "mx_swiglu": "rows",
    "mx_mlp": "m",
    "int8_attention": "time",
    "mx_attention": "time",
    "mx_center": "time",
    "mx_pointwise": "time",
    "mx_decoder": "time",
    "gemm": "m",
    "swiglu": "m",
    "qkvg": "m",
    "qk": "rows",
    "modulated_rms": "rows",
    "duration_readout": "rows",
    "attention": "time",
    "paged_attention": "time",
    "snake": "rows",
    "conv": "time",
    "decoder_residual": "time",
    "upsample": "time",
}


def _rule(when, choice):
    backend, param = choice
    return {"when": when, "backend": backend, "param": list(param)}


def _ranges(axes, when, points, low=None, upper=None):
    """Bisect the gaps between samples, merging neighbors with the same winner."""
    ordered = sorted(points)
    for i, size in enumerate(ordered):
        choice = points[size]
        if i + 1 < len(ordered) and choice == points[ordered[i + 1]]:
            continue
        high = (size + ordered[i + 1]) // 2 if i + 1 < len(ordered) else upper
        bounds = {} if low is None and high is None else {axes[0]: [low, high]}
        if len(axes) == 1:
            yield _rule({**when, **bounds}, choice)
        else:
            yield from _ranges(axes[1:], {**when, **bounds}, choice)
        if high is not None:
            low = high + 1


def _intervals(axis, when, points):
    winners = {size: votes.most_common(1)[0][0] for size, votes in points.items()}
    return _ranges((axis,), when, winners)


def _bounded_ranges(rules, axes, limits):
    # Never interpolate across a boundary where the eligible tiles change.
    cutoffs = (*limits, None)
    groups = defaultdict(dict)
    for rule in rules:
        fields = rule["when"].copy()
        sizes = [fields.pop(axis) for axis in axes]
        low = None
        for upper in cutoffs:
            if upper is None or sizes[0] <= upper:
                break
            low = upper + 1
        points = groups[tuple(fields.items()), low, upper]
        for size in sizes[:-1]:
            points = points.setdefault(size, {})
        points[sizes[-1]] = (rule["backend"], tuple(rule["param"]))

    for (key, low, upper), points in groups.items():
        yield from _ranges(axes, dict(key), points, low, upper)


def _fallbacks(op, when, sm10x):
    # Determinism and optional packages can restrict the available backends.
    if op == "gemm":
        if when["fp16_accum"]:
            yield "cublas", ()
        yield "torch", ()
        yield "triton", (64, 64)
    elif op in ("swiglu", "qkvg", "mx_mlp"):
        yield "gemm", ()
    elif op == "decoder_residual":
        yield "conv", ()
    elif op in ("qk", "snake"):
        yield "triton", ()
    elif op == "mxfp8":
        yield "cutedsl", (3,) if sm10x else (64,)
    elif op == "mx_swiglu":
        yield "triton", ()
    elif op in _ATTENTION:
        yield "triton", (64, 4, 3)


def _generalize(op, rules, *, hopper=False, sm10x=False):
    if op not in _AXIS:
        return rules
    if hopper and op == "swiglu":
        return list(_bounded_ranges(rules, ("m",), HOPPER_GLU_LIMITS))
    if hopper and op == "paged_attention":
        # Preserve batch and gate layout. Within each query bucket, pick the
        # closest key capacity, then packed capacity, not a majority tile.
        axes = ("time", "length", "tokens")
        return list(_bounded_ranges(rules, axes, (HOPPER_LONG_PAGED - 1,)))
    if sm10x and op in SM10X_SINGLE_LIMITS:
        limits = SM10X_SINGLE_LIMITS[op]
        output = list(_bounded_ranges(rules, ("m",), (*limits, SM10X_WIDE_MIN - 1)))
        # Single-candidate launches bypass timing. Cover them and any brackets
        # omitted by a partial sweep without offering a non-native GEMM.
        modes = dict.fromkeys((r["when"]["dtype"], r["when"]["fp16_accum"]) for r in rules)
        for dtype, half in modes:
            when = {"dtype": dtype, "fp16_accum": half}
            for bounds, tile in (
                ([None, limits[0]], SM10X_SINGLE_TILES[0]),
                ([limits[0] + 1, None], SM10X_CLUSTER_TILE),
            ):
                fallback = _rule({**when, "m": bounds}, ("sm10x_cute", tile))
                if fallback not in output:
                    output.append(fallback)
        return output
    axis = _AXIS[op]
    groups = defaultdict(lambda: defaultdict(Counter))
    batches = defaultdict(lambda: defaultdict(Counter))
    exact = []
    for rule in rules:
        fields = rule["when"].copy()
        size = fields.pop(axis)
        choice = (rule["backend"], tuple(rule["param"]))
        if op == "paged_attention":
            fields.pop("tokens")
        if op in _ATTENTION:
            fields.pop("length")
            votes = batches[tuple(fields.items())][size]
            votes[choice] += 1
            exact.append((rule, votes, choice))
        if axis == "time":
            fields.pop("batch")
        key = tuple(fields.items())
        groups[key][size][choice] += 1
        if op not in _ATTENTION:
            exact.append((rule, groups[key][size], None))

    # The interval for this batch already handles the most frequent choice.
    # Keep exact exceptions for contexts with a different winner.
    output = [
        rule
        for rule, votes, choice in exact
        if len(votes) > 1 and (choice is None or choice != votes.most_common(1)[0][0])
    ]
    for key, points in batches.items():
        output.extend(_intervals(axis, dict(key), points))
    for key, points in groups.items():
        when = dict(key)
        for rule in _intervals(axis, when, points):
            # HGEMM wins still bound neighboring tiles. The group fallback
            # covers those gaps and machines without the winning backend.
            if op == "gemm" and when["fp16_accum"] and rule["backend"] == "cublas":
                continue
            output.append(rule)
        # The portable Triton launches aren't candidates for native Hopper tiles.
        if not hopper and any(("cudnn", ()) in p for p in points.values()):
            tile = (64, 64) if op == "upsample" else (64, 32, 32)
            output.append(_rule(when, ("triton", tile)))
        if op == "paged_attention" and any(("cutedsl", (32,)) in p for p in points.values()):
            output.append(_rule(when, ("cutedsl", (32,))))
        if hopper and op == "snake":
            continue
        for choice in _fallbacks(op, when, sm10x):
            fallback = _rule(when, choice)
            if fallback not in output:
                output.append(fallback)
    for rule in output:
        _validate(op, rule)
    return output


def _gemms(rules):
    # An atomic winner and its deterministic alternative cover the same shape.
    # Interpolate both against the same neighbors so their boundaries agree.
    def atomic(rule):
        return rule["backend"] == "triton_atomic"

    def shape(rule):
        return tuple(rule["when"][k] for k in ("dtype", "m", "n", "k", "fp16_accum"))

    paired = {shape(r) for r in rules if atomic(r)} & {shape(r) for r in rules if not atomic(r)}
    if not paired:
        return _generalize("gemm", rules)
    unrestricted = [r for r in rules if atomic(r) or shape(r) not in paired]
    fixed = [r for r in rules if not atomic(r) or shape(r) not in paired]
    overrides = [r for r in _generalize("gemm", unrestricted) if atomic(r)]
    return overrides + _generalize("gemm", fixed)


def generalize(profile):
    """Build ranges from an exact export without changing the measurements."""
    sm = tuple(profile["device"]["sm"])
    return {
        **profile,
        "rules": {
            op: _gemms(rules)
            if op == "gemm"
            else _generalize(op, rules, hopper=sm == (9, 0), sm10x=sm[0] == 10)
            for op, rules in profile["rules"].items()
        },
    }
