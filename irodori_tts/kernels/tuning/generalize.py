"""Turn exact measurements into ordered schema-v1 rules for nearby shapes."""

from collections import Counter, defaultdict

from .profile import _validate

# Keep the weight geometry, arithmetic mode and layout in separate groups.
# Batch changes the number of independent decoder rows, not their strides.
_ATTENTION = ("attention", "int8_attention", "mx_attention")
_AXIS = {
    "mxfp8": "m",
    "w4a8": "m",
    "mx_swiglu": "rows",
    "mx_mlp": "m",
    "int8_attention": "time",
    "mx_attention": "time",
    "mx_center": "time",
    "mx_pointwise": "time",
    "mx_decoder": "time",
    "w4a8_decoder": "time",
    "gemm": "m",
    "swiglu": "m",
    "qkvg": "m",
    "qk": "rows",
    "duration_readout": "rows",
    "attention": "time",
    "snake": "rows",
    "conv": "time",
    "decoder_residual": "time",
    "upsample": "time",
}


def _rule(when, choice):
    backend, param = choice
    return {"when": when, "backend": backend, "param": list(param)}


def _intervals(axis, when, points):
    """Bisect the gaps between samples, merging neighbors with the same winner."""
    ordered = sorted(points)
    winners = [points[size].most_common(1)[0][0] for size in ordered]
    low = None
    for i, choice in enumerate(winners):
        if i + 1 < len(ordered) and choice == winners[i + 1]:
            continue
        high = (ordered[i] + ordered[i + 1]) // 2 if i + 1 < len(ordered) else None
        bounds = {} if low is None and high is None else {axis: [low, high]}
        yield _rule({**when, **bounds}, choice)
        if high is not None:
            low = high + 1


def _fallbacks(op, when):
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
    elif op == "w4a8_decoder" and when["c"] == 96 and when["restore"]:
        yield "cutedsl", (128,)
    elif op in ("mxfp8", "w4a8", "w4a8_decoder"):
        yield "cutedsl", (64,)
    elif op == "mx_swiglu":
        yield "triton", ()
    elif op in _ATTENTION:
        yield "triton", (64, 4, 3)


def _generalize(op, rules):
    if op not in _AXIS:
        return rules
    axis = _AXIS[op]
    groups = defaultdict(lambda: defaultdict(Counter))
    batches = defaultdict(lambda: defaultdict(Counter))
    exact = []
    for rule in rules:
        fields = rule["when"].copy()
        size = fields.pop(axis)
        choice = (rule["backend"], tuple(rule["param"]))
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
        if any(("cudnn", ()) in p for p in points.values()):
            tile = (64, 64) if op == "upsample" else (64, 32, 32)
            output.append(_rule(when, ("triton", tile)))
        if op == "attention" and any(("cutedsl", (32,)) in p for p in points.values()):
            output.append(_rule(when, ("cutedsl", (32,))))
        for choice in _fallbacks(op, when):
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
    return {
        **profile,
        "rules": {
            op: _gemms(rules) if op == "gemm" else _generalize(op, rules)
            for op, rules in profile["rules"].items()
        },
    }
