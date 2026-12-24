"""Calibrate E2M1 weights with one E8M0 scale per 32 values for v5 Small or DACVAE."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import save_file
from triton.language.extra.cuda import libdevice

from irodori_tts.mx_weights import decoder_layers

from . import calibrate_w8a8
from .calibrate_mxfp8 import calibration_setup, collect, error, projections
from .calibration import calibration_output, fingerprint
from .emulation import mx
from .packing import runtime_tensors


@triton.jit
def _quant(W, H, Q, rows, K: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1)
    d = tl.arange(0, 32)
    idx = i[:, None] * K + j * 32 + d[None, :]
    x = tl.load(W + idx, i[:, None] < rows, 0.0).to(tl.float32)
    if H is not None:
        h = tl.load(H + j * 1024 + d[:, None] * 32 + d[None, :])
    peak = tl.max(tl.abs(x), 1)
    exp = tl.ceil(tl.log2(tl.maximum(peak / 6.0, 2.0**-23)))
    result = tl.full((B, 32), 0.0, tl.float32)
    best = tl.full((B,), float("inf"), tl.float32)
    # Smaller exponents trade clipping at the block maximum for finer steps.
    for step in tl.static_range(1 if H is None else 3):
        s = tl.exp2(tl.maximum(exp - step, -23.0))[:, None]
        a = tl.abs(x) / s
        v = tl.where(
            a < 2.0,
            libdevice.rint(a * 2.0) * 0.5,
            tl.where(a < 4.0, libdevice.rint(a), tl.minimum(6.0, libdevice.rint(a * 0.5) * 2.0)),
        )
        q = tl.where(x < 0, -v, v) * s
        if H is None:
            result = q
        else:
            delta = (q - x).to(tl.float16)
            loss = tl.sum(tl.dot(delta, h) * delta.to(tl.float32), 1)
            result = tl.where((loss < best)[:, None], q, result)
            best = tl.minimum(loss, best)
    tl.store(Q + idx, result, i[:, None] < rows)


def quant(w, h=None):
    n, k = w.shape
    assert w.is_contiguous() and k % 32 == 0
    q = torch.empty_like(w)
    _quant[(triton.cdiv(n, 64), k // 32)](w, h, q, n, k, 64)
    return q


@triton.jit
def _round_group(Q, Grad, Gram, Length, K: tl.constexpr, B: tl.constexpr):
    # Adjust the largest beneficial coordinate first. Each change updates
    # the gradient for all 32 neighbors using one row of the local Gram matrix.
    row = tl.program_id(0) * B + tl.arange(0, B)
    d = tl.arange(0, 32)
    offset = row[:, None] * K + d[None, :]
    v = tl.load(Q + offset).to(tl.float32)
    grad = tl.load(Grad + row[:, None] * 32 + d[None, :]).to(tl.float32)
    length = tl.load(Length + d).to(tl.float32)
    diag = tl.load(Gram + d * (K + 1)).to(tl.float32)
    peak = tl.max(tl.abs(v), 1)
    s = tl.exp2(tl.ceil(tl.log2(tl.maximum(peak / 6.0, 2.0**-23))))[:, None]
    for _ in range(10):
        target = (v + grad / (length * diag)[None, :]) / s
        a = tl.abs(target)
        value = tl.where(
            a < 2.0,
            libdevice.rint(2 * a) * 0.5,
            tl.where(a < 4.0, libdevice.rint(a), tl.minimum(6.0, libdevice.rint(a * 0.5) * 2.0)),
        )
        proposal = tl.where(target < 0.0, -value, value) * s
        delta = (proposal - v) * length[None, :]
        gain = delta * (2.0 * grad - delta * diag[None, :])
        idx = tl.argmax(gain, 1)
        pick = (d[None, :] == idx[:, None]) & (gain > 0.0)
        change = tl.sum(tl.where(pick, delta, 0.0), 1)
        v = tl.where(pick, proposal, v)
        h = tl.load(Gram + idx[:, None] * K + d[None, :]).to(tl.float32)
        grad -= change[:, None] * h
    tl.store(Q + offset, v)


def refine(w, x, scale, *, polish=False):
    """Update 32-channel groups against the residual of the entire projection."""
    xq = mx(x, scale)
    length = xq.norm(dim=0).clamp_min(1.0e-4)
    z = xq / length
    gram = z.T @ z
    gram.diagonal().add_(0.12)
    target = w * scale
    cross = ((x / scale - xq) / length).T @ z
    offset = (target * length) @ cross
    groups = xq.reshape(len(xq), -1, 32).transpose(0, 1)
    groups = groups / groups.abs().amax((1, 2), keepdim=True).clamp_min(1.0e-5)
    h = groups.transpose(1, 2) @ groups
    diag = h.diagonal(dim1=1, dim2=2)
    diag.add_(diag.mean(1, True) * 0.02 + 1.0e-4)
    q = quant(target, h)
    result = q.clone()
    diff = (target - q) * length
    for start in range(0, w.size(1), 32):
        j = slice(start, start + 32)
        grad = diff @ gram[:, j].contiguous() + offset[:, j]
        trial = result[:, j] + 0.75 * grad / length[j]
        proposal = quant(trial.contiguous(), h[start // 32])
        delta = (proposal - result[:, j]) * length[j]
        change = (delta * (delta @ gram[j, j] - 2 * grad)).sum(1, True)
        result[:, j] = torch.where(change < 0, proposal, result[:, j])
        diff[:, j] = (target[:, j] - result[:, j]) * length[j]
    if polish:
        q = result.clone()
        for start in reversed(range(0, w.size(1), 32)):
            j = slice(start, start + 32)
            grad = diff @ gram[:, j].contiguous() + offset[:, j]
            _round_group[(len(w) // 16,)](
                result[:, j],
                grad.contiguous(),
                gram[j, j],
                length[j],
                w.size(1),
                16,
                num_warps=2,
            )
            diff[:, j] = (target[:, j] - result[:, j]) * length[j]
    return q, result


def rotate(x, matrix):
    if matrix is None:
        return x
    groups = x.view(-1, len(matrix), 32).transpose(0, 1)
    return (groups @ matrix).transpose(0, 1).reshape_as(x).contiguous()


def hadamard(groups, like):
    h = like.new_ones(1, 1)
    for _ in range(5):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    signs = like.new_empty((groups, 32, 1)).bernoulli_(0.5) * 2 - 1
    return signs * (h / 32**0.5)


def learn_rotation(w, initial):
    """Reduce block rounding loss on the orthogonal group via skew updates."""
    r = initial
    eye = torch.eye(32, device=w.device, dtype=w.dtype)
    z = w.view(-1, len(r), 32).transpose(0, 1)
    z = z / z.norm(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    for _ in range(12):
        y = rotate(w, r)
        residual = (quant(y) - y).view(-1, len(r), 32).transpose(0, 1)
        residual = residual / residual.norm(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        step = (z @ r).transpose(1, 2) @ residual
        # Bound the update before the polar iteration, even for low-rank blocks.
        step = step - step.transpose(1, 2)
        step = step * (0.12 / step.norm(dim=(1, 2), keepdim=True).clamp_min(0.08))
        r = r @ (eye + step)
        r = r @ (1.5 * eye - 0.5 * (r.transpose(1, 2) @ r))
    return r.contiguous()


RECIPES = (
    "plain",
    "smooth",
    "equalized",
    "sorted",
    "shuffle",
    "hadamard",
    "learned",
    "rotated_hadamard",
    "raw_hadamard",
    "shuffle_hadamard",
)


def interleave_heads(channels, device):
    # Mix four 64-channel heads in each group while keeping vector loads aligned.
    idx = torch.arange(channels, device=device)
    return idx.view(-1, 4, 8, 8).transpose(1, 2).reshape(-1)


def search(w, x, valid, channels, *, recipe="auto", attention_out=False):
    """Choose a basis on validation data, reserving the test split for reporting."""
    assert len(w) % 16 == 0
    taps = w.size(1) // channels
    target = F.linear(valid, w)
    wn = w.reshape(-1, channels).norm(dim=0).clamp_min(1e-5)
    xn = x.reshape(-1, channels).norm(dim=0).clamp_min(1e-5)
    smooth = ((xn / xn.mean()) / (wn / wn.mean())).clamp(0.125, 8.0).sqrt()
    shuffled = torch.randperm(channels, device=w.device)
    h = hadamard(channels // 32, w)
    eye = torch.eye(32, dtype=w.dtype, device=w.device).repeat(channels // 32, 1, 1)
    best = None
    scores = {}

    def evaluate(name, perm, s, r):
        nonlocal best

        def transform(a):
            if perm is None:
                return a
            return a.view(-1, channels).index_select(1, perm).reshape_as(a)

        scale = s.repeat(taps)
        if r is None:
            weight, train, v = transform(w), transform(x), mx(transform(valid), scale)
        else:
            weight = rotate(transform(w) * scale, r)
            basis = r / s.view(-1, 32, 1)
            train = rotate(transform(x), basis)
            v = mx(rotate(transform(valid), basis))
            scale = torch.ones_like(scale)
        initial, updated = refine(weight, train, scale, polish=True)
        a = (F.linear(v, initial) - target).norm(dim=0)
        b = (F.linear(v, updated) - target).norm(dim=0)
        q = torch.where((a < b)[:, None], initial, updated)
        score = error(F.linear(v, q), target).item()
        scores[name] = score
        # Normalization and attention pack in place for contiguous, unrotated inputs.
        cost = score / (0.95 if r is not None else 1.0)
        if best is None or cost < best[0]:
            best = cost, q, s, perm, r, name

    scaled = w * smooth.repeat(taps)
    one = torch.ones_like(smooth)
    if recipe in ("auto", "plain"):
        evaluate("plain", None, one, None)
    if recipe in ("auto", "smooth"):
        evaluate("smooth", None, smooth, None)
    if recipe in ("auto", "equalized"):
        evaluate("equalized", None, smooth.square(), None)
    if recipe == "sorted":
        energy = (wn * xn).argsort()
        evaluate("sorted", energy, smooth[energy], None)
    if recipe == "shuffle":
        evaluate("shuffle", shuffled, smooth[shuffled], None)
    if recipe in ("auto", "hadamard"):
        evaluate("hadamard", None, smooth, h)
    if recipe in ("auto", "learned"):
        evaluate("learned", None, smooth, learn_rotation(scaled, eye))
    if recipe in ("auto", "rotated_hadamard"):
        evaluate("rotated_hadamard", None, smooth, learn_rotation(scaled, h))
    if recipe in ("auto", "raw_hadamard"):
        evaluate("raw_hadamard", None, one, learn_rotation(w, h))
    if recipe == "shuffle_hadamard" or (recipe == "auto" and attention_out):
        p = shuffled if recipe != "auto" else interleave_heads(channels, w.device)
        z = scaled.view(-1, channels).index_select(1, p).reshape_as(w)
        name = "shuffle_hadamard" if recipe != "auto" else "interleaved_hadamard"
        evaluate(name, p, smooth[p], learn_rotation(z, h))
    return best[1:], scores


def apply_input(x, smooth, perm, rotation):
    channels = smooth.numel()
    if perm is not None:
        x = x.view(-1, channels).index_select(1, perm).reshape_as(x)
    scale = smooth.repeat(x.size(1) // channels)
    if perm is None and rotation is None:
        return mx(x, scale)
    if rotation is None:
        return mx(x / scale)
    return mx(rotate(x, rotation / smooth.view(-1, 32, 1)))


def mean_projection(w, smooth, perm, rotation):
    # The mean branch has one row per window and can keep the full basis-adjusted
    # FP16 weights. Only the time-varying deviations need an MXFP4 product.
    c = smooth.numel()
    if perm is not None:
        w = w.view(-1, c).index_select(1, perm).reshape_as(w)
    weight = rotate(w * smooth.repeat(w.size(1) // c), rotation)
    return weight.view(c, -1, c).transpose(0, 1).reshape(-1, c).contiguous()


@torch.inference_mode()
def main():
    args, rt, splits = calibration_setup(__doc__, allow_decoder=True, recipes=RECIPES)
    if args.decoder:
        component, checkpoint = "codec", args.codec_repo
        sample = calibrate_w8a8.collect
        layers = [
            (key, layer.weight.permute(0, 2, 3, 1).flatten(1), layer, layer.weight.size(1))
            for key, layer in decoder_layers(rt.codec.model.decoder)
        ]
    else:
        component, checkpoint = "model", args.checkpoint
        sample = collect
        layers = [(key, w, key, w.size(1)) for key, _, w in projections(rt.model)]
    print("Collecting FP16 inputs for", component, flush=True)
    train, valid, held = (sample(rt, split) for split in splits)
    state = {}
    scores = []
    for key, w, index, channels in layers:
        (q, smooth, perm, rotation, recipe), trials = search(
            w,
            train[index],
            valid[index],
            channels,
            recipe=args.recipe,
            attention_out=not args.decoder and key.endswith(".1"),
        )
        if perm is not None:
            state[f"{key}.perm"] = perm.int().cpu()
        if rotation is not None:
            state[f"{key}.rotation"] = rotation.contiguous().cpu()
        if args.decoder:
            state[f"{key}.mean"] = mean_projection(w, smooth, perm, rotation).cpu()
        for name, tensor in runtime_tensors(q, smooth).items():
            state[f"{key}.{name}"] = tensor.cpu().contiguous()
        test = held[index]
        target = F.linear(test, w)
        baseline = F.linear(mx(test), quant(w))
        fitted = F.linear(apply_input(test, smooth, perm, rotation), q)
        score = [error(y, target).item() for y in (baseline, fitted)]
        scores.append(score)
        print(
            component, key, score, recipe, {k: round(v, 5) for k, v in trials.items()}, flush=True
        )
    if not state:
        raise ValueError(f"No {component} weights found")
    print("Mean held-out relative L2", [sum(v) / len(v) for v in zip(*scores, strict=True)])
    path = calibration_output(component, "mxfp4", args.output)
    save_file(
        state,
        path,
        metadata={"checkpoint": fingerprint(checkpoint), "format": f"mxfp4-{component}-v2"},
    )
    print("Saved", path)


if __name__ == "__main__":
    main()
