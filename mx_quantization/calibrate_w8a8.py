"""Calibrate MXFP8 weights and activations for DACVAE decoder residual convolutions."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from irodori_tts.mx_weights import decoder_layers

from .calibrate_mxfp8 import calibration_setup, error
from .calibration import calibration_output, fingerprint
from .emulation import mx


def patches(x, taps, dilation, count=512):
    """Sample time positions with their full zero-padded dilated receptive fields."""
    rows = x[0].T
    centers = torch.arange(count, device=x.device) * len(rows) // count
    steps = torch.arange(taps, device=x.device) - taps // 2
    idx = centers[:, None] + steps[None, :] * dilation
    y = rows[idx.clamp(0, len(rows) - 1)]
    return y.masked_fill_(((idx < 0) | (idx >= len(rows)))[:, :, None], 0).flatten(1)


def collect(rt, requests):
    samples = {}

    def record(layer, args):
        x = patches(args[0], layer.weight.shape[-1], layer.kwargs["dilation"][1])
        samples.setdefault(layer, []).append(x)

    with ExitStack() as hooks:
        for _, layer in decoder_layers(rt.codec.model.decoder):
            hooks.enter_context(layer.register_forward_pre_hook(record))
        for req in requests:
            rt.synthesize(req)
    return {layer: torch.cat(rows) for layer, rows in samples.items()}


def channel_scales(w, x, channels):
    # A fractional shift changes both E4M3 rounding grids. Each tap uses the
    # same channel scale because the decoder quantizes before gathering patches.
    weights = w.view(-1, channels)
    activations = x.view(-1, channels)
    wnorm = weights.norm(dim=0).clamp_min(1.0e-5)
    xnorm = activations.norm(dim=0).clamp_min(1.0e-5)
    scores = []
    for i in range(16):
        s = 2 ** (i / 16)
        dw = (mx(weights * s) / s - weights).norm(dim=0) / wnorm
        dx = (mx(activations / s) * s - activations).norm(dim=0) / xnorm
        scores.append(dw.square() + dx.square())
    return (torch.stack(scores).argmin(0).half() / 16).exp2()


def refine(w, x, scale, q):
    """Minimize the full convolution residual while keeping each MXFP8 block valid."""
    xq = mx(x, scale)
    length = xq.norm(dim=0).clamp_min(1.0e-4)
    z = xq / length
    gram = z.T @ z
    gram.diagonal().add_(0.15)
    scaled = w * scale
    offset = (scaled * length) @ (((x / scale - xq) / length).T @ z)
    result = q.clone()
    diff = (scaled - q) * length
    for start in range(0, w.size(1), 32):
        j = slice(start, start + 32)
        grad = diff @ gram[:, j].contiguous() + offset[:, j]
        proposal = mx(result[:, j] + 0.75 * grad / length[j])
        delta = (proposal - result[:, j]) * length[j]
        change = (delta * (delta @ gram[j, j] - 2 * grad)).sum(1, True)
        result[:, j] = torch.where(change < 0, proposal, result[:, j])
        diff[:, j] = (scaled[:, j] - result[:, j]) * length[j]
    return result


def fit(w, x, valid, channels):
    """Select smoothing by validation error, then validate rounding by output channel."""
    taps = w.size(1) // channels
    target = F.linear(valid, w)
    smooth = channel_scales(w, x, channels)
    best = None
    for s in (torch.ones_like(smooth), smooth):
        scale = s.repeat(taps)
        q = mx(w * scale)
        vq = mx(valid, scale)
        before = (F.linear(vq, q) - target).norm(dim=0)
        updated = refine(w, x, scale, q)
        after = (F.linear(vq, updated) - target).norm(dim=0)
        score = torch.minimum(before, after).norm().item()
        if best is None or score < best[0]:
            best = score, torch.where((after < before)[:, None], updated, q), s
    return best[1:]


@torch.inference_mode()
def main():
    args, rt, splits = calibration_setup(__doc__)
    print("Collecting FP16 decoder patches", flush=True)
    train, valid, held = (collect(rt, split) for split in splits)
    state = {}
    scores = []
    for key, layer in decoder_layers(rt.codec.model.decoder):
        channels = layer.weight.size(1)
        taps = layer.weight.size(-1)
        w = layer.weight.permute(0, 2, 3, 1).flatten(1)
        q, smooth = fit(w, train[layer], valid[layer], channels)
        if not (q.isfinite().all() and smooth.isfinite().all() and torch.equal(q, mx(q))):
            raise ArithmeticError(f"Invalid MXFP8 weights for {key}")
        state[f"{key}.weight"] = q.view(-1, channels).cpu()
        state[f"{key}.smooth"] = smooth.cpu()
        x = held[layer]
        ref = F.linear(x, w)
        plain = F.linear(mx(x), mx(w))
        calibrated = F.linear(mx(x, smooth.repeat(taps)), q)
        score = error(plain, ref).item(), error(calibrated, ref).item()
        scores.append(score)
        print(key, "relative L2", score, flush=True)
    if not state:
        raise ValueError("No decoder residual convolutions found")
    print(
        "Mean held-out relative L2 (unscaled, calibrated)",
        [sum(v) / len(v) for v in zip(*scores, strict=True)],
    )
    path = calibration_output("codec", "w8a8", args.output)
    save_file(
        state,
        path,
        metadata={"checkpoint": fingerprint(args.codec_repo), "format": "w8a8-codec-v1"},
    )
    print("Saved", path)


if __name__ == "__main__":
    main()
