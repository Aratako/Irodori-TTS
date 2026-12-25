"""Offline block quantization and scale layouts for MX embeddings and GEMMs."""

import torch
import torch.nn.functional as F


def pack_embedding(weight, precision):
    """Store scales in token order so a lookup only reads the selected rows."""
    from .calibrate_mxfp4 import quant

    if precision == "w4a8":
        identity = torch.eye(32, device=weight.device, dtype=weight.dtype)
        h = identity.expand(weight.size(1) // 32, -1, -1).contiguous()
    codes, scales = [], []
    for chunk in weight.split(4096):
        if precision == "w4a8":
            data, scale = pack_weight(quant(chunk, h))
            scale = scale.T.contiguous()
        else:
            blocks = chunk.float().view(len(chunk), -1, 32)
            exp = (blocks.abs().amax(-1).clamp_min(2**-24) / 448).log2().ceil()
            data = (blocks / exp.exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
            data = data.view(torch.uint8).view_as(chunk)
            scale = (exp + 127).byte()
        codes.append(data.cpu())
        scales.append(scale.cpu())
    return torch.cat(codes), torch.cat(scales)


def unpack_weight(codes, scales):
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=codes.device,
        dtype=torch.float16,
    )
    i = torch.stack((codes & 15, codes >> 4), -1).view(len(codes), -1, 32)
    return (levels[i.long()] * (scales.T.half() - 127).exp2()[..., None]).flatten(1)


def pack_weight(w):
    n, k = w.shape
    blocks = w.reshape(n, k // 32, 32)
    peak = blocks.abs().amax(2)
    exp = (peak.clamp_min(2**-21).log2().floor() - 2).clamp_min(-23)
    exp += (peak > 6 * exp.exp2()).half()
    a = blocks.abs() / exp.exp2()[..., None]
    i = torch.where(a < 2, 2 * a, torch.where(a < 4, a + 2, a * 0.5 + 4)).byte()
    lo, hi = (i | ((blocks < 0).byte() << 3)).view(n, k // 2, 2).unbind(-1)
    codes = lo | (hi << 4)
    scales = (exp + 127).byte().T.contiguous()
    if not torch.equal(unpack_weight(codes, scales), w):
        raise ValueError("Weights do not round-trip through MXFP4")
    return codes, scales


def swizzle(scales):
    groups, rows = scales.shape
    x = F.pad(scales.T, (0, -groups % 4, 0, -rows % 128), value=127)
    x = x.view(x.size(0) // 128, 4, 32, -1, 4)
    return x.permute(0, 3, 2, 1, 4).contiguous().flatten().view(torch.float8_e8m0fnu)


def runtime_tensors(w, smooth):
    """Build the exact padded, swizzled buffers consumed by the SM12x kernels."""
    codes, scales = pack_weight(w)
    return {
        "codes": F.pad(codes, (0, (-w.size(1) % 128) // 2)),
        "scales": swizzle(scales).view(torch.uint8),
        "smooth": smooth,
    }
