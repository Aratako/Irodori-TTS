"""Offline block quantization and scale layouts for MX embeddings and GEMMs."""

import torch


def pack_embedding(weight):
    """Store scales in token order so a lookup only reads the selected rows."""
    codes, scales = [], []
    for chunk in weight.split(4096):
        blocks = chunk.float().view(len(chunk), -1, 32)
        exp = (blocks.abs().amax(-1).clamp_min(2**-24) / 448).log2().ceil()
        data = (blocks / exp.exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
        data = data.view(torch.uint8).view_as(chunk)
        scale = (exp + 127).byte()
        codes.append(data.cpu())
        scales.append(scale.cpu())
    return torch.cat(codes), torch.cat(scales)
