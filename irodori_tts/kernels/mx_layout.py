"""MXFP8 storage shared by inference kernels and calibration."""

import torch

# Center each DACVAE channel over this many samples before scaling.
WINDOW = {768: 4, 384: 8, 192: 32, 96: 64}


def mx_buffers(x, k):
    """E4M3 rows padded to 16, with one 512-byte scale tile per 128x128 block."""
    m = x.numel() // x.shape[-1]
    data = torch.empty((((m + 15) // 16) * 16, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(
        ((m + 127) // 128) * ((k + 127) // 128) * 512, dtype=torch.uint8, device=x.device
    )
    return data, scales


def smoothing(weight, k):
    assert weight[0].size(1) == k
    return weight[2] if len(weight) == 3 else None
