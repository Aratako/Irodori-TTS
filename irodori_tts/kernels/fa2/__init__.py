"""PyTorch variable-length FlashAttention."""

from inspect import signature

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def varlen(*args, **kwargs):
    from torch.nn.attention.varlen import varlen_attn

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return varlen_attn(*args, **kwargs)


def modernbert(device, width, window):
    from torch.nn.attention.varlen import varlen_attn

    from ..flash import is_blackwell

    if width > window + 1 and "window_size" not in signature(varlen_attn).parameters:
        return None
    return varlen if is_blackwell(device) else varlen_attn


def prefix(q, k, v, lengths, padding):
    # Split each row into two sequences in place so padding cannot affect valid keys.
    width = q.shape[1]
    parts = torch.stack((lengths, width - lengths), dim=1)
    cu = F.pad(parts.flatten().cumsum(0, dtype=torch.int32), (1, 0))
    out = varlen(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), cu, cu, width, width)
    return out.view_as(q).masked_fill_(padding, 0)
