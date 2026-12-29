"""Gather only the requested ModernBERT token rows from an MX embedding table."""

import torch
import triton
import triton.language as tl


@triton.jit
def _lookup(Ids, Codes, Scales, Out, Vocab, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(Ids + row)
    valid = (token >= 0) & (token < Vocab)
    tl.device_assert(valid, "Invalid token id")
    cols = tl.arange(0, BLOCK)
    active = valid & (cols < K)
    value = (
        tl.load(Codes + token * K + cols, active, 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    )
    exp = tl.load(Scales + token * (K // 32) + cols // 32, active, 127)
    scale = (exp.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    tl.store(Out + row * K + cols, value * scale, cols < K)


def lookup(ids, codes, scales):
    width = scales.shape[1] * 32
    result = torch.empty((*ids.shape, width), dtype=torch.half, device=ids.device)
    _lookup[(ids.numel(),)](
        ids.contiguous(),
        codes.view(torch.uint8),
        scales,
        result,
        codes.shape[0],
        width,
        triton.next_power_of_2(width),
    )
    return result
