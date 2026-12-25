"""Gather only the requested ModernBERT token rows from an MX embedding table."""

import torch
import triton
import triton.language as tl


@triton.jit
def _lookup(
    Ids, Codes, Scales, Out, Vocab, K: tl.constexpr, MX4: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    token = tl.load(Ids + row)
    valid = (token >= 0) & (token < Vocab)
    tl.device_assert(valid, "Invalid token id")
    cols = tl.arange(0, BLOCK)
    active = valid & (cols < K)
    if MX4:
        pair = tl.load(Codes + token * (K // 2) + cols // 2, active, 0)
        bits = (pair >> (4 * (cols % 2))) & 15
        v = (bits & 7).to(tl.float32)
        mag = tl.where(v < 4, v * 0.5, tl.where(v < 6, v - 2, 2 * v - 8))
        value = tl.where(bits < 8, mag, -mag)
    else:
        value = (
            tl.load(Codes + token * K + cols, active, 0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
        )
    exp = tl.load(Scales + token * (K // 32) + cols // 32, active, 127)
    scale = (exp.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    tl.store(Out + row * K + cols, value * scale, cols < K)


def lookup(ids, codes, scales):
    width = scales.shape[1] * 32
    mx4 = codes.dtype == torch.uint8
    result = torch.empty((*ids.shape, width), dtype=torch.half, device=ids.device)
    _lookup[(ids.numel(),)](
        ids.contiguous(),
        codes.view(torch.uint8),
        scales,
        result,
        codes.shape[0],
        width,
        mx4,
        triton.next_power_of_2(width),
    )
    return result
