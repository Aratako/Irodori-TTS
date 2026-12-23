"""Independent guidance and Euler integration for aligned branch batches."""

import torch
import triton
import triton.language as tl


@triton.jit
def _guided_step(X, V, Y, Scales, Step, Size, Stride, Count: tl.constexpr, Block: tl.constexpr):
    batch = tl.program_id(1)
    col = tl.program_id(0) * Block + tl.arange(0, Block)
    valid = col < Size
    pos = batch * Size + col
    v = V + batch * Stride + col
    full = tl.load(v, valid, 0.0)
    velocity = full
    # Match the activation rounding after each branch of independent guidance.
    for j in tl.static_range(Count):
        dropped = tl.load(v + (j + 1) * tl.num_programs(1) * Stride, valid, 0.0)
        correction = ((full - dropped).to(tl.float32) * Scales[j]).to(full.dtype)
        velocity += correction
    x = tl.load(X + pos, valid, 0.0)
    delta = (velocity.to(tl.float32) * Step).to(full.dtype)
    tl.store(Y + pos, x + delta, valid)


def guided_step(x, velocities, scales, step):
    """Combine full-batch guidance branches and the Euler update."""
    x = x.contiguous()
    if velocities.stride(-1) != 1 or velocities.stride(-2) != x.size(-1):
        velocities = velocities.contiguous()
    y = torch.empty_like(x)
    size = x.size(1) * x.size(2)
    with torch.cuda.device_of(x):
        _guided_step[(triton.cdiv(size, 512), x.size(0))](
            x,
            velocities,
            y,
            scales,
            step,
            size,
            velocities.stride(0),
            len(scales),
            512,
            enable_fp_fusion=False,
        )
    return y
