"""E8M0 scaling for groups of 32 activation values."""

import triton
import triton.language as tl


@triton.jit
def quantize_mx(x):
    peak = tl.max(tl.abs(x), 1)
    # E4M3 reaches 448 = 1.75 * 2**8. Add a carry above 1.75 to
    # obtain ceil(log2(peak/448)) directly in biased exponent space.
    bits = tl.maximum(peak, 4.48e-18).to(tl.int32, bitcast=True)
    sf = ((bits + 0x1FFFFF) >> 23) - 8
    inv = ((254 - sf) << 23).to(tl.float32, bitcast=True)
    return (x * inv[:, None]).to(tl.float8e4nv), sf.to(tl.uint8)
