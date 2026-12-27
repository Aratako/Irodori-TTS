"""Kernel profiles and on-device autotuning."""

import torch

# Profiles and dispatch must use the same boundaries between launch families.
HOPPER_GLU_LIMITS = (128, 192, 256, 384, 512, 640, 768)
HOPPER_LONG_PAGED = 768

# (N, K stages) for one 128-row CTA, in increasing panel width. A two-CTA
# cluster has more shared memory per tile and uses different stage counts.
SM10X_SINGLE_TILES = ((64, 9), (128, 7), (192, 5), (256, 4))
# Gate and up share a tile, while Q/K/V/gate each start at a head boundary.
# Each limit is the last row count fitting that panel width in one 148-SM wave.
SM10X_SINGLE_LIMITS = {"swiglu": (128, 256, 384, 640), "qkvg": (128, 384, 640, 896)}
SM10X_CLUSTER_TILE = (128, 8)
SM10X_WIDE_MIN = 1280


def projection_orders(x, n):
    """Return eligible M-first (0) and N-first (1) schedules, fallback first."""
    # M folds together requests, padded frames and guidance branches. When
    # the matrix is wider than it is tall, the weights are the larger operand.
    if x.numel() < n * x.size(-1):
        return (0,)
    capacity = torch.cuda.get_device_properties(x.device).L2_cache_size
    if 3 * x.nbytes < capacity:
        return (0,)
    if x.nbytes > capacity:
        return (1,)
    # Output traffic and other operands affect how much of L2 is reusable.
    return (1, 0) if 2 * x.nbytes > capacity else (0, 1)
