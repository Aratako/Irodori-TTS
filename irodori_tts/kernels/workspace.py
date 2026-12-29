"""Temporary storage shared by the CUDA inference kernels."""

import math


def empty_workspace(like, shape, *, max_elements):
    """Group large allocations by capacity while keeping the exact tensor layout."""
    # Slightly longer requests cannot reuse smaller cached blocks, even in a
    # shared graph pool. Limit rounding to the five largest size classes.
    size = math.prod(shape)
    if not max_elements // 32 < size <= max_elements:
        return like.new_empty(shape)
    capacity = max_elements
    while size <= capacity // 2:
        capacity //= 2
    return like.new_empty(capacity)[:size].view(shape)


def empty_activation(x, b, t, c):
    # The 48 kHz output stage and half-rate 192-channel stage have the same
    # footprint. Size both for clips up to one minute.
    if c in (96, 192):
        return empty_workspace(x, (b, t, c), max_elements=60 * 48000 * 96)
    return x.new_empty(b, t, c)
