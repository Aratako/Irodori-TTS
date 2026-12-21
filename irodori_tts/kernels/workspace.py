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
