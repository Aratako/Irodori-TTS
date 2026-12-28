"""Triton implementations shared by the CUDA inference graphs."""


def row_index(rows, stride):
    """Select the offset width before multiplying a row index by its element stride."""
    import triton.language as tl

    return tl.int32 if rows * stride < 2**31 else tl.int64
