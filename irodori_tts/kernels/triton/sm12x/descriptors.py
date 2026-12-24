"""TMA operands for the fused SwiGLU and QKVG projections."""

from triton.tools.tensor_descriptor import TensorDescriptor


def swiglu(x, weight, bn, bk):
    a = TensorDescriptor.from_tensor(x.view(-1, 1280), [128, bk])
    # A single 3D transfer reads corresponding rows of both projections.
    pair = weight.view(2, 3680, 1280)
    b = TensorDescriptor.from_tensor(pair, [2, 32 if bn == 96 else bn // 2, bk])
    tail = TensorDescriptor.from_tensor(pair, [2, 16, bk]) if bn == 96 else None
    return a, b, tail


def qkvg(x, weight, bm, bn, bk):
    return (
        TensorDescriptor.from_tensor(x.view(-1, 1280), [bm, bk]),
        TensorDescriptor.from_tensor(weight, [bn, bk]),
    )
