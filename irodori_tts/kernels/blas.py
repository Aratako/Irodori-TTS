"""cuBLAS HGEMM projections on Windows and Linux."""

import ctypes as ct
import sys
from functools import cache

import torch


def _load_library():
    if not torch.version.cuda:
        return None
    major = torch.version.cuda.split(".")[0]
    try:
        if sys.platform == "win32":
            return ct.WinDLL(f"cublas64_{major}.dll")
        if sys.platform == "linux":
            # The versioned SONAME reuses the library loaded by PyTorch, including
            # wheel installations where the CUDA libraries are off the system path.
            return ct.CDLL(f"libcublas.so.{major}")
    except OSError:
        return None
    return None


@cache
def _hgemm():
    # Use the PyTorch stream's cuBLAS handle without changing process-wide math flags.
    dll = _load_library()
    if dll is None:
        return None
    try:
        fn = dll.cublasHgemm
    except (OSError, AttributeError):
        return None
    ptr, i = ct.c_void_p, ct.c_int
    fn.argtypes = [ptr, i, i, i, i, i, ptr, ptr, i, ptr, i, ptr, ptr, i]
    fn.restype = i
    return fn


def available():
    return _hgemm() is not None


def hgemm(x, weight, y):
    fn = _hgemm()
    n, k = weight.shape
    assert fn is not None and x.is_cuda and x.size(-1) == k
    assert y.shape == (*x.shape[:-1], n)
    assert all(
        t.device == x.device and t.dtype == torch.float16 and t.is_contiguous()
        for t in (x, weight, y)
    )
    # Column-major C = W^T X has the same storage as the row-major linear output.
    one = ct.c_uint16(0x3C00)
    zero = ct.c_uint16(0)
    with torch.cuda.device(x.device):
        status = fn(
            torch.cuda.current_blas_handle(),
            1,
            0,
            n,
            x.numel() // k,
            k,
            ct.byref(one),
            weight.data_ptr(),
            k,
            x.data_ptr(),
            k,
            ct.byref(zero),
            y.data_ptr(),
            n,
        )
    if status:
        raise RuntimeError(f"cublasHgemm failed with status {status}")
    return y
