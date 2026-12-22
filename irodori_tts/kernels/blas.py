"""cuBLAS HGEMM and workspace-free cuBLASLt projections on Windows and Linux."""

import ctypes as ct
import sys
import weakref
from contextlib import ExitStack
from functools import cache, lru_cache
from typing import NamedTuple

import torch

# CUDA 13 cublasLt.h. Algorithm numbers and custom options are library-specific.
_FLOAT, _HALF, _BFLOAT = 0, 2, 14
_COMPUTE_16F, _COMPUTE_32F = 64, 68
_ALGO_ID, _ALGO_SPLIT_K, _ALGO_SWIZZLE = 0, 2, 4
_ALGO_TILE, _ALGO_CUSTOM, _ALGO_STAGES = 1, 5, 6
_CONFIG = (_ALGO_ID, _ALGO_TILE, _ALGO_CUSTOM, _ALGO_STAGES)
_TRANS_A = 3
_P = ct.c_void_p


class _Result(ct.Structure):
    _fields_ = [
        ("algorithm", ct.c_uint64 * 8),
        ("workspace", ct.c_size_t),
        ("state", ct.c_int),
        ("waves", ct.c_float),
        ("reserved", ct.c_int * 4),
    ]


def _load_library(name):
    if not torch.version.cuda:
        return None
    major = torch.version.cuda.split(".")[0]
    if name == "cublasLt" and major != "13":
        return None
    try:
        if sys.platform == "win32":
            return ct.WinDLL(f"{name}64_{major}.dll")
        if sys.platform == "linux":
            # The versioned SONAME reuses the library loaded by PyTorch, including
            # wheel installations where the CUDA libraries are off the system path.
            return ct.CDLL(f"lib{name}.so.{major}")
    except OSError:
        return None
    return None


@cache
def _library():
    dll = _load_library("cublasLt")
    if dll is None:
        return None
    try:
        dll.cublasLtGetVersion.restype = ct.c_size_t
        dll.cublasLtMatmul.argtypes = [_P] * 14 + [ct.c_size_t, _P]
        return dll
    except (OSError, AttributeError):
        return None


def _create(stack, dll, kind, *args):
    ptr = _P()
    if getattr(dll, "cublasLt" + kind + "Create")(ct.byref(ptr), *args):
        raise RuntimeError(f"cuBLASLt failed to create {kind or 'handle'}")
    stack.callback(getattr(dll, "cublasLt" + kind + "Destroy"), _P(ptr.value))
    return ptr


@cache
def _handle(device):
    dll = _library()
    if dll is None:
        return None
    with ExitStack() as stack:
        handle = _create(stack, dll, "")
        weakref.finalize(handle, stack.pop_all().close)
        return handle


@cache
def lt_version():
    dll = _library()
    return None if dll is None else dll.cublasLtGetVersion()


def _problem(stack, device, m, n, k, dtype, fp16_accum):
    """Build Wᵀ X in column-major order, with the same storage as X @ W.T."""
    dll = _library()
    if dll is None or dtype not in (torch.float16, torch.bfloat16):
        return None
    if fp16_accum and dtype != torch.float16:
        return None
    data = _HALF if dtype == torch.float16 else _BFLOAT
    compute, scale = (_COMPUTE_16F, _HALF) if fp16_accum else (_COMPUTE_32F, _FLOAT)

    def layout(rows, cols):
        return _create(
            stack, dll, "MatrixLayout", data, ct.c_uint64(rows), ct.c_uint64(cols), ct.c_int64(rows)
        )

    desc = _create(stack, dll, "MatmulDesc", compute, scale)
    if dll.cublasLtMatmulDescSetAttribute(desc, _TRANS_A, ct.byref(ct.c_int(1)), 4):
        return None
    a, b, d = layout(k, n), layout(k, m), layout(n, m)
    return dll, _handle(device), (compute, scale, data, data, data, data), desc, a, b, d


def _attribute(dll, algo, key):
    value = ct.c_int()
    written = ct.c_size_t()
    status = dll.cublasLtMatmulAlgoConfigGetAttribute(
        algo, key, ct.byref(value), ct.sizeof(value), ct.byref(written)
    )
    return None if status else value.value


class LtProblem(NamedTuple):
    """A profiled algorithm can be valid even if the heuristic omits it."""

    device: torch.device
    m: int
    n: int
    k: int
    dtype: torch.dtype
    fp16_accum: bool

    def supports(self, choice):
        backend, param = choice
        return backend == "cublaslt" and _plan(*self, param) is not None

    def candidates(self):
        choices = (("cublaslt", p) for p in candidates(*self))
        return tuple(choice for choice in choices if self.supports(choice))


@lru_cache(512)
def candidates(device, m, n, k, dtype, fp16_accum, limit=8):
    """Return reproducible zero-workspace algorithms in heuristic order."""
    with torch.cuda.device(device), ExitStack() as stack:
        problem = _problem(stack, device, m, n, k, dtype, fp16_accum)
        if problem is None:
            return ()
        dll, handle, _, desc, a, b, d = problem
        preference = _create(stack, dll, "MatmulPreference")
        results = (_Result * limit)()
        count = ct.c_int()
        if dll.cublasLtMatmulAlgoGetHeuristic(
            handle, desc, a, b, d, d, preference, limit, results, ct.byref(count)
        ):
            return ()
        choices = []
        for result in results[: count.value]:
            if result.state or result.workspace:
                continue
            algo = result.algorithm
            if _attribute(dll, algo, _ALGO_SPLIT_K) not in (0, 1) or _attribute(
                dll, algo, _ALGO_SWIZZLE
            ):
                continue
            param = tuple(_attribute(dll, algo, key) for key in _CONFIG)
            if all(v is not None and v >= 0 for v in param) and param not in choices:
                choices.append(param)
        return tuple(choices)


@lru_cache(512)
def _plan(device, m, n, k, dtype, fp16_accum, param):
    with ExitStack() as stack:
        problem = _problem(stack, device, m, n, k, dtype, fp16_accum)
        if problem is None:
            return None
        dll, handle, types, desc, a, b, d = problem
        algo = (ct.c_uint64 * 8)()
        if dll.cublasLtMatmulAlgoInit(handle, *types, param[0], algo):
            return None
        for key, value in zip(_CONFIG[1:], param[1:], strict=True):
            if dll.cublasLtMatmulAlgoConfigSetAttribute(algo, key, ct.byref(ct.c_int(value)), 4):
                return None
        result = _Result()
        status = dll.cublasLtMatmulAlgoCheck(handle, desc, a, b, d, d, algo, ct.byref(result))
        if status or result.state or result.workspace:
            return None
        one, zero = (
            (ct.c_uint16(0x3C00), ct.c_uint16(0)) if fp16_accum else (ct.c_float(1), ct.c_float(0))
        )

        def launch(x, weight, y):
            return dll.cublasLtMatmul(
                handle,
                desc,
                ct.byref(one),
                weight,
                a,
                x,
                b,
                ct.byref(zero),
                y,
                d,
                y,
                d,
                algo,
                None,
                0,
                torch.cuda.current_stream().cuda_stream,
            )

        weakref.finalize(launch, stack.pop_all().close)
        return launch


def try_matmul(x, weight, y, param, *, fp16_accum):
    """Dispatch contiguous half-precision tensors on the current CUDA device."""
    n, k = weight.shape
    if (
        not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or x.size(-1) != k
        or y.shape != (*x.shape[:-1], n)
        or any(
            t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
            for t in (x, weight, y)
        )
    ):
        return False
    launch = _plan(x.device, x.numel() // k, n, k, x.dtype, fp16_accum, param)
    if launch is None:
        return False
    ptrs = x.data_ptr(), weight.data_ptr(), y.data_ptr()
    if any(p % 256 for p in ptrs):
        return False
    status = launch(*ptrs)
    if status == 15:  # CUBLAS_STATUS_NOT_SUPPORTED
        return False
    if status:
        raise RuntimeError(f"cuBLASLt projection failed with status {status}")
    return True


@cache
def _hgemm():
    # Use the PyTorch stream's cuBLAS handle without changing process-wide math flags.
    dll = _load_library("cublas")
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
