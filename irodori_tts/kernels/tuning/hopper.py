"""H200 microbenchmarks: python -m irodori_tts.kernels.tuning.hopper (needs nvmath-python and FA3)."""

import argparse
from contextlib import ExitStack
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
from nvmath import CudaDataType
from nvmath.bindings import cublas
from nvmath.bindings import cublasLt as lt
from torch.nn.attention import SDPBackend, sdpa_kernel

from ...velocity_graphs import _PackedFrames
from .. import fa3
from ..cutedsl.sm90 import attention as sm90_attention
from ..cutedsl.sm90 import codec as sm90_codec
from ..cutedsl.sm90.projection import project
from ..f16_dispatcher import _PAGED_OPTIONS, _hopper_glu_tiles
from ..flash import is_hopper
from ..triton.shared import codec
from ..triton.shared.norm import gated_product
from .autotune import ProjectionTrial, _measure


def _us(run, option=None):
    return 1000 * _measure(run, option, repeats=8)


def _compare(name, y, ref, jit_us, binary_us):
    error = (y.float() - ref.float()).norm() / ref.float().norm()
    if not error < 0.01:
        raise RuntimeError(f"{name}: relative L2 error {error}")
    print(f"{name}: JIT {jit_us:.3f} us, binary {binary_us:.3f} us, relative L2 {error:.5f}")


def _capability(algo, attr):
    # TILE_IDS and STAGES_IDS are variable-length, including empty lists.
    size = np.zeros((), dtype=np.uintp)
    lt.matmul_algo_cap_get_attribute(algo, attr, 0, 0, size.ctypes.data)
    values = np.empty(int(size) // 4, dtype=np.int32)
    if values.size:
        lt.matmul_algo_cap_get_attribute(algo, attr, values.ctypes.data, values.nbytes, 0)
    return values.tolist()


def _enumerate_lt(handle, op, a, b, c, dtype, workspace):
    """Check tiles, stages, custom options, swizzles and SM90 clusters without split K."""
    types = (cublas.ComputeType.COMPUTE_32F, CudaDataType.CUDA_R_32F, dtype, dtype, dtype, dtype)
    cap, cfg = lt.MatmulAlgoCapAttribute, lt.MatmulAlgoConfigAttribute
    algo = lt.MatmulAlgo()
    # Hopper supports power-of-two clusters up to 16 CTAs. AUTO alone
    # rejects some NVJet algorithms even when a concrete shape is legal.
    clusters = [shape for shape in lt.ClusterShape if shape <= lt.ClusterShape.SHAPE_1x16x1]
    checked = lt.MatmulHeuristicResult(1)
    for idx in lt.matmul_algo_get_ids(handle, *types, 256):
        lt.matmul_algo_init(handle, *types, idx, algo.ptr)
        options = {
            cfg.TILE_ID: _capability(algo.ptr, cap.TILE_IDS) or [0],
            cfg.STAGES_ID: _capability(algo.ptr, cap.STAGES_IDS) or [0],
            cfg.CUSTOM_OPTION: range(1 + _capability(algo.ptr, cap.CUSTOM_OPTION_MAX)[0]),
            cfg.CTA_SWIZZLING: range(1 + _capability(algo.ptr, cap.CTA_SWIZZLING_SUPPORT)[0]),
            cfg.CLUSTER_SHAPE_ID: clusters,
        }
        # The cluster attribute is uint16_t, unlike the four uint32_t settings.
        settings = [
            [
                np.array(v, dtype=np.uint16 if key == cfg.CLUSTER_SHAPE_ID else np.uint32)
                for v in values
            ]
            for key, values in options.items()
        ]
        for params in product(*settings):
            try:
                for attr, value in zip(options, params, strict=True):
                    lt.matmul_algo_config_set_attribute(
                        algo.ptr, attr, value.ctypes.data, value.nbytes
                    )
                lt.matmul_algo_check(handle, op, a, b, c, c, algo.ptr, checked.ptr)
            except lt.cuBLASLtError as exc:
                if exc.status not in (
                    cublas.Status.NOT_SUPPORTED,
                    cublas.Status.INVALID_VALUE,
                    cublas.Status.ARCH_MISMATCH,
                ):
                    raise
                continue
            if not checked.state and checked.workspace_size <= workspace:
                yield checked.algo.copy()


def _swiglu(x, weight, enumerate_lt):
    # Column-major W^T X. Match FP32 accumulation, gate rounding and the rotation
    # of weights through L2 on both paths. The Lt heuristic is not a timing result.
    m, k = x.shape
    n = len(weight)
    dtype = CudaDataType.CUDA_R_16F if x.dtype == torch.float16 else CudaDataType.CUDA_R_16BF
    ws = torch.empty(32 << 20, device=x.device, dtype=torch.uint8)
    with ExitStack() as stack:
        handle = lt.create()
        stack.callback(lt.destroy, handle)
        op = lt.matmul_desc_create(cublas.ComputeType.COMPUTE_32F, CudaDataType.CUDA_R_32F)
        stack.callback(lt.matmul_desc_destroy, op)
        trans = np.array(1, dtype=np.int32)
        lt.matmul_desc_set_attribute(op, lt.MatmulDescAttribute.TRANSA, trans.ctypes.data, 4)

        def layout(rows, cols):
            mat = lt.matrix_layout_create(dtype, rows, cols, rows)
            stack.callback(lt.matrix_layout_destroy, mat)
            return mat

        a, b, c = layout(k, n), layout(k, m), layout(n, m)
        pref = lt.matmul_preference_create()
        stack.callback(lt.matmul_preference_destroy, pref)
        budget = np.array(ws.numel(), dtype=np.uint64)
        lt.matmul_preference_set_attribute(
            pref, lt.MatmulPreferenceAttribute.MAX_WORKSPACE_BYTES, budget.ctypes.data, 8
        )
        results = lt.MatmulHeuristicResult(128)
        count = np.zeros((), dtype=np.int32)
        lt.matmul_algo_get_heuristic(
            handle, op, a, b, c, c, pref, len(results), results.ptr, count.ctypes.data
        )
        alpha, beta = np.array(1, dtype=np.float32), np.array(0, dtype=np.float32)
        pair = x.new_empty(m, n)

        def matmul(choice, w):
            if choice is None:
                return F.linear(x, w)
            # The timing helper captures on its own stream, not the caller's.
            lt.matmul(
                handle,
                op,
                alpha.ctypes.data,
                w.data_ptr(),
                a,
                x.data_ptr(),
                b,
                beta.ctypes.data,
                pair.data_ptr(),
                c,
                pair.data_ptr(),
                c,
                choice.ctypes.data,
                ws.data_ptr(),
                ws.numel(),
                torch.cuda.current_stream().cuda_stream,
            )
            return pair

        trial = ProjectionTrial(matmul, weight, m)
        tactics = [results[i].algo for i in range(int(count)) if not results[i].state]
        if enumerate_lt:
            tactics.extend(_enumerate_lt(handle, op, a, b, c, dtype, ws.numel()))
        # The heuristic can return the same tactic as explicit enumeration.
        unique = {algo.tobytes(): algo for algo in tactics}
        print(f"M={m}: {len(unique)} Lt tactics plus F.linear")
        if enumerate_lt and m > 512:
            # Long projections use one weight. Screen thousands of candidates
            # with one GEMM per graph, then remeasure the shortlist in full.
            screen = ProjectionTrial(matmul, weight, m)
            screen.repeats = 1
            top = sorted((_us(screen, algo), key) for key, algo in unique.items())[:32]
            unique = {key: unique[key] for _, key in top}
        timings = sorted((_us(trial, algo), key) for key, algo in unique.items())
        finalists = [unique[key] for _, key in timings[:5]] + [None]

        def fastest():
            return min(((_us(trial, a), a) for a in finalists), key=lambda item: item[0])

        def describe(algo):
            if algo is None:
                return "F.linear"
            attr = np.empty((), dtype=np.int32)
            lt.matmul_algo_config_get_attribute(
                algo.ctypes.data, lt.MatmulAlgoConfigAttribute.TILE_ID, attr.ctypes.data, 4, 0
            )
            cluster = np.empty((), dtype=np.uint16)
            lt.matmul_algo_config_get_attribute(
                algo.ctypes.data,
                lt.MatmulAlgoConfigAttribute.CLUSTER_SHAPE_ID,
                cluster.ctypes.data,
                cluster.nbytes,
                0,
            )
            return f"Lt {lt.MatmulTile(int(attr)).name} {lt.ClusterShape(int(cluster)).name}"

        # Compare the mainloop before crediting any savings from fusion.
        binary, best = fastest()
        trial.run = lambda tile, w: project(x, w, tile, fused=False)
        jit, tile = min((_us(trial, t), t) for t in _hopper_glu_tiles(x.device, m, fused=False))
        _compare(
            f"Raw CuTeDSL {tile} vs {describe(best)}",
            trial.run(tile, weight),
            matmul(best, weight),
            jit,
            binary,
        )

        def separate(algo, w):
            return gated_product(*matmul(algo, w).chunk(2, -1), silu=True)

        trial.run = separate
        binary, best = fastest()
        ref = separate(best, weight)
        trial.run = lambda tile, w: project(x, w, tile)
        jit, tile = min((_us(trial, t), t) for t in _hopper_glu_tiles(x.device, m))
        _compare(
            f"SwiGLU CuTeDSL {tile} vs {describe(best)}",
            project(x, weight, tile),
            ref,
            jit,
            binary,
        )


def _attention(dtype, batch, frames, width, live):
    # CFG rows share one set of projected context pages across layers.
    opts = {"device": "cuda", "dtype": dtype}
    capacity = (frames + 31) // 32 * 32
    tokens = (batch * frames + 63) // 64 * 64
    mask = (torch.arange(capacity, device="cuda") < frames).expand(batch, -1)
    context = torch.rand(batch, width, device="cuda").argsort(1) < live
    layout = _PackedFrames(mask, torch.cat((mask, context), 1), tokens, 1, paged_layers=12)
    layout.prepare_pages(*torch.randn(2, 1, width, 12, 20, 64, **opts))
    # Give the vendor kernel its precomputed schedule, outside the measured loop.
    layout.metadata = fa3.scheduler(layout, 20, 64)
    layout.keys[:tokens].normal_()
    layout.values[:tokens].normal_()
    joined = torch.randn(tokens, 4, 20, 64, **opts)
    q, gate = joined[:, 0], joined[:, 3].flatten(1)

    def run(tile):
        if tile is None:
            return gated_product(gate, fa3.paged(q, layout, 1).flatten(1))
        return sm90_attention.paged(q, layout, 1, gate, n=tile).flatten(1)

    jit, tile = min((_us(run, n), n) for _, (n,) in _PAGED_OPTIONS)
    length = frames + live
    _compare(
        f"Paged {batch}x{frames}x{length}, N={tile} with output gate vs FA3 + gate",
        run(tile),
        run(None),
        jit,
        _us(run),
    )
    # Deliberately exclude the gather: this is a dense SDPA lower bound, not paged attention.
    pages = layout.pages[1, :batch, :length]
    k, v = (t[pages, 0].transpose(1, 2) for t in (layout.keys, layout.values))
    queries = q[: batch * frames].view(batch, frames, 20, 64).transpose(1, 2)
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        dense = _us(lambda _: F.scaled_dot_product_attention(queries, k, v))
    print(f"Dense cuDNN SDPA without packing: {dense:.3f} us")


def _decoder(dtype):
    x = torch.randn(1, 1500, 768, device="cuda", dtype=dtype).transpose(1, 2)
    w = torch.randn(768, 1, 7, 768, device="cuda", dtype=dtype).permute(0, 3, 1, 2) * 0.01
    bias, alpha = torch.randn(2, 768, device="cuda", dtype=dtype) * 0.1
    y = torch.empty_like(x)

    def run(jit):
        if not jit:
            h = F.conv2d(x.unsqueeze(2), w, padding=(0, 27), dilation=(1, 9))
            return codec.snake(h.squeeze(2), alpha, bias)
        sm90_codec.conv(x, w, bias, alpha, 9, None, y.transpose(1, 2), True, (128, 96, 64))
        return y

    _compare(
        "768-channel dilation 9 vs tuned cuDNN",
        run(True),
        run(False),
        _us(run, True),
        _us(run, False),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enumerate-lt", action="store_true", help=_enumerate_lt.__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[128, 192, 256, 384, 768])
    args = parser.parse_args()
    if min(args.rows) < 1:
        parser.error("--rows must be positive")
    if not is_hopper(torch.device("cuda")):
        raise RuntimeError("This benchmark requires SM90")
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 0
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        lt.get_version(),
        torch.backends.cudnn.version(),
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.float16, torch.bfloat16):
            print(dtype)
            w = torch.randn(7360, 1280, device="cuda", dtype=dtype) * 0.02
            for rows in args.rows:
                _swiglu(torch.randn(rows, 1280, device="cuda", dtype=dtype), w, args.enumerate_lt)
            _attention(dtype, 3, 125, 96, 75)
            for width in (64, 96, 128):
                _attention(dtype, 4, 1504, width, width - 8)
            _decoder(dtype)


if __name__ == "__main__":
    main()
