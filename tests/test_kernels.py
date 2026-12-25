"""Numerical checks for the optimized inference path."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from irodori_tts.duration_predictor import DurationPredictor
from irodori_tts.duration_units import build_duration_token_layout
from irodori_tts.layers import half_rotary, masked_mean


class BlasLoaderTests(unittest.TestCase):
    def test_cuda_library_names(self):
        from irodori_tts.kernels import blas

        for platform, loader, cuda, filename in (
            ("linux", "CDLL", "12.8", "libcublas.so.12"),
            ("linux", "CDLL", "13.2", "libcublas.so.13"),
            ("win32", "WinDLL", "13.2", "cublas64_13.dll"),
        ):
            with (
                self.subTest(filename=filename),
                patch.object(blas, "sys", SimpleNamespace(platform=platform)),
                patch.object(torch.version, "cuda", cuda),
                patch.object(blas.ct, loader, create=True) as load,
            ):
                self.assertIs(blas._load_library(), load.return_value)
                load.assert_called_once_with(filename)

    def test_linux_unavailable_libraries(self):
        from irodori_tts.kernels import blas

        with (
            patch.object(blas, "sys", SimpleNamespace(platform="linux")),
            patch.object(blas.ct, "CDLL", side_effect=OSError) as load,
        ):
            with patch.object(torch.version, "cuda", None):
                self.assertIsNone(blas._load_library())
            with patch.object(torch.version, "cuda", "12.8"):
                load.assert_not_called()
                self.assertIsNone(blas._load_library())
                load.assert_called_once_with("libcublas.so.12")


def _triton_decoder(x, signature, options, run):
    # Exercise both accumulation modes even if a profile chooses cuDNN for both.
    backend = "conv" if signature[0] == "decoder_residual" else "triton"
    return run(next(choice for choice in options if choice[0] == backend))


def capture(fn, args, stream):
    from irodori_tts.velocity_graphs import _capture

    current = torch.cuda.current_stream(stream.device)
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        fn(*args)
        result = _capture(graph, None, fn, *args)
    current.wait_stream(stream)
    return graph, result


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability()[0] >= 8
    and importlib.util.find_spec("triton"),
    "requires CUDA SM80+ and Triton",
)
class KernelTests(unittest.TestCase):
    dtype = torch.float16

    def setUp(self):
        self.rng = torch.Generator(device="cuda").manual_seed(27)

    def rand(self, *size):
        return torch.randn(*size, dtype=self.dtype, device="cuda", generator=self.rng)

    @unittest.skipUnless(
        importlib.util.find_spec("cutlass") and importlib.util.find_spec("tvm_ffi"),
        "requires CuTe DSL and TVM FFI",
    )
    def test_cute_fusions_and_triton_fallback(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        def choose(x, signature, options, run):
            return run(("cutedsl", (128,)))

        eps = 1e-3
        start = torch.tensor([0, 11, 79], device="cuda")
        norm = SimpleNamespace(weight=self.rand(1280), eps=eps)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm, heads=20, head_dim=64)
        combined = self.rand(3, 129, 5120)
        kv = tuple(self.rand(3, 192, 20, 64) for _ in range(2))
        expected = tuple(v.clone() for v in kv)
        with patch.object(f16, "_cute", return_value=None):
            ref_q, ref_k = f16.qk(combined, attn, start, expected)
        with patch.object(f16, "dispatch", choose):
            q, k = f16.qk(combined, attn, start, kv)
        for actual, target in ((q, ref_q), (k, ref_k), (kv[1], expected[1])):
            torch.testing.assert_close(actual, target, atol=0.004, rtol=0.002)

        with patch.object(f16, "dispatch", choose):
            graph, (q, k) = capture(
                lambda x: f16.qk(x, attn, start, kv), (combined,), torch.cuda.Stream()
            )
        combined.neg_()
        graph.replay()
        torch.testing.assert_close(q, -ref_q, atol=0.004, rtol=0.002)
        torch.testing.assert_close(k[:, :129], -ref_k[:, :129], atol=0.004, rtol=0.002)
        self.assertTrue(torch.equal(k[:, 129:], expected[0][:, 129:]))

        x = self.rand(2, 97, 768).transpose(1, 2)
        alpha = self.rand(768).abs() + 0.1
        for bias in (None, self.rand(768)):
            with patch.object(f16, "_cute", return_value=None):
                expected = f16.snake(x, alpha, bias)
            with patch.object(f16, "dispatch", choose):
                actual = f16.snake(x, alpha, bias)
            torch.testing.assert_close(
                actual, expected, atol=0.001, rtol=torch.finfo(self.dtype).eps
            )

    @torch.inference_mode()
    def test_guided_step_matches_independent_branches(self):
        from irodori_tts.kernels.triton.guidance import guided_step

        # Exercise a non-current input device when a second GPU is available.
        current = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
        for batch in (1, 2):
            x = self.rand(batch, 375, 32)
            for scales in ((), (3.0, 5.0), (0.135, 1.0, 5.0, 6.3)):
                branches = self.rand((len(scales) + 1) * batch, 384, 32)[:, :375]
                full, *dropped = branches.split(batch)
                velocity = full
                for scale, branch in zip(scales, dropped, strict=True):
                    velocity = velocity + scale * (full - branch)
                step = -0.024975
                expected = x + velocity * step
                with torch.cuda.device(current):
                    actual = guided_step(x, branches, scales, step)
                    self.assertEqual(torch.cuda.current_device(), current)
                self.assertTrue(torch.equal(actual, expected))

    def test_pack_kv_replay_switches_between_strided_sources(self):
        from irodori_tts.kernels.triton.norm import pack_kv

        # Frame rows come from joined QKVG. Context rows interleave layers.
        _, k, v, _ = self.rand(1, 7, 4, 20, 64).unbind(2)
        ck, cv = self.rand(2, 1, 5, 3, 20, 64)[:, :, :, 1]
        index = torch.arange(6, device="cuda")
        graph, outputs = capture(pack_kv, (k, v, ck, cv, index), torch.cuda.Stream())
        index.copy_(torch.tensor([7, 6, 11, 0, 7, 1], device="cuda"))
        graph.replay()
        for actual, frames, context in ((outputs[0], k, ck), (outputs[1], v, cv)):
            expected = torch.cat((frames[0], context[0]))[index]
            self.assertTrue(torch.equal(actual, expected))

    def test_modulation_residual_and_rms(self):
        from irodori_tts.kernels.triton.norm import norm

        x = self.rand(2, 35, 1280)
        residual = self.rand(*x.shape)
        m = self.rand(3, 1280)
        expected = torch.addcmul(residual.float(), x.float(), m[2].float()).to(self.dtype)
        y = norm(x, m, 1e-5, mod=True, residual=residual, gate=m[2])
        torch.testing.assert_close(residual, expected)
        target = F.rms_norm(expected.float(), (1280,), eps=1e-5) * m[1] + m[0]
        torch.testing.assert_close(y, target.to(self.dtype), atol=0.002, rtol=0.002)

    def test_gates_and_projection(self):
        from irodori_tts.kernels.f16_dispatcher import half_linear
        from irodori_tts.kernels.triton.norm import gated_product

        x = self.rand(2, 47, 7360)
        a, b = x.chunk(2, -1)
        # Rounding SiLU to a neighbouring half before multiplication can shift the product.
        tol = {"rtol": 2e-3, "atol": 1e-5} if self.dtype == torch.float16 else {}
        torch.testing.assert_close(gated_product(a, b, silu=True), F.silu(a) * b, **tol)
        gate = self.rand(2, 47, 5120)[..., 3840:]
        y = self.rand(2, 47, 1280)
        torch.testing.assert_close(gated_product(gate, y), gate.sigmoid() * y)
        w = self.rand(256, 1280) * 0.03
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = half_linear(y, w)
            target = F.linear(y, w)
            self.assertLess((actual - target).norm() / target.norm(), 0.005)

    def test_column_first_projection_tails(self):
        from irodori_tts.kernels.triton.gemm import linear

        # Use an asymmetric grid with a partial tile on each axis.
        x = self.rand(3, 67, 128)
        w = self.rand(139, 128)
        half = self.dtype == torch.float16
        expected = linear(x, w, (64, 64), fp16_accum=half)
        actual = linear(x, w, (64, 64), fp16_accum=half, n_first=True)
        self.assertTrue(torch.equal(actual, expected))

    @torch.inference_mode()
    def test_swiglu_joined_weights_and_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.kernels.triton.gemm import linear
        from irodori_tts.kernels.triton.norm import gated_product

        x = self.rand(3, 47, 1280)
        weight = self.rand(7360, 1280) * 0.02
        stream = torch.cuda.Stream()
        for half in [True, False] if self.dtype == torch.float16 else [False]:
            options = f16._swiglu_options(x.device, half)
            self.assertIn("triton", {name for name, _ in options})
            # Exercise partial M and N tiles with different data in each half of the weight.
            for choice in options:
                if choice[0] == "gemm":
                    continue

                def select(tensor, signature, candidates, run, choice=choice, half=half):
                    self.assertEqual(signature, ("swiglu", 141, half))
                    self.assertIn(choice, candidates)
                    return run(choice)

                def apply(x, weight, half=half):
                    return f16.swiglu(x, weight, fp16_accum=half)

                with self.subTest(choice=choice, half=half), patch.object(f16, "dispatch", select):
                    graph, actual = capture(apply, (x, weight), stream)
                    weight[3680:].neg_()
                    x.neg_()
                    graph.replay()
                    ref = linear(x, weight, (128, 128), fp16_accum=half)
                    expected = gated_product(*ref.chunk(2, -1), silu=True)
                    self.assertEqual(actual.shape, (3, 47, 3680))
                    self.assertEqual(actual.dtype, self.dtype)
                    error = (actual.float() - expected.float()).norm() / expected.float().norm()
                    self.assertLess(error, 1e-4)
                    del graph, actual

    def test_swiglu_fallback(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        def select(tensor, signature, candidates, run, **kwargs):
            self.assertEqual(signature[0], "gemm")
            return run(("torch", ()))

        with patch.object(f16, "dispatch", select):
            for n, offset in ((192, 0), (7360, 1)):
                x = self.rand(1280 * 5 + offset)[offset:].view(5, 1280)
                weight = self.rand(n, 1280) * 0.01
                expected = f16.gated_product(*F.linear(x, weight).chunk(2, -1), silu=True)
                actual = f16.swiglu(x, weight, fp16_accum=False)
                self.assertTrue(torch.equal(actual, expected))

    @torch.inference_mode()
    def test_split_k_graph_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        stream = torch.cuda.Stream()
        x = self.rand(3, 41, 3680)
        w = self.rand(1280, 3680) * 0.02
        for half in [True, False] if self.dtype == torch.float16 else [False]:
            options = f16._split_options(123, 1280, 3680, half, True)
            choices = [
                next(c for c in options if c[0] == name and c[1][-1] == 8)
                for name in ("triton_split", "triton_atomic")
            ]
            for choice in choices:

                def select(x, sig, candidates, run, *, choice=choice, **kwargs):
                    self.assertIn(choice, candidates)
                    return run(choice)

                def apply(x, w, half=half):
                    return f16.half_linear(x, w, fp16_accum=half)

                with (
                    self.subTest(choice=choice, half=half),
                    patch.object(f16, "dispatch", select),
                ):
                    graph, y = capture(apply, (x, w), stream)
                    x.neg_()
                    graph.replay()
                    first = y.clone()
                    graph.replay()
                    ref = x.float() @ w.float().T
                    self.assertLess((y.float() - ref).norm() / ref.norm(), 0.005)
                    if choice[0] == "triton_split":
                        self.assertTrue(torch.equal(y, first))

    def test_projection_profile_miss_respects_accumulation(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.kernels.tuning import autotune

        x, w = self.rand(7, 64), self.rand(96, 64)
        with (
            patch.object(autotune, "_choices", {}),
            patch.object(autotune, "_mode", return_value="off"),
            patch.object(autotune, "lookup", return_value=None),
            patch.object(f16.blas, "available", return_value=True),
            patch.object(f16.blas, "hgemm") as hgemm,
        ):
            f16.half_linear(x, w, fp16_accum=False)
            hgemm.assert_not_called()
            f16.half_linear(x, w, fp16_accum=True)
            self.assertEqual(hgemm.called, self.dtype == torch.float16)

    def test_split_k_policy(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        x, w = self.rand(128, 3680), self.rand(1280, 3680)
        for model, global_mode in ((False, False), (True, False), (False, True)):
            with (
                self.subTest(model=model, global_mode=global_mode),
                patch.object(
                    torch, "are_deterministic_algorithms_enabled", return_value=global_mode
                ),
                patch.object(f16, "dispatch") as dispatch,
            ):
                f16.half_linear(x, w, deterministic=model)
                candidates = dict(dispatch.call_args.args[2])
                allow = not (model or global_mode)
                self.assertIn("triton_split", candidates)
                self.assertEqual("triton_atomic" in candidates, allow)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 12
        and importlib.util.find_spec("cutlass")
        and importlib.util.find_spec("tvm_ffi"),
        "requires SM12x and CuTe DSL",
    )
    def test_packed_projection_edges_and_graph_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        if self.dtype != torch.float16:
            self.skipTest("requires FP16 accumulation")
        stream = torch.cuda.Stream()
        for n, k, backend, tile in (
            (1280, 3680, "cutedsl", (96, 96, 64, 4, 2, 2)),
            (1280, 1280, "cutedsl", (192, 192, 32, 3, 4, 2)),
            (1280, 3680, "cutedsl_tma", (144, 128, 64, 2, 4, 2, 2, 1)),
            (5120, 1280, "cutedsl_tma", (128, 192, 64, 2, 2, 4, 2, 0)),
        ):
            # The last block is partial in both axes. A nonzero K tail in the
            # down projection must survive the masked or zero-filled load.
            x = self.rand(3, 67, k)
            w = self.rand(n, k) * 0.02

            def select(tensor, signature, options, run, *, trial, choice=(backend, tile)):
                if choice not in options:
                    choice = (choice[0], (*choice[1], 1))
                self.assertIn(choice, options)
                return run(choice)

            with self.subTest(tile=tile), patch.object(f16, "dispatch", select):
                graph, actual = capture(f16.half_linear, (x, w), stream)
                x.neg_()
                graph.replay()
                self.assertEqual(actual.shape, (3, 67, n))
                self.assertEqual(actual.dtype, self.dtype)
                expected = F.linear(x.float(), w.float())
                self.assertLess((actual.float() - expected).norm() / expected.norm(), 0.009)
                with patch.object(f16, "projection_orders", return_value=(1,)):
                    self.assertTrue(torch.equal(actual, f16.half_linear(x, w)))
                del actual, graph

    def test_tuned_gemm_graph_replay(self):
        from irodori_tts.kernels.f16_dispatcher import half_linear

        stream = torch.cuda.Stream()
        for m, n, k in [
            (375, 7360, 1280),
            (2250, 1280, 3680),
            (2250, 1280, 1280),
            (2304, 1280, 3680),
            (2304, 1280, 1280),
            (3000, 5120, 1280),
        ]:
            x = self.rand(m, k)
            w = self.rand(n, k) * 0.02
            g, result = capture(half_linear, (x, w), stream)
            x.neg_()
            g.replay()
            expected = F.linear(x, w)
            self.assertLess((result - expected).norm() / expected.norm(), 0.007)
            del result, g

    @torch.inference_mode()
    def test_fused_latent_encoder_and_replay(self):
        from irodori_tts.conditioning_graphs import FusedLatentEncoder
        from irodori_tts.encoders import LatentEncoder

        reference = (
            LatentEncoder(
                in_dim=128,
                dim=768,
                layers=2,
                heads=12,
                mlp_ratio=2.6,
                norm_eps=1e-5,
                dropout=0,
            )
            .eval()
            .to(device="cuda", dtype=self.dtype)
        )
        keys = tuple(reference.state_dict())
        encoder = FusedLatentEncoder(reference).eval()
        self.assertEqual(tuple(encoder.state_dict()), keys)
        for t in (1, 29, 6, 32, 45, 101):
            x = self.rand(3, t, 128)
            lengths = torch.tensor([t, t // 2, 0], device="cuda")
            mask = torch.arange(t, device="cuda")[None, :] < lengths[:, None]
            expected = reference(x, mask)
            eager = encoder(x, mask)
            graph, y = capture(encoder, (x, mask), torch.cuda.Stream())
            x.masked_fill_(~mask[..., None], 2.0)
            graph.replay()
            self.assertTrue(torch.equal(y, eager))
            self.assertEqual(y.dtype, self.dtype)
            self.assertEqual(y[~mask].count_nonzero(), 0)
            self.assertLess(
                (y - expected).norm() / expected.norm(),
                0.02 if self.dtype == torch.bfloat16 else 0.003,
            )
            mask.zero_()
            graph.replay()
            self.assertEqual(y.count_nonzero(), 0)

    def test_pack_key_mask_across_blocks(self):
        from irodori_tts.kernels.triton.attention import pack_key_mask

        mask = torch.ones(4, 67 * 32, dtype=torch.bool, device="cuda")
        mask[1, 31] = False
        mask[2, 64 * 32 + 1] = False
        mask[3] = False
        prefix = self.dtype == torch.float16
        packed = pack_key_mask(mask, prefix=prefix)
        self.assertEqual(packed.shape, (4, 67 + int(prefix)))
        shifts = torch.arange(32, device=mask.device)
        actual = (packed[:, :67, None] >> shifts) & 1
        self.assertTrue(torch.equal(actual.bool().flatten(1), mask))
        if prefix:
            self.assertEqual(packed[:, -1].tolist(), [67, 0, 64, 0])

    @unittest.skipUnless(
        importlib.util.find_spec("cutlass") and importlib.util.find_spec("tvm_ffi"),
        "requires CuTe DSL and TVM FFI",
    )
    def test_packed_mask_replay_changes_dense_prefix(self):
        from irodori_tts.kernels.cutedsl.attention import attention
        from irodori_tts.kernels.f16_dispatcher import prepare_key_mask

        q, combined = self.rand(3, 77, 20, 64), self.rand(3, 77, 5120)
        k, v = self.rand(3, 192, 20, 64), self.rand(3, 192, 20, 64)
        mask = torch.ones(3, 192, dtype=torch.bool, device="cuda")
        stream = torch.cuda.Stream()
        project, packed = capture(prepare_key_mask, (mask, self.dtype), stream)
        project.replay()
        tiles = (32, 64) if self.dtype == torch.bfloat16 else (32,)
        for n in tiles:

            def attend(keys, tile=n):
                return attention(q, k, v, keys, combined, n=tile)

            step, out = capture(attend, (packed,), stream)
            for first in (0, 31, 32, 64, 95, 161, 192):
                mask.fill_(True)
                mask[0, first::7] = False
                mask[1, :first] = False
                mask[2, first:] = False
                project.replay()
                step.replay()
                torch.testing.assert_close(out, attend(mask), atol=0, rtol=0)

    def test_chunked_projection_promotes_partial_sums_and_replays(self):
        from irodori_tts.kernels.triton.gemm import linear

        if self.dtype == torch.bfloat16:
            self.skipTest("Partial FP16 sums require FP16 inputs")

        def project(x, w):
            return linear(x, w, (64, 64), fp16_accum=True, chunk_size=512)

        for k in (1024, 1280, 3680):
            x = self.rand(2, 67, k)
            w = self.rand(91, k) * 0.03
            graph, out = capture(project, (x, w), torch.cuda.Stream())
            x.neg_()
            graph.replay()
            expected = sum(
                linear(a.contiguous(), b.contiguous(), (64, 64), fp16_accum=True).float()
                for a, b in zip(x.split(512, -1), w.split(512, -1), strict=True)
            )
            torch.testing.assert_close(out, expected.half(), rtol=0, atol=0)
            unrolled = linear(x, w, (128, 64), fp16_accum=True, chunk_size=512, unroll=2)
            torch.testing.assert_close(unrolled, expected.half(), rtol=0, atol=0)
            # A 64-product chunk ends exactly at each unrolled loop boundary.
            short = linear(x, w, (128, 64), fp16_accum=True, chunk_size=64, unroll=2)
            rolled = linear(x, w, (128, 64), fp16_accum=True, chunk_size=64)
            torch.testing.assert_close(short, rolled, rtol=0, atol=0)

        # Two positive chunks overflow an FP16 running sum before the tail cancels it.
        x = x.new_ones(17, 1280)
        w = w.new_full((65, 1280), 80)
        w[:, 1024:] = -80
        self.assertTrue((project(x, w) == 61440).all())

    def test_wide_accumulation_avoids_intermediate_overflow(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        # The first half of the dot product exceeds FP16 range before cancellation.
        x = torch.full((32, 64), 64, device="cuda", dtype=self.dtype)
        w = x.clone()
        w[:, 32:] = -64
        q = x.view(1, 32, 1, 64).expand(-1, -1, 20, -1).contiguous()
        k = w.view(1, 32, 1, 64).expand(-1, -1, 20, -1).contiguous()
        k = k.repeat(1, 2, 1, 1)
        v = torch.ones_like(k)
        mask = torch.ones(1, 64, device="cuda", dtype=torch.bool)
        packed = f16.prepare_key_mask(mask, self.dtype)
        combined = x.new_zeros(1, 32, 5120)

        def check_options(x, signature, options, run, **kwargs):
            self.assertFalse(signature[-1])
            self.assertNotIn(("cublas", ()), options)
            for choice in options:
                with self.subTest(op=signature[0], choice=choice):
                    actual = run(choice)
                    expected = 0.5 if signature[0] == "attention" else 0.0
                    self.assertTrue((actual == expected).all())

        with patch.object(f16, "dispatch", check_options):
            f16.half_linear(x, w, fp16_accum=False)
            f16.attention(q, k, v, mask, combined, packed_mask=packed, fp16_accum=False)

    @torch.inference_mode()
    def test_shared_context_matches_expanded_cfg_rows(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.velocity_ops import FusedOps

        # Two original rows, two mask-only copies, and one distinct tag-drop row.
        # A 64-key tile crosses from target into context at position 96.
        b, t, width = 5, 96, 75
        q = self.rand(b, t, 20, 64)
        gate = self.rand(b, t, 1280)
        valid = self.rand(b, t + width) > -1
        valid[0, :t] = True
        valid[2, t:] = False
        start = torch.zeros(b, dtype=torch.long, device="cuda")
        sources = self.rand(2, 3, width, 2, 20, 64)
        ops = FusedOps(
            start, valid[:, :t], valid, *sources, 2, 1, fp16_accum=True, deterministic=True
        )
        self.assertEqual(ops.kv[0].size(0), b * t + 2 * 3 * (192 - t))
        index = torch.tensor([0, 1, 0, 1, 2], device="cuda")
        for layer, layout in enumerate(ops.layouts):
            expanded = []
            for dst, src in zip(ops.target, sources, strict=True):
                dst.copy_(self.rand(*q.shape))
                context = F.pad(src[index, :, layer], (0, 0, 0, 0, 0, 192 - t - width))
                expanded.append(torch.cat((dst, context), 1))

            def attend(kv, context=None):
                return f16.attention(
                    q, *kv, ops.valid, gate, packed_mask=ops.packed_mask, context=context
                )

            def run_all(x, signature, options, run):
                return {choice: run(choice).clone() for choice in options}

            with patch.object(f16, "dispatch", run_all):
                expected = attend(expanded)
                actual = attend(ops.kv, layout)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_shared_context_past_int32_element_offset(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.kernels.workspace import ContextLayout

        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 10 << 30:
            self.skipTest("Large K/V offset check needs 10 GiB of free device memory")
        # One shared row and its tag-drop row straddle the signed offset limit.
        # Keep a zero prefix so a wrapped read stays inside the allocation.
        pad = 2**31
        base = pad // 1280 - 32
        storage = torch.empty(pad + (base + 64) * 1280, device="cuda", dtype=self.dtype)
        storage[: 64 * 1280].zero_()
        kv = storage[pad:].view(-1, 20, 64)
        kv[:64].zero_()
        kv[base:].fill_(1)
        q = kv.new_zeros(2, 32, 20, 64)
        mask = torch.zeros(2, 64, device="cuda", dtype=torch.bool)
        mask[:, -1] = True
        layout = ContextLayout(64, base, 1, 1)

        def check_all(x, signature, options, run):
            for choice in options:
                with self.subTest(choice=choice):
                    y = run(choice)
                    self.assertTrue((y == 0.5).all().item())

        with patch.object(f16, "dispatch", check_all):
            f16.attention(q, kv, kv, mask, q.view(2, 32, 1280), context=layout)

    def test_gated_attention_partial_tiles_and_empty_mask(self):
        for width in (64, 192, 193, 224):
            with self.subTest(width=width):
                self.check_gated_attention(width)

    def check_gated_attention(self, width):
        from irodori_tts.kernels.f16_dispatcher import attention as gated_attention
        from irodori_tts.kernels.triton.attention import pack_key_mask

        q = self.rand(3, 121, 20, 64)
        k, v = self.rand(3, width, 20, 64), self.rand(3, width, 20, 64)
        mask = self.rand(3, width) > 0
        mask[0] = False
        mask[1, :128] = False
        combined = self.rand(3, 121, 5120)
        gate = combined[..., 3840:]
        y = gated_attention(q, k, v, mask, combined)
        self.assertTrue(torch.equal(y, gated_attention(q, k, v, mask, gate.contiguous())))
        ref = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask[:, None, None, :],
        )
        ref = ref.transpose(1, 2).reshape_as(y) * gate.sigmoid()
        tol = 0.012 if self.dtype == torch.bfloat16 else 0.002
        torch.testing.assert_close(y, ref, atol=tol, rtol=tol)
        for prefix in (False, True):
            bits = pack_key_mask(mask, prefix=prefix)
            actual = gated_attention(q, k, v, bits, combined)
            torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
            self.assertEqual(actual[0].count_nonzero(), 0)
        if (
            width % 32 == 0
            and importlib.util.find_spec("cutlass")
            and importlib.util.find_spec("tvm_ffi")
        ):
            from irodori_tts.kernels.cutedsl.attention import attention

            for n in (32, 64):
                if width % n == 0:
                    with self.subTest(tile=n):
                        actual = attention(q, k, v, mask, combined, n=n)
                        self.assertTrue(
                            torch.equal(actual, attention(q, k, v, mask, gate.contiguous(), n=n))
                        )
                        torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
                        self.assertEqual(actual[0].count_nonzero(), 0)

    @torch.inference_mode()
    def test_qkvg_projection_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        x = self.rand(3, 43, 1280)
        weight = self.rand(5120, 1280) * 0.02
        start = torch.tensor([0, 113, 402], device="cuda")
        attn = SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-6),
            k_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-6),
        )
        kv = tuple(self.rand(3, 96, 20, 64) for _ in range(2))
        context = [v[:, 43:].clone() for v in kv]
        stream = torch.cuda.Stream()
        opts = f16._qkvg_options(x.device, self.dtype == torch.float16)
        # Each CuTe warp grid or Triton head width changes the cache indexing.
        choices = {}
        for backend, tile in opts:
            if backend != "gemm":
                key = tile if backend == "cutedsl" else tile[1]
                choices.setdefault((backend, key), (backend, tile))
        self.assertTrue(choices)
        for choice in choices.values():

            def select(x, signature, options, run, choice=choice, **kwargs):
                self.assertIn(choice, options)
                return run(choice)

            def apply(x, start):
                return f16.qkvg(x, weight, attn, start, kv, fp16_accum=True)

            with self.subTest(choice=choice), patch.object(f16, "dispatch", select):
                graph, (q, k, gate) = capture(apply, (x, start), stream)
            x.neg_()
            start.add_(91)
            graph.replay()
            combined = f16.half_linear(x, weight, deterministic=True)
            expected = tuple(torch.empty_like(v) for v in kv)
            q0, k0 = f16.qk(combined, attn, start, expected)
            self.assertEqual(gate.shape, x.shape)
            for actual, ref in (
                (q, q0),
                (k[:, :43], k0[:, :43]),
                (kv[1][:, :43], expected[1][:, :43]),
                (gate, combined[..., 3840:]),
            ):
                self.assertLess((actual.float() - ref.float()).norm() / ref.float().norm(), 0.006)
            for dst, prior in zip(kv, context, strict=True):
                self.assertTrue(torch.equal(dst[:, 43:], prior))

    def test_qk_rotates_only_the_first_ten_heads(self):
        from irodori_tts.kernels.triton.norm import qk

        x = self.rand(2, 37, 5120)
        starts = torch.tensor([0, 533], device="cuda")
        attn = SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-5),
            k_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-5),
        )
        plain = qk(x, attn, starts)
        kv = tuple(self.rand(2, 55, 20, 64) for _ in range(2))
        context = [t[:, 37:].clone() for t in kv]
        q, k = qk(x, attn, starts, kv)
        self.assertTrue(torch.equal(plain[0], q))
        self.assertTrue(torch.equal(plain[1], k[:, :37]))
        self.assertTrue(torch.equal(kv[1][:, :37], x[..., 2560:3840].view_as(q)))
        for t, preserved in zip(kv, context, strict=True):
            self.assertTrue(torch.equal(t[:, 37:], preserved))
        for i, y in enumerate(plain):
            w = (attn.q_norm, attn.k_norm)[i].weight
            ref = F.rms_norm(x.chunk(4, -1)[i].reshape_as(y).float(), (64,), eps=1e-5) * w
            target = half_rotary(ref, starts[:, None] + torch.arange(37, device="cuda"))
            tol = max(0.002, torch.finfo(self.dtype).eps)
            torch.testing.assert_close(y, target.to(self.dtype), atol=0.002, rtol=tol)

    def test_decoder_storage_buckets_preserve_exact_lengths(self):
        from irodori_tts.kernels.triton.codec import empty_activation

        x = torch.empty(0, dtype=self.dtype, device="meta")
        capacities = set()
        for seconds in range(2, 61):
            for channels, rate in ((96, 48000), (192, 24000)):
                shape = (1, seconds * rate, channels)
                y = empty_activation(x, *shape)
                self.assertEqual(y.shape, shape)
                self.assertTrue(y.is_contiguous())
                capacity = y.untyped_storage().nbytes()
                self.assertLess(capacity, 2 * y.nbytes)
                capacities.add(capacity)
        self.assertEqual(len(capacities), 5)

    def test_snake_channels_last(self):
        from irodori_tts.kernels.triton.codec import snake

        x = self.rand(2, 96, 351)
        a = self.rand(1, 96, 1)
        expected = x.float() + (a.float() * x.float()).sin().square() / (a.float() + 1e-9)
        torch.testing.assert_close(snake(x, a), expected.to(self.dtype), atol=0.001, rtol=0.001)
        bias, skip = self.rand(96), self.rand(*x.shape)
        shifted = x + bias[None, :, None]
        self.assertTrue(torch.equal(snake(x, a, bias), snake(shifted, a)))
        self.assertTrue(torch.equal(snake(x, None, bias, skip), shifted + skip))

    @unittest.skipUnless(torch.backends.cudnn.is_available(), "requires cuDNN")
    @torch.inference_mode()
    def test_cudnn_decoder_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        def select(x, signature, options, run):
            self.assertIn(("cudnn", ()), options)
            return run(("cudnn", ()))

        # Use two clips and a partial time tile. Bias is applied once before
        # Snake, and the pointwise convolution adds a separate residual.
        x = self.rand(2, 37, 384).transpose(1, 2)
        up = self.rand(384, 1, 16, 192).permute(0, 3, 1, 2) * 0.02
        w = self.rand(192, 1, 7, 192).permute(0, 3, 1, 2) * 0.02
        proj = self.rand(192, 192, 1, 1) * 0.03
        b0, b1, b2 = (self.rand(192) * 0.1 for _ in range(3))
        alpha = self.rand(192).abs() + 0.1

        def apply(x):
            y = f16.upsample(x, up, b0, True)
            h = f16.decoder_conv(y, w, b1, alpha=alpha, dilation=9)
            return y, h, f16.decoder_conv(h, proj, b2, skip=y)

        with patch.object(f16, "dispatch", select):
            graph, outputs = capture(apply, (x,), torch.cuda.Stream())
        x.neg_()
        x[1].zero_()
        graph.replay()
        y = F.conv_transpose2d(x.unsqueeze(2), up, b0, stride=(1, 8), padding=(0, 4))
        h = F.conv2d(y, w, padding=(0, 27), dilation=(1, 9)).squeeze(2)
        h = f16.snake(h, alpha, bias=b1)
        z = F.conv2d(h.unsqueeze(2), proj).squeeze(2) + b2[:, None] + y.squeeze(2)
        for result, ref in zip(outputs, (y.squeeze(2), h, z), strict=True):
            self.assertTrue(result.transpose(1, 2).is_contiguous())
            torch.testing.assert_close(result, ref)

    @torch.inference_mode()
    def test_decoder_upsampling_clip_edges_and_bias(self):
        from irodori_tts.dacvae_f16 import ChannelsLastConv

        for c, stride in ((768, 12), (384, 10), (192, 8), (96, 2)):
            with self.subTest(channels=c):
                layer = torch.nn.ConvTranspose1d(
                    2 * c,
                    c,
                    2 * stride,
                    stride=stride,
                    padding=stride // 2,
                    device="cuda",
                    dtype=self.dtype,
                )
                layer.weight.copy_(self.rand(*layer.weight.shape) * (4 * c) ** -0.5)
                layer.bias.copy_(self.rand(c) * 0.05)
                fast = ChannelsLastConv(layer, in_decoder=True)
                plain = ChannelsLastConv(layer)
                self.assertTrue(fast.fast_upsample)
                self.assertTrue(fast.wide_upsample)
                narrow = ChannelsLastConv(layer, in_decoder=True, decoder_fp16_accum=True)
                self.assertEqual(narrow.wide_upsample, c == 96)
                self.assertFalse(plain.fast_upsample)
                for t in (1, 128, 259):
                    x = self.rand(2, t, 2 * c).transpose(1, 2)
                    x[1].zero_()
                    y = fast(x)
                    self.assertEqual(y.shape, (2, c, t * stride))
                    self.assertTrue(y.transpose(1, 2).is_contiguous())
                    self.assertTrue(torch.equal(y[1], layer.bias[:, None].expand_as(y[1])))
                    ref = plain(x)
                    self.assertLess((y - ref).norm() / ref.norm(), 0.004 if c != 96 else 0.001)
                    self.assertTrue(torch.equal(fast(x, bias=False), plain(x, bias=False)))
                self.assertTrue(torch.equal(fast(x.contiguous()), plain(x.contiguous())))

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and importlib.util.find_spec("cutlass")
        and importlib.util.find_spec("tvm_ffi"),
        "requires SM90+ and CuTe DSL",
    )
    @torch.inference_mode()
    def test_decoder_residual_shared_tile_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        # Only one sample in the final tile is valid. A nonzero adjacent
        # clip makes an unmasked read across the batch boundary visible.
        x = self.rand(2, 65, 96).transpose(1, 2)
        skip = self.rand(2, 65, 96).transpose(1, 2)
        w = self.rand(96, 1, 7, 96).permute(0, 3, 1, 2) * 0.03
        proj = self.rand(96, 96, 1, 1) * 0.1
        bias, proj_bias = self.rand(96), self.rand(96)
        alpha = self.rand(96).abs() + 0.1
        stream = torch.cuda.Stream()

        def select(tensor, signature, options, run):
            self.assertEqual(signature[0], "decoder_residual")
            self.assertIn(("cutedsl", ()), options)
            return run(("cutedsl", ()))

        for wide in [False, True] if self.dtype == torch.float16 else [True]:
            for d in (1, 3, 9):

                def apply(x, skip, d=d, wide=wide):
                    return f16.decoder_residual(
                        x, w, bias, alpha, d, proj, proj_bias, skip, wide=wide
                    )

                with patch.object(f16, "dispatch", select):
                    graph, actual = capture(apply, (x, skip), stream)
                x.neg_()
                skip.neg_()
                graph.replay()
                # Match the fused kernel's accumulation mode for the reference.
                with patch.object(f16, "dispatch", _triton_decoder):
                    h = f16.decoder_conv(x, w, bias, alpha=alpha, dilation=d, wide=wide)
                    expected = f16.decoder_conv(h, proj, proj_bias, skip=skip)
                torch.testing.assert_close(
                    actual, expected, atol=2 * torch.finfo(self.dtype).eps, rtol=0.001
                )
                del graph, actual

    @torch.inference_mode()
    @patch("irodori_tts.kernels.f16_dispatcher.dispatch", new=_triton_decoder)
    def test_decoder_residual_padding_and_partial_tiles(self):

        from irodori_tts.dacvae_f16 import ChannelsLastConv, Snake, SnakeResidual

        def activation(c):
            return Snake(SimpleNamespace(alpha=self.rand(1, c, 1).abs() + 0.1))

        def conv(c, size, d):
            layer = torch.nn.Conv1d(
                c, c, size, padding=d * (size // 2), dilation=d, device="cuda", dtype=self.dtype
            )
            scale = (c * size) ** -0.5
            layer.weight.uniform_(-scale, scale, generator=self.rng)
            layer.bias.uniform_(-scale, scale, generator=self.rng)
            return ChannelsLastConv(layer)

        for c, dilation in [(96, 9), (192, 3), (384, 1)]:
            with self.subTest(channels=c, dilation=dilation):
                layers = torch.nn.Sequential(
                    activation(c), conv(c, 7, dilation), activation(c), conv(c, 1, 1)
                )
                reference = SnakeResidual(layers)
                fused = SnakeResidual(layers, in_decoder=True, decoder_fp16_accum=True)
                self.assertFalse(fused.wide)
                self.assertFalse(reference.fused_decoder)
                self.assertTrue(fused.fused_decoder)
                x = self.rand(2, 259, c).transpose(1, 2)
                x[1].zero_()
                y = fused(x)
                self.assertEqual(y.dtype, self.dtype)
                self.assertEqual(y.stride(), x.stride())
                expected = reference(x)
                atol = max(0.004, 2 * torch.finfo(self.dtype).eps)
                torch.testing.assert_close(y, expected, atol=atol, rtol=0.001)
                if self.dtype == torch.bfloat16:
                    self.assertLess((y - expected).float().norm() / expected.float().norm(), 0.001)
                self.assertTrue(torch.equal(fused(x.contiguous()), reference(x.contiguous())))
                if c == 96:
                    wide = SnakeResidual(layers, in_decoder=True)
                    self.assertTrue(wide.wide)
                    if self.dtype == torch.bfloat16:
                        self.assertTrue(torch.equal(wide(x), y))
                    else:
                        torch.testing.assert_close(wide(x), expected, atol=0.002, rtol=0.001)
                        self.assertFalse(torch.equal(wide(x), y))


class BF16KernelTests(KernelTests):
    dtype = torch.bfloat16

    def test_projection_preserves_bf16_range(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        x = torch.full((35, 128), 2**17, device="cuda", dtype=self.dtype)
        weight = torch.full((70, 128), 2**-7, device="cuda", dtype=self.dtype)

        def check_tiles(x, signature, options, run, **kwargs):
            self.assertNotIn(("cublas", ()), options)
            self.assertFalse(signature[-1])
            for tile in options:
                torch.testing.assert_close(run(tile), F.linear(x, weight), rtol=0, atol=0)

        with patch.object(f16, "dispatch", check_tiles):
            f16.half_linear(x, weight)


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability()[0] >= 8
    and importlib.util.find_spec("triton"),
    "requires CUDA and Triton",
)
class DurationKernelTests(unittest.TestCase):
    def test_frame_totals_near_auto_split_threshold(self):
        from irodori_tts.kernels.triton.duration import sum_duration

        expected = torch.tensor([1499, 1500, 1501, 1520], device="cuda")
        mask = torch.ones(4, 100, device="cuda", dtype=torch.bool)
        units = torch.zeros_like(mask, dtype=torch.int32)
        sources = torch.full((4, 1, 100), -1, device="cuda", dtype=torch.int32)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                tokens = torch.full_like(mask, 15, dtype=dtype)
                tokens[:, -1] = expected - 99 * 15
                zeros = torch.zeros_like(tokens)
                log_frames = sum_duration(mask, units, sources, (tokens, zeros, zeros))
                self.assertEqual(log_frames.dtype, torch.float32)
                self.assertEqual(torch.expm1(log_frames).round().tolist(), expected.tolist())

    def setUp(self):
        self.rng = torch.Generator(device="cuda").manual_seed(234)
        self.codes = torch.tensor(
            [0, 0, 0, 5, 2, 9, 7, 11, 0, 0, 0, 0], device="cuda", dtype=torch.int8
        )

    def test_packed_layout_matches_flat_tokens(self):
        from irodori_tts.kernels.triton.duration import layout

        tables = SimpleNamespace(
            bracket_codes=self.codes,
            scope_open_ids=torch.tensor([8, 10], device="cuda"),
            scope_close_ids=torch.tensor([9, 11], device="cuda"),
        )
        for t in (1, 30, 32, 47, 195, 1024):
            with self.subTest(width=t):
                ids = torch.randint(0, 12, (8, t), device="cuda", generator=self.rng)
                mask = torch.rand(ids.shape, device="cuda", generator=self.rng) < 0.88
                units, sources = layout(tables, ids, mask)
                ref = build_duration_token_layout(ids, mask, **vars(tables))
                # Map row-local positions back to indices in the reference's flat token array.
                idx = mask.flatten().long().cumsum(0).view_as(ids) - 1
                local = sources.transpose(1, 2).long()
                flat = idx.gather(1, local.clamp_min(0).flatten(1)).view_as(local)
                self.assertTrue(
                    torch.equal(torch.where(local >= 0, flat, -1)[mask], ref.scope_source)
                )
                start = units // (max(32, 1 << (t - 1).bit_length()) + 1) - 1
                groups = (start == torch.arange(t, device="cuda"))[mask].long().cumsum(0) - 1
                self.assertTrue(torch.equal(torch.where(units[mask] > 0, groups, -1), ref.unit))
                silent = (units != 0) | (sources == -2).any(1)
                self.assertTrue(torch.equal(silent[mask], ref.silent))

    @torch.inference_mode()
    def test_graph_padding_nested_tags_and_empty_rows(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._check_duration(dtype)

    def _check_duration(self, dtype):
        from irodori_tts.conditioning_graphs import DurationPlan

        predictor = (
            DurationPredictor(
                text_dim=512,
                hidden_dim=1024,
                layers=3,
                dropout=0,
                speaker_dim=768,
                caption_dim=512,
                norm_eps=1e-5,
                token_init_frames=5,
                bracket_init_frames=4,
                scope_pairs=[(8, 9), (10, 11)],
                bracket_vocab_size=len(self.codes),
            )
            .cuda()
            .to(dtype)
        ).eval()
        predictor.set_bracket_codes(self.codes)
        for name, param in predictor.named_parameters():
            if "modulation" in name or "out_proj.weight" in name:
                param.normal_(0, 0.01, generator=self.rng)
        plan = DurationPlan(predictor)
        stream = torch.cuda.Stream()
        for b, t in ((1, 30), (1, 13), (2, 25)):

            def rand(*shape):
                return torch.randn(*shape, device="cuda", dtype=dtype, generator=self.rng)

            ids = torch.ones((b, t), device="cuda", dtype=torch.long)
            ids[:, :13] = torch.tensor([8, 1, 8, 2, 9, 1, 9, 3, 1, 4, 5, 10, 2], device="cuda")
            c = SimpleNamespace(
                text=rand(b, t, 512),
                text_mask=ids > 0,
                speaker=rand(b, 5, 768),
                speaker_mask=ids[:, :5] > 0,
                voice=rand(b, 3, 512),
                voice_mask=ids[:, :3] > 0,
                style=rand(b, 2, 512),
                style_mask=ids[:, :2] > 0,
            )
            c.text_mask[1:] = False
            c.speaker_mask[1:] = False
            c.voice_mask[1:] = False
            c.style_mask[:, 1] = False
            self.assertTrue(
                plan.supports(
                    predictor,
                    {
                        "text_ids": ids,
                        "voice_ids": c.voice_mask,
                        "style_ids": c.style_mask,
                        "ref_mask": c.speaker_mask,
                    },
                )
            )
            reference = predictor(
                c.text,
                text_mask=c.text_mask,
                text_ids=ids,
                speaker_state=c.speaker,
                has_speaker=c.speaker_mask.any(1),
                voice_vec=masked_mean(c.voice, c.voice_mask),
                style_vec=masked_mean(c.style, c.style_mask),
            )
            eager = plan(predictor, c, ids)
            graph, captured = capture(plan, (predictor, c, ids), stream)
            graph.replay()
            for result in (eager, captured):
                torch.testing.assert_close(
                    result.float(),
                    reference.float(),
                    rtol=0,
                    atol=0.032 if dtype == torch.bfloat16 else 0.008,
                )
            self.assertTrue(torch.equal(captured, eager))
