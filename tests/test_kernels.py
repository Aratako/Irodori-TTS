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

requires_sm10x_cute = unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 10
    and importlib.util.find_spec("cutlass")
    and importlib.util.find_spec("tvm_ffi"),
    "requires SM10x and CuTe DSL",
)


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


def _separate_decoder(x, signature, options, run):
    # Exercise both accumulation modes even if a profile chooses cuDNN for both.
    if signature[0] == "decoder_residual":
        return run(("conv", ()))
    return run(next(choice for choice in options if choice[0] != "cudnn"))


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
        positions = torch.tensor([0, 11, 79], device="cuda")[:, None] + torch.arange(
            129, device="cuda"
        )
        norm = SimpleNamespace(weight=self.rand(1280), eps=eps)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm, heads=20, head_dim=64)
        combined = self.rand(3, 129, 5120)
        kv = tuple(self.rand(3 * 192, 1, 20, 64) for _ in range(2))
        expected = tuple(v.clone() for v in kv)
        with patch.object(f16, "_cute", return_value=None):
            ref_q, ref_k = f16.qk(combined, attn, positions, expected)
        with patch.object(f16, "dispatch", choose):
            q, k = f16.qk(combined, attn, positions, kv)
        for actual, target in ((q, ref_q), (k, ref_k), (kv[1], expected[1])):
            torch.testing.assert_close(actual, target, atol=0.004, rtol=0.002)

        with patch.object(f16, "dispatch", choose):
            graph, (q, k) = capture(
                lambda x: f16.qk(x, attn, positions, kv), (combined,), torch.cuda.Stream()
            )
        combined.neg_()
        graph.replay()
        torch.testing.assert_close(q, -ref_q, atol=0.004, rtol=0.002)
        torch.testing.assert_close(k[: 3 * 129], -ref_k[: 3 * 129], atol=0.004, rtol=0.002)
        self.assertTrue(torch.equal(k[3 * 129 :], expected[0][3 * 129 :]))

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
        from irodori_tts.kernels.triton.shared.guidance import guided_step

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
        from irodori_tts.kernels.triton.shared.norm import pack_kv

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
        from irodori_tts.kernels.triton.shared.norm import norm

        x = self.rand(2, 35, 1280)
        residual = self.rand(*x.shape)
        m = self.rand(3, 1280)
        expected = torch.addcmul(residual.float(), x.float(), m[2].float()).to(self.dtype)
        y = norm(x, m, 1e-5, mod=True, residual=residual, gate=m[2])
        torch.testing.assert_close(residual, expected)
        target = F.rms_norm(expected.float(), (1280,), eps=1e-5) * m[1] + m[0]
        torch.testing.assert_close(y, target.to(self.dtype), atol=0.002, rtol=0.002)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
        "requires Hopper",
    )
    def test_modulated_rms_trials_apply_only_one_live_update(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        x = self.rand(1, 129, 1280)
        shift, scale, gate = self.rand(3, 1280)
        update = self.rand(*x.shape)
        expected = x + gate * update

        def select(tensor, signature, options, run, *, trial):
            for option in options:
                trial(option)
                trial(option)
            return run(options[-1])

        with patch.object(f16, "dispatch", select):
            y = f16.modulated_rms(x, shift, scale, 1e-6, update, gate)
        torch.testing.assert_close(x, expected, rtol=0, atol=0)
        norm = F.rms_norm(expected.float(), (1280,), eps=1e-6)
        ref = (norm * (1 + scale) + shift).to(self.dtype)
        torch.testing.assert_close(y, ref, atol=0.002, rtol=0.002)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and importlib.util.find_spec("cutlass")
        and importlib.util.find_spec("tvm_ffi"),
        "requires Hopper and CuTe DSL",
    )
    def test_hopper_norm_input_contracts(self):
        from irodori_tts.kernels.cutedsl.sm90 import norm
        from irodori_tts.kernels.cutedsl.sm90_plus.norm import modulated_rms

        q = self.rand(2, 1280)
        weight = self.rand(20, 64)
        for warps in (1, 3, 6):
            with self.assertRaisesRegex(ValueError, "num_warps"):
                modulated_rms(q, None, weight, 1e-6, num_warps=warps)

        layer = SimpleNamespace(weight=weight, eps=1e-6)
        attn = SimpleNamespace(q_norm=layer, k_norm=layer)
        angle = self.rand(2, 32).float()
        k = self.rand(2, 1296)[:, :1280]
        v = self.rand(2, 1312)[:, :1280]
        keys, values = self.rand(2, 3, 20, 64)
        args = {
            "q": q,
            "k": k,
            "v": v,
            "attention": attn,
            "cos": angle.cos(),
            "sin": angle.sin(),
            "keys": keys,
            "values": values,
        }
        for name, bad in (
            ("q", q[:1].expand_as(q)),
            ("k", self.rand(2, 1281)[:, :1280]),
            ("v", self.rand(1280, 2).t()),
            ("k", k[:1]),
            ("v", self.rand(2561)[1:].view_as(v)),
            ("keys", keys[:1]),
            ("values", self.rand(2561)[1:]),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                norm.norm_rope(**(args | {name: bad}))

        tail = values[-1].clone()
        norm.norm_rope(**args)
        self.assertTrue(torch.equal(values[:2].view_as(v), v))
        self.assertTrue(torch.equal(values[-1], tail))

    @requires_sm10x_cute
    @torch.inference_mode()
    def test_sm10x_rms_commits_one_update_and_replays_exactly(self):
        from irodori_tts.kernels.f16_dispatcher import modulated_rms

        initial = self.rand(1, 129, 1280)
        shift, scale, gate = self.rand(3, 1280)
        x = initial.clone()
        update = self.rand(*x.shape)
        args = (x, shift, scale, 1e-6, update, gate)
        graph, y = capture(modulated_rms, args, torch.cuda.Stream())
        x.copy_(initial)
        graph.replay()
        expected = initial + gate * update
        self.assertTrue(torch.equal(x, expected))
        ref = F.rms_norm(expected.float(), (1280,), eps=1e-6) * (1 + scale) + shift
        torch.testing.assert_close(y, ref.to(self.dtype), atol=0.002, rtol=0.002)
        first = y.clone()
        x.copy_(initial)
        graph.replay()
        self.assertTrue(torch.equal(y, first))

    @requires_sm10x_cute
    @torch.inference_mode()
    def test_sm10x_final_norm_rounds_before_cancellation(self):
        from irodori_tts.kernels.f16_dispatcher import final_norm
        from irodori_tts.layers import RMSNorm

        residual, update = self.rand(2, 1, 129, 1280)
        gate = self.rand(1280)
        layer = RMSNorm(1280).to(residual)
        layer.weight.copy_(self.rand(1280))
        args = (layer, residual, update, gate)
        graph, y = capture(final_norm, args, torch.cuda.Stream())
        # A contracted multiply-add would leave a nonzero residual here.
        gate.neg_()
        residual[:, :1].copy_(-gate * update[:, :1])
        graph.replay()
        torch.testing.assert_close(y, layer(residual + gate * update))
        self.assertEqual(y[:, :1].count_nonzero().item(), 0)
        first = y.clone()
        graph.replay()
        self.assertTrue(torch.equal(first, y))

    @requires_sm10x_cute
    @torch.inference_mode()
    def test_sm10x_gated_attention_replays_across_key_tiles(self):
        self._check_paged_replay((128, 95), 129, ((128, 129), (257, 95), (129, 224)))

    @requires_sm10x_cute
    @torch.inference_mode()
    def test_sm10x_empty_keys_and_large_equal_scores(self):
        from irodori_tts.kernels.cutedsl.sm10x.attention import paged

        # Exercise the warp kernel and both one- and two-group TMEM kernels.
        magnitude = 7100 if self.dtype == torch.float16 else 50000
        for width in (128, 384, 1280):
            q = torch.full((2 * width + 1, 20, 64), magnitude, dtype=self.dtype, device="cuda")
            k = q[:width].clone()
            q[:, 1::2].neg_()
            gate = torch.zeros_like(q)
            pages = torch.arange(width, device="cuda", dtype=torch.int32).repeat(1, 3, 1)
            pages[0, 0].fill_(-1)
            layout = SimpleNamespace(
                keys=k,
                values=torch.full_like(k, 2),
                pages=pages,
                counts=torch.tensor([0, width, 1], device="cuda", dtype=torch.int32),
                cu_q=torch.tensor(
                    [0, width, 2 * width, 2 * width + 1], device="cuda", dtype=torch.int32
                ),
                max_q=width,
            )
            graph, out = capture(paged, (q, layout, 0, gate), torch.cuda.Stream())
            graph.replay()
            self.assertEqual(out[:width].count_nonzero().item(), 0)
            # Equal scores of either sign give mean(V) * sigmoid(0), even
            # for a one-key padding sequence sharing page zero.
            torch.testing.assert_close(out[width:], torch.ones_like(out[width:]))
            layout.counts[1] = 0
            graph.replay()
            self.assertEqual(out[: 2 * width].count_nonzero().item(), 0)
            torch.testing.assert_close(out[-1], torch.ones_like(out[-1]))

    @requires_sm10x_cute
    @torch.inference_mode()
    def test_sm10x_projected_attention_replay(self):
        from irodori_tts.kernels.f16_dispatcher import projected_attention
        from irodori_tts.kernels.triton.shared.norm import norm_rope
        from irodori_tts.velocity_graphs import _PackedFrames

        weight = self.rand(5120, 1280) * 0.02
        attn = SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-6),
            k_norm=SimpleNamespace(weight=self.rand(20, 64)),
        )
        pos = torch.arange(128, device="cuda")
        stream = torch.cuda.Stream()
        # Cover split and colocated projection panels, both with and without
        # remote K/V exchange between adjacent 128-query tiles.
        for width, batch in ((128, 1), (128, 2), (128, 7), (256, 1), (256, 3)):
            tokens = width * batch
            x = self.rand(1, tokens, 1280)
            angle = self.rand(1, tokens, 32).float()
            cos, sin = angle.cos(), angle.sin()
            frames = torch.arange(width, device="cuda")
            mask = torch.ones(batch, width, device="cuda", dtype=torch.bool)
            layout = _PackedFrames(
                mask, F.pad(mask, (0, 128), value=True), tokens, 1, paged_layers=2
            )
            layout.prepare_pages(*self.rand(2, 1, 128, 2, 20, 64))
            # The joint kernel must never read or materialize frame K/V in the cache.
            for buf in (layout.keys, layout.values):
                buf[:tokens].fill_(float("nan"))
            rk, rv = layout.keys.clone(), layout.values.clone()
            args = (x, weight, attn, cos, sin, layout, 1)
            graph, out = capture(projected_attention, args, stream)
            for lengths, context in (
                ((width,) * 7, (128, 0, 1, 55, 3, 127, 0)),
                ((width - 3, 31, 1, 56, 127, 7, 2), (4, 97, 0, 77, 1, 6, 128)),
                ((7, 0, width - 7, 9, 2, 128, 0), (0, 0, 128, 50, 2, 128, 0)),
            ):
                # Change offsets, rotate which condition pages are live, and
                # cross the 128-key boundary without recapturing the graph.
                mask = frames < torch.tensor(lengths[:batch], device="cuda")[:, None]
                selected = (pos * 37 % 128) < torch.tensor(context[:batch], device="cuda")[:, None]
                fresh = _PackedFrames(
                    mask, torch.cat((mask, selected), 1), tokens, 1, paged_layers=2
                )
                layout.cu_q.copy_(fresh.cu_q)
                layout.pages.copy_(fresh.pages)
                layout.counts.copy_(fresh.counts)
                x.neg_()
                sin.neg_()
                graph.replay()
                first = out.clone()
                graph.replay()
                self.assertTrue(torch.equal(first, out))
                q, k, v, gate = F.linear(x.float(), weight.float()).to(self.dtype).chunk(4, -1)
                norm_rope(q, k, attn, cos, sin, v, rk, rv)
                start = 0
                for i, length in enumerate(lengths[:batch]):
                    if not length:
                        continue
                    stop = start + length
                    pages = fresh.pages[1, i, : length + context[i]]
                    query = q[0, start:stop].view(-1, 20, 64).transpose(0, 1).float()
                    key = rk[pages, 0].transpose(0, 1).float()
                    value = rv[pages, 0].transpose(0, 1).float()
                    prob = ((query @ key.transpose(1, 2)) / 8).softmax(-1)
                    ref = (prob @ value).transpose(0, 1).reshape(length, 1280)
                    ref *= gate[0, start:stop].float().sigmoid()
                    err = (out[0, start:stop].float() - ref).norm() / ref.norm()
                    self.assertLess(err, 0.002 if self.dtype == torch.float16 else 0.015)
                    start = stop
                self.assertEqual(out[0, start:].count_nonzero().item(), 0)
                for buf, ref in ((layout.keys, rk), (layout.values, rv)):
                    self.assertTrue(buf[:tokens].isnan().all())
                    self.assertTrue(torch.equal(buf[tokens:], ref[tokens:]))
            layout.counts[0] = 0
            graph.replay()
            self.assertEqual(out[0, :7].count_nonzero().item(), 0)
            self.assertEqual(out[0, start:].count_nonzero().item(), 0)

    @requires_sm10x_cute
    @torch.inference_mode()
    def test_sm10x_paged_attention_wraps_kv_ring(self):
        # Cross both 2- and 4-stage rings with gathered context pages before
        # switching to mixed and then contiguous frame tiles. Include MX's
        # ungated output and a partial last query group.
        for length in (641, 1281):
            self._check_paged_replay(
                (length, 127),
                777,
                ((length + 777, 128), (length, 127), (length + 127, 513)),
                ungated=True,
            )

    def _check_paged_replay(self, lengths, context, cases, *, ungated=False):
        from irodori_tts.kernels import fa4
        from irodori_tts.kernels.f16_dispatcher import paged_attention
        from irodori_tts.velocity_graphs import _PackedFrames

        # Two unequal rows share context pages, but not their masks. The padded
        # suffix belongs to a third sequence and must not contribute to either.
        width = (max(lengths) + 31) // 32 * 32
        tokens = (sum(lengths) + 63) // 64 * 64
        mask = torch.arange(width, device="cuda") < torch.tensor(lengths, device="cuda")[:, None]
        layout = _PackedFrames(
            mask, F.pad(mask, (0, context), value=True), tokens, 1, paged_layers=2
        )
        layout.prepare_pages(*self.rand(2, 1, context, 2, 20, 64))
        for buf in (layout.keys, layout.values):
            buf[:tokens, 0].copy_(self.rand(tokens, 20, 64))
        combined = self.rand(tokens, 5120)
        # Force a large upwards jump in the running maximum on the final tile.
        combined[:, :64].fill_(1)
        layout.keys[:tokens, 0, 0].fill_(2)
        layout.keys[tokens:, 0, 0].fill_(-2)
        for joined, gated in ((True, True), (False, True), (False, False)):
            if not gated and not ungated:
                continue
            q, _, _, gate = combined.chunk(4, dim=-1)
            if not joined:
                q, gate = q.contiguous(), gate.contiguous()
            q = q.view(-1, 20, 64)
            if not gated:
                gate = None
            with patch.object(fa4, "load", side_effect=AssertionError("unexpected FA4 probe")):
                graph, out = capture(paged_attention, (q, layout, 1, gate), torch.cuda.Stream())
            for counts in cases:
                layout.counts[:2].copy_(torch.tensor(counts, device="cuda", dtype=torch.int32))
                if gated:
                    gate.neg_()
                graph.replay()
                first = out.clone()
                graph.replay()
                self.assertTrue(torch.equal(first, out))
                start = 0
                for i, (length, count) in enumerate(zip(lengths, counts, strict=True)):
                    rows = slice(start, start + length)
                    idx = layout.pages[1, i, :count]
                    ref = F.scaled_dot_product_attention(
                        q[rows].transpose(0, 1).float(),
                        layout.keys[idx, 0].transpose(0, 1).float(),
                        layout.values[idx, 0].transpose(0, 1).float(),
                    ).transpose(0, 1)
                    if gated:
                        ref *= gate[rows].view_as(ref).float().sigmoid()
                    tol = 0.01 if self.dtype == torch.bfloat16 else 0.002
                    torch.testing.assert_close(out[rows].float(), ref, atol=tol, rtol=tol)
                    start += length

    def test_gates_and_projection(self):
        from irodori_tts.kernels.f16_dispatcher import half_linear
        from irodori_tts.kernels.triton.shared.norm import gated_product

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
        from irodori_tts.kernels.triton.shared.gemm import linear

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
        from irodori_tts.kernels.triton.shared.gemm import linear
        from irodori_tts.kernels.triton.shared.norm import gated_product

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

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and importlib.util.find_spec("cutlass")
        and importlib.util.find_spec("tvm_ffi"),
        "requires Hopper and CuTe DSL",
    )
    @torch.inference_mode()
    def test_hopper_swiglu_tails_and_adapter_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.kernels.cutedsl.sm90.projection import project

        stream = torch.cuda.Stream()
        weight = self.rand(7360, 1280) * 0.02
        for rows in (125, 191, 251, 375, 511, 639, 767, 1151):
            x = self.rand(1, rows, 1280)
            pair = F.linear(x.float(), weight.float()).to(self.dtype)
            for tile in f16._hopper_glu_tiles(x.device, rows, fused=False):
                raw = project(x, weight, tile, fused=False)
                error = (raw.float() - pair.float()).norm() / pair.float().norm()
                self.assertLess(error, 0.001)
            for tile in f16._hopper_glu_tiles(x.device, rows):
                with self.subTest(rows=rows, tile=tile):
                    graph, y = capture(project, (x, weight, tile), stream)
                    # The final partial tile straddles the end of each weight half.
                    weight[3680:].neg_()
                    x.neg_()
                    graph.replay()
                    pair = F.linear(x.float(), weight.float()).to(self.dtype)
                    left, right = pair.chunk(2, -1)
                    ref = F.silu(left) * right
                    error = (y.float() - ref.float()).norm() / ref.float().norm()
                    self.assertLess(error, 0.001)
                    del graph, y
        # A contiguous view with an unaligned base cannot be a TMA operand.
        unaligned = self.rand(1281)[1:].view(1, 1, 1280)
        pair = F.linear(unaligned, weight)
        expected = f16.gated_product(*pair.chunk(2, -1), silu=True)
        torch.testing.assert_close(f16.packed_swiglu(unaligned, weight), expected)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and importlib.util.find_spec("cutlass")
        and importlib.util.find_spec("tvm_ffi"),
        "requires Hopper and CuTe DSL",
    )
    @torch.inference_mode()
    def test_hopper_multicast_projection_tails(self):
        from irodori_tts.kernels.cutedsl.sm90.projection import project, qkvg

        # Compare the last cluster, including a partial second CTA, with
        # standalone CTAs after modifying both the input and the up weights.
        rows, tail = 8191, 255
        x = self.rand(rows, 1280)
        weight = self.rand(7360, 1280) * 0.02
        attn = SimpleNamespace(
            q_norm=SimpleNamespace(weight=self.rand(1280), eps=1e-6),
            k_norm=SimpleNamespace(weight=self.rand(1280), eps=1e-6),
        )
        angle = self.rand(rows, 32).float()
        cos, sin = angle.cos(), angle.sin()
        kv = tuple(self.rand(rows + 7, 1280) for _ in range(2))
        context = [v[rows:].clone() for v in kv]

        def apply(x, cos, sin, k, v):
            tile = (128, 128, 3, 1)
            q, gate = qkvg(x, weight[:5120], tile, attn, cos, sin, k, v)
            return q, gate, project(x, weight, tile)

        graph, outputs = capture(apply, (x, cos, sin, *kv), torch.cuda.Stream())
        x.neg_()
        weight[3680:].neg_()
        graph.replay()
        expected_kv = tuple(torch.empty_like(v[:tail]) for v in kv)
        expected = apply(x[-tail:], cos[-tail:], sin[-tail:], *expected_kv)
        for actual, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual[-tail:], ref, rtol=0, atol=0)
        for actual, ref, prior in zip(kv, expected_kv, context, strict=True):
            torch.testing.assert_close(actual[rows - tail : rows], ref, rtol=0, atol=0)
            self.assertTrue(torch.equal(actual[rows:], prior))

    @requires_sm10x_cute
    @torch.inference_mode()
    def test_sm10x_packed_projection_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.kernels.cutedsl.sm10x import projection
        from irodori_tts.kernels.triton.shared.norm import norm_rope

        stream = torch.cuda.Stream()
        up = self.rand(7360, 1280) * 0.02
        weight = self.rand(5120, 1280) * 0.02
        attn = SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-6),
            k_norm=SimpleNamespace(weight=self.rand(20, 64)),
        )
        # Include partial heads in 192-column Q/K panels, the unaligned
        # gate/up boundary and persistent clusters with repeated TMEM reuse.
        for rows in (97, 128, 193, 257, 385, 513, 769, 2305):
            x = self.rand(1, rows, 1280)
            angle = self.rand(1, rows, 32).float()
            keys, values = self.rand(2, rows + 19, 1, 20, 64)
            rk, rv = keys.clone(), values.clone()
            glu = f16._sm10x_options(rows, True)
            qkv = f16._sm10x_options(rows, False)
            glu_tiles = [tile for backend, tile in glu if backend != "gemm"]
            qkv_tiles = [tile for backend, tile in qkv if backend != "gemm"]
            for index in range(max(len(glu_tiles), len(qkv_tiles))):
                up_tile = glu_tiles[index % len(glu_tiles)]
                qkv_tile = qkv_tiles[index % len(qkv_tiles)]

                def apply(x, up, weight, up_tile, qkv_tile, angle, attn, keys, values):
                    y = projection.project(x, up, up_tile)
                    q, gate = projection.qkvg(
                        x, weight, qkv_tile, attn, angle.cos(), angle.sin(), keys, values
                    )
                    return y, q, gate

                args = (x, up, weight, up_tile, qkv_tile, angle, attn, keys, values)
                graph, (y, q, gate) = capture(apply, args, stream)
                x.neg_()
                up[3680:].neg_()
                weight[1280:2560].neg_()
                angle.mul_(2)
                graph.replay()
                left, right = F.linear(x.float(), up.float()).to(self.dtype).chunk(2, -1)
                ref = f16.gated_product(left, right, silu=True)
                rq, k, v, rg = F.linear(x.float(), weight.float()).to(self.dtype).chunk(4, -1)
                norm_rope(rq, k, attn, angle.cos(), angle.sin(), v, rk, rv)
                for got, expected in ((y, ref), (q, rq), (gate, rg), (keys, rk), (values, rv)):
                    error = (got.float() - expected.float()).norm() / expected.float().norm()
                    self.assertLess(error, 0.001 if self.dtype == torch.float16 else 0.01)
                self.assertTrue(torch.equal(keys[rows:], rk[rows:]))
                self.assertTrue(torch.equal(values[rows:], rv[rows:]))
                results = (y, q, gate, keys, values)
                first = [t.clone() for t in results]
                graph.replay()
                for actual, previous in zip(results, first, strict=True):
                    self.assertTrue(torch.equal(actual, previous))
                del graph, y, q, gate, results, first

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
            patch.object(f16, "sm10x_cute", return_value=False),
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
        from irodori_tts.kernels.triton.shared.attention import pack_key_mask

        mask = torch.ones(4, 67 * 32, dtype=torch.bool, device="cuda")
        mask[1, 31] = False
        mask[2, 64 * 32 + 1] = False
        mask[3] = False
        packed = pack_key_mask(mask)
        self.assertEqual(packed.shape, (4, 67))
        shifts = torch.arange(32, device=mask.device)
        actual = (packed[:, :, None] >> shifts) & 1
        self.assertTrue(torch.equal(actual.bool().flatten(1), mask))

    def test_chunked_projection_promotes_partial_sums_and_replays(self):
        from irodori_tts.kernels.triton.shared.gemm import linear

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
        from irodori_tts.velocity_graphs import _PackedFrames

        # The first half of the dot product exceeds FP16 range before cancellation.
        x = torch.full((32, 64), 64, device="cuda", dtype=self.dtype)
        w = x.clone()
        w[:, 32:] = -64
        q = x.view(1, 32, 1, 64).expand(-1, -1, 20, -1).contiguous()
        k = w.view(1, 32, 1, 64).expand(-1, -1, 20, -1).contiguous()
        k = k.repeat(1, 2, 1, 1)
        v = torch.ones_like(k)
        mask = torch.ones(1, 64, device="cuda", dtype=torch.bool)
        layout = _PackedFrames(mask[:, :32], mask, 32, 1, paged_layers=1)
        layout.prepare_pages(k[:, 32:, None], v[:, 32:, None], fused=True)
        layout.keys[:32].copy_(k[0, :32, None])
        layout.values[:32].copy_(v[0, :32, None])
        combined = x.new_zeros(1, 32, 5120)

        def check_options(x, signature, options, run, **kwargs):
            self.assertFalse(signature[-1])
            self.assertNotIn(("cublas", ()), options)
            for choice in options:
                with self.subTest(op=signature[0], choice=choice):
                    actual = run(choice)
                    expected = 0.5 if signature[0] == "paged_attention" else 0.0
                    self.assertTrue((actual == expected).all())

        with patch.object(f16, "dispatch", check_options):
            f16.half_linear(x, w, fp16_accum=False)
            f16.warp_paged_attention(q[0], layout, 0, combined, fp16_accum=False)

    @torch.inference_mode()
    def test_paged_attention_tail_isolates_nonfinite_values_between_requests(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.velocity_graphs import _PackedFrames

        # One context key leaves a partial tile. Even a zero weight times infinity is NaN.
        valid = torch.ones(2, 33, device="cuda", dtype=torch.bool)
        layout = _PackedFrames(valid[:, :32], valid, 64, 2, paged_layers=1)
        context = torch.ones(2, 1, 1, 20, 64, device="cuda", dtype=self.dtype)
        layout.prepare_pages(context, context, fused=True)
        layout.keys.zero_()
        layout.values.fill_(1)
        layout.values[0, 0, 0, 0] = float("inf")
        q = context.new_zeros(64, 20, 64)

        def check_all(x, signature, options, run):
            for choice in options:
                with self.subTest(choice=choice):
                    y = run(choice)
                    self.assertTrue((y[0, 32:] == 0.5).all().item())

        with patch.object(f16, "dispatch", check_all):
            f16.warp_paged_attention(q, layout, 0, q.view(1, 64, 1280), fp16_accum=True)

    @torch.inference_mode()
    def test_shared_context_matches_expanded_cfg_rows(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.velocity_graphs import _PackedFrames

        # Two candidates, two mask-only copies, and a distinct tag-drop row.
        # The live frame lengths straddle both 32- and 64-key tiles.
        b, t, width = 5, 96, 75
        q, k, v = self.rand(3, b, t, 20, 64)
        gate = self.rand(b, t, 1280)
        sources = self.rand(2, 3, width, 2, 20, 64)
        index = torch.tensor([0, 1, 0, 1, 2], device="cuda")
        lengths = torch.tensor([96, 63, 96, 63, 33], device="cuda")
        mask = torch.arange(t, device="cuda")[None] < lengths[:, None]
        valid = torch.cat((mask, self.rand(b, width) > -1), 1)
        valid[2, t:] = False
        tokens = 384
        layout = _PackedFrames(mask, valid, tokens, 2, paged_layers=2, tag_rows=1)
        layout.prepare_pages(*sources, fused=True)
        self.assertEqual(len(layout.keys), tokens + 2 * 3 * width)
        for dst, src in ((layout.keys, k), (layout.values, v)):
            dst[:tokens, 0].copy_(src.flatten(0, 1)[layout.take])
        packed_q = q.flatten(0, 1)[layout.take]
        packed_gate = gate.flatten(0, 1)[layout.take][None]

        def run_all(x, signature, options, run):
            return {choice: run(choice).clone() for choice in options}

        for layer in range(2):
            expanded = [
                torch.cat((dst, src[index, :, layer]), 1).transpose(1, 2)
                for dst, src in zip((k, v), sources, strict=True)
            ]
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(),
                *[x.float() for x in expanded],
                attn_mask=valid[:, None, None, :],
            )
            ref = ref.transpose(1, 2).reshape_as(gate) * gate.float().sigmoid()
            tol = 0.016 if self.dtype == torch.bfloat16 else 0.003
            with patch.object(f16, "dispatch", run_all):
                outputs = f16.warp_paged_attention(packed_q, layout, layer, packed_gate, True)
            for choice, out in outputs.items():
                with self.subTest(choice=choice, layer=layer):
                    actual = out[0][layout.restore]
                    torch.testing.assert_close(actual[mask].float(), ref[mask], rtol=tol, atol=tol)

    @torch.inference_mode()
    def test_shared_context_past_int32_element_offset(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.velocity_graphs import _PackedFrames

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
        q = kv.new_zeros(64, 20, 64)
        mask = torch.ones(2, 64, device="cuda", dtype=torch.bool)
        layout = _PackedFrames(mask[:, :32], mask, 64, 1, paged_layers=1, tag_rows=1)
        layout.keys = layout.values = kv[:, None]
        layout.pages[:, :2, 32:] += base - 64

        def check_all(x, signature, options, run):
            for choice in options:
                with self.subTest(choice=choice):
                    y = run(choice)
                    self.assertTrue((y == 0.25).all().item())

        with patch.object(f16, "dispatch", check_all):
            f16.warp_paged_attention(q, layout, 0, q.view(1, 64, 1280), True)

    def test_encoder_attention_partial_tiles_and_empty_mask(self):
        from irodori_tts.kernels.f16_dispatcher import encoder_attention
        from irodori_tts.kernels.triton.shared.attention import pack_key_mask

        for width in (64, 192, 193, 224):
            q, k = self.rand(2, 3, width, 12, 64)
            combined = self.rand(3, width, 4 * 768)
            v = combined[..., 1536:2304].view_as(q)
            mask = self.rand(3, width) > 0
            mask[0] = False
            mask[1, :128] = False
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=mask[:, None, None, :],
            )
            ref = ref.transpose(1, 2).flatten(2) * combined[..., -768:].sigmoid()
            tol = 0.012 if self.dtype == torch.bfloat16 else 0.002
            for keys in (mask, pack_key_mask(mask)):
                with self.subTest(width=width, dtype=keys.dtype):
                    y = encoder_attention(q, k, v, keys, combined)
                    torch.testing.assert_close(y, ref, atol=tol, rtol=tol)
                    self.assertEqual(y[0].count_nonzero(), 0)

    @torch.inference_mode()
    def test_qkvg_projection_replay(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        x = self.rand(3, 43, 1280)
        weight = self.rand(5120, 1280) * 0.02
        positions = torch.tensor([0, 113, 402], device="cuda")[:, None] + torch.arange(
            43, device="cuda"
        )
        attn = SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-6),
            k_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-6),
        )
        kv = tuple(self.rand(3 * 96, 1, 20, 64) for _ in range(2))
        context = [v[3 * 43 :].clone() for v in kv]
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

            def apply(x, positions):
                return f16.qkvg(x, weight, attn, positions, kv, fp16_accum=True)

            with self.subTest(choice=choice), patch.object(f16, "dispatch", select):
                graph, (q, k, gate) = capture(apply, (x, positions), stream)
            x.neg_()
            positions.add_(91)
            graph.replay()
            combined = f16.half_linear(x, weight, deterministic=True)
            expected = tuple(torch.empty_like(v) for v in kv)
            q0, k0 = f16.qk(combined, attn, positions, expected)
            self.assertEqual(gate.shape, x.shape)
            for actual, ref in (
                (q, q0),
                (k[: 3 * 43], k0[: 3 * 43]),
                (kv[1][: 3 * 43], expected[1][: 3 * 43]),
                (gate, combined[..., 3840:]),
            ):
                self.assertLess((actual.float() - ref.float()).norm() / ref.float().norm(), 0.006)
            for dst, prior in zip(kv, context, strict=True):
                self.assertTrue(torch.equal(dst[3 * 43 :], prior))

    def test_qk_rotates_only_the_first_ten_heads(self):
        from irodori_tts.kernels.triton.shared.norm import qk

        x = self.rand(2, 37, 5120)
        starts = torch.tensor([0, 533], device="cuda")
        attn = SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-5),
            k_norm=SimpleNamespace(weight=self.rand(20, 64), eps=1e-5),
        )
        positions = starts[:, None] + torch.arange(37, device="cuda")
        plain = qk(x, attn, positions)
        kv = tuple(self.rand(2 * 55, 1, 20, 64) for _ in range(2))
        context = [t[2 * 37 :].clone() for t in kv]
        q, k = qk(x, attn, positions, kv)
        self.assertTrue(torch.equal(plain[0], q))
        self.assertTrue(torch.equal(plain[1], k[:74].view_as(q)))
        self.assertTrue(torch.equal(kv[1][:74].view_as(q), x[..., 2560:3840].view_as(q)))
        for t, preserved in zip(kv, context, strict=True):
            self.assertTrue(torch.equal(t[2 * 37 :], preserved))
        for i, y in enumerate(plain):
            w = (attn.q_norm, attn.k_norm)[i].weight
            ref = F.rms_norm(x.chunk(4, -1)[i].reshape_as(y).float(), (64,), eps=1e-5) * w
            target = half_rotary(ref, positions)
            tol = max(0.002, torch.finfo(self.dtype).eps)
            torch.testing.assert_close(y, target.to(self.dtype), atol=0.002, rtol=tol)

    def test_decoder_storage_buckets_preserve_exact_lengths(self):
        from irodori_tts.kernels.workspace import empty_activation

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
        from irodori_tts.kernels.triton.shared.codec import snake

        x = self.rand(2, 96, 351)
        a = self.rand(1, 96, 1)
        expected = x.float() + (a.float() * x.float()).sin().square() / (a.float() + 1e-9)
        torch.testing.assert_close(snake(x, a), expected.to(self.dtype), atol=0.001, rtol=0.001)
        bias, skip = self.rand(96), self.rand(*x.shape)
        shifted = x + bias[None, :, None]
        self.assertTrue(torch.equal(snake(x, a, bias), snake(shifted, a)))
        self.assertTrue(torch.equal(snake(x, None, bias, skip), shifted + skip))

    def test_snake_small_alpha_and_large_phase(self):
        from irodori_tts.kernels.triton.shared.codec import snake

        alpha = torch.tensor(
            [0, 1e-6, -1e-4, 0.125, -0.5, 1, 16, 1024], device="cuda", dtype=self.dtype
        )[None, :, None]
        x = torch.linspace(-32, 32, 4097, device="cuda").to(self.dtype)
        x = x.expand(1, alpha.numel(), -1)
        a = alpha.float()
        ref = x.float() + torch.sin(a * x.float()).square() / (a + 1e-9)
        actual = snake(x, alpha)
        rounded = ref.to(self.dtype)
        # The approximation may cross a rounding boundary by one output ULP.
        self.assertTrue((torch.nextafter(rounded, actual) == actual).all())
        if importlib.util.find_spec("cutlass") and importlib.util.find_spec("tvm_ffi"):
            from irodori_tts.kernels.cutedsl.shared.fusions import snake as cute_snake

            h = x.transpose(1, 2).contiguous()
            actual = cute_snake(h, alpha, threads=128).transpose(1, 2)
            self.assertTrue((torch.nextafter(rounded, actual) == actual).all())

    @unittest.skipUnless(torch.backends.cudnn.is_available(), "requires cuDNN")
    @torch.inference_mode()
    def test_cudnn_decoder_replay(self):
        # Hopper excludes the slow 192-channel dilation-9 direct plan.
        for channels, stride, dilation in ((192, 8, 3), (384, 10, 9)):
            with self.subTest(channels=channels, dilation=dilation):
                self._check_cudnn_replay(channels, stride, dilation)

    def _check_cudnn_replay(self, c, stride, dilation):
        from irodori_tts.kernels import f16_dispatcher as f16

        def select(x, signature, options, run):
            if signature[0] == "snake":
                return run(options[0])
            self.assertIn(("cudnn", ()), options)
            return run(("cudnn", ()))

        # Use two clips and a partial time tile. Bias is applied once before
        # Snake, and the pointwise convolution adds a separate residual.
        x = self.rand(2, 37, 2 * c).transpose(1, 2)
        up = self.rand(2 * c, 1, 2 * stride, c).permute(0, 3, 1, 2) * 0.02
        w = self.rand(c, 1, 7, c).permute(0, 3, 1, 2) * 0.02
        proj = self.rand(c, c, 1, 1) * 0.03
        b0, b1, b2 = (self.rand(c) * 0.1 for _ in range(3))
        alpha = self.rand(c).abs() + 0.1

        def apply(x):
            y = f16.upsample(x, up, b0, True)
            h = f16.decoder_conv(y, w, b1, alpha=alpha, dilation=dilation)
            return y, h, f16.decoder_conv(h, proj, b2, skip=y)

        # Exercise the fallback even when a native decoder is available.
        with (
            patch.object(f16, "_hopper_codec", return_value=False),
            patch.object(f16, "sm10x_cute", return_value=False),
            patch.object(f16, "dispatch", select),
        ):
            graph, outputs = capture(apply, (x,), torch.cuda.Stream())
        x.neg_()
        x[1].zero_()
        graph.replay()
        y = F.conv_transpose2d(x.unsqueeze(2), up, b0, stride=(1, stride), padding=(0, stride // 2))
        h = F.conv2d(y, w, padding=(0, 3 * dilation), dilation=(1, dilation)).squeeze(2)
        h = f16.snake(h, alpha, bias=b1)
        z = F.conv2d(h.unsqueeze(2), proj).squeeze(2) + b2[:, None] + y.squeeze(2)
        for result, ref in zip(outputs, (y.squeeze(2), h, z), strict=True):
            self.assertTrue(result.transpose(1, 2).is_contiguous())
            torch.testing.assert_close(result, ref)

    @torch.inference_mode()
    def test_mono_output_filter_clip_boundaries(self):
        from irodori_tts.dacvae_f16 import ChannelsLastConv

        layer = torch.nn.Conv1d(96, 1, 7, padding=3, device="cuda", dtype=self.dtype)
        layer.weight.copy_(self.rand(1, 96, 7) * 0.02)
        layer.bias.fill_(0.125)
        conv = ChannelsLastConv(layer, in_decoder=True)
        for length in (1, 65, 257):
            x = self.rand(3, length, 96).transpose(1, 2)
            x[1].zero_()
            ref = F.conv1d(x.float(), layer.weight.float(), padding=3).to(self.dtype)
            actual = conv(x)
            self.assertTrue(torch.equal(actual[1], layer.bias.expand_as(actual[1])))
            torch.testing.assert_close(
                actual, ref + layer.bias, atol=2 * torch.finfo(self.dtype).eps, rtol=0.002
            )
            torch.testing.assert_close(conv(x, bias=False), ref, atol=0.01, rtol=0.002)

    @torch.inference_mode()
    @patch("irodori_tts.kernels.f16_dispatcher.dispatch", new=_separate_decoder)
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

                with (
                    patch.object(f16, "dispatch", select),
                    patch.object(f16, "_hopper_codec", return_value=False),
                ):
                    graph, actual = capture(apply, (x, skip), stream)
                x.neg_()
                skip.neg_()
                graph.replay()
                # Match the fused kernel's accumulation mode for the reference.
                with patch.object(f16, "dispatch", _separate_decoder):
                    h = f16.decoder_conv(x, w, bias, alpha=alpha, dilation=d, wide=wide)
                    expected = f16.decoder_conv(h, proj, proj_bias, skip=skip)
                torch.testing.assert_close(
                    actual, expected, atol=2 * torch.finfo(self.dtype).eps, rtol=0.001
                )
                del graph, actual

    @torch.inference_mode()
    @patch("irodori_tts.kernels.f16_dispatcher.dispatch", new=_separate_decoder)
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

        cases = [(96, 9), (192, 3), (384, 1)]
        if torch.cuda.get_device_capability() == (9, 0):
            cases.append((768, 9))
        for c, dilation in cases:
            with self.subTest(channels=c, dilation=dilation):
                layers = torch.nn.Sequential(
                    activation(c), conv(c, 7, dilation), activation(c), conv(c, 1, 1)
                )
                reference = SnakeResidual(layers)
                fused = SnakeResidual(layers, in_decoder=True, decoder_fp16_accum=True)
                self.assertEqual(fused.wide, c == 768)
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
        from irodori_tts.kernels.triton.shared.duration import sum_duration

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
        from irodori_tts.kernels.triton.shared.duration import layout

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
