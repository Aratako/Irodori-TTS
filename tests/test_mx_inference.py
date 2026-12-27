import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.devices import has_mx_cute, supports_triton_kernels
from irodori_tts.packed_weights import FORMAT, check_header


class PackedSelectionTests(unittest.TestCase):
    def test_mx_storage_is_distinct_from_float16_compute_dtype(self):
        header = {"irodori_format": FORMAT, "component": "model", "precision": "mxfp8"}
        check_header(header, "model", torch.half, mx_precision="mxfp8")
        with self.assertRaisesRegex(ValueError, "--model-precision mxfp8"):
            check_header(header, "model", torch.half)
        with self.assertRaises(ValueError):
            check_header(
                {**header, "precision": "unknown"}, "model", torch.half, mx_precision="unknown"
            )


_SM = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else None


@unittest.skipUnless(
    _SM in (10, 12) and supports_triton_kernels(torch.device("cuda")) and has_mx_cute(),
    "requires SM10x or SM12x, Triton and CuTe DSL",
)
class MXKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_block_scales_and_partial_rows(self):
        from irodori_tts.kernels.mx_dispatcher import project
        from irodori_tts.kernels.triton.blackwell.mxfp8 import pack

        # Distinct powers of two expose incorrect swizzling or ignored E8M0 scales.
        x = torch.ones((109, 128), device="cuda", dtype=torch.half)
        x *= 2.0 ** (torch.arange(len(x), device=x.device)[:, None] // 32)
        x[::2, 32:64] *= 4
        w = torch.ones((128, 128), device=x.device, dtype=x.dtype)
        w[:, 32:64] *= 2
        w[1::2] *= 0.5
        expected = x @ w.T
        packed = pack(w)
        torch.testing.assert_close(project(x, packed), expected, rtol=0, atol=0)
        a, sa = pack(x)
        if _SM == 10:
            from irodori_tts.kernels.cutedsl.sm10x import mx

            y = mx.gemm(a, packed[0], sa, packed[1])
        else:
            from irodori_tts.kernels.cutedsl.sm12x.b12x import candidates
            from irodori_tts.kernels.mx_dispatcher import sm12x_project

            # Four 32-row CTAs share a scale tile. The final CTA is partial.
            tile = next(p for _, p in candidates(len(a), 128, 128) if p[0] == 32)
            y = sm12x_project(a, packed[0], sa, packed[1], tile)
        torch.testing.assert_close(y[: len(x)], expected, rtol=0, atol=0)

    @unittest.skipUnless(_SM == 10, "requires SM10x")
    @torch.inference_mode()
    def test_mx_projection_partial_scale_words_and_cluster_reuse(self):
        from irodori_tts.kernels.cutedsl.sm10x import mx
        from irodori_tts.kernels.triton.blackwell.mxfp8 import pack

        # Distinct input, output and K panels catch axis swaps and stale
        # scale words after persistent CTAs advance to their next tile.
        def matrix(rows, k, period):
            idx = torch.arange(rows, device="cuda")[:, None]
            col = torch.arange(k, device="cuda")[None, :]
            return (2.0 ** ((idx // period + col // 32) % 5 - 4)).half()

        for m, n, k in (
            (144, 96, 3680),
            (112, 1280, 3680),
            (144, 1280, 3680),
            (144, 1280, 1280),
            (2304, 1280, 1280),
        ):
            x, weight = matrix(m, k, 17), matrix(n, k, 23)
            a, sa = pack(x)
            w, sw = pack(weight)
            if k == 3680:
                # The unused fourth scale must not turn zero-filled K into NaN.
                for scale in (sa, sw):
                    scale.view(torch.uint8).view(-1, 29, 128, 4)[:, -1, :, -1] = 255
            expected = x.float().matmul(weight.float().T).half()
            for _, tile in mx.CANDIDATES:
                with self.subTest(m=m, tile=tile):
                    y = mx.gemm(a, w, sa, sw, tile)
                    torch.testing.assert_close(y, expected, rtol=0, atol=0)

    @unittest.skipUnless(_SM == 10, "requires SM10x")
    @torch.inference_mode()
    def test_joint_mx_replay_across_scale_and_context_boundaries(self):
        from irodori_tts.kernels.cutedsl.sm10x import joint, mx_joint
        from irodori_tts.kernels.mx_dispatcher import activation
        from irodori_tts.kernels.triton.blackwell.mxfp8 import pack
        from irodori_tts.velocity_graphs import _PackedFrames
        from tests.test_kernels import capture

        rng = torch.Generator(device="cuda").manual_seed(91)

        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.half, generator=rng)

        def unpack(packed):
            codes, scales = packed[:2]
            sf = scales.view(torch.uint8).view(-1, 10, 32, 4, 4).transpose(1, 3).reshape(-1, 40)
            return (codes.float() * (sf.float() - 127).exp2().repeat_interleave(32, 1)).half()

        norm = SimpleNamespace(weight=rand(20, 64), eps=1e-6)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        weight = pack(rand(5120, 1280) * 0.02)
        dense = unpack(weight)
        out = (*pack(rand(1280, 1280)), rand(1280).abs() + 0.5)
        stream = torch.cuda.Stream()
        for width, batch, ctx in ((128, 1, 64), (128, 2, 128), (128, 4, 64), (256, 1, 64)):
            tokens = width * batch
            pos = torch.arange(width, device="cuda")
            cond = torch.arange(ctx, device="cuda")
            x = activation(rand(1, tokens, 1280), weight)
            dx = unpack(x).view(x[2])
            angles = rand(1, tokens, 32).float()
            cos, sin = angles.cos(), angles.sin()
            layout = _PackedFrames(
                pos.expand(batch, -1) >= 0,
                torch.ones(batch, width + ctx, dtype=torch.bool, device="cuda"),
                tokens,
                1,
                paged_layers=2,
            )
            layout.prepare_pages(*rand(2, 1, ctx, 2, 20, 64), fused=True)
            layout.values[:tokens].fill_(float("nan"))
            args = (x, weight, attn, cos, sin, layout, 1, out)
            graph, result = capture(mx_joint.projected_attention, args, stream)
            # Move the second sequence off a 128-row scale boundary; include
            # masked keys, an empty sequence and a completely masked KV tile.
            for lengths, count in (((width, 111, 0, 5), ctx), ((7, 98, 1, 0), 0)):
                mask = pos < torch.tensor(lengths[:batch], device="cuda")[:, None]
                valid = torch.cat((mask, (cond < count).expand(batch, -1)), 1)
                fresh = _PackedFrames(mask, valid, tokens, 1, paged_layers=2)
                layout.cu_q.copy_(fresh.cu_q)
                layout.pages.copy_(fresh.pages)
                layout.counts.copy_(fresh.counts)
                graph.replay()
                first = unpack(result)
                graph.replay()
                self.assertTrue(torch.equal(first, unpack(result)))
                ref = joint.projected_attention(dx, dense, attn, cos, sin, layout, 1)
                expected = unpack(activation(ref, out))
                diff = (first.float() - expected.float()).norm() / expected.float().norm()
                self.assertLess(diff.item(), 0.012)
                self.assertEqual(first[sum(lengths[:batch]) :].count_nonzero().item(), 0)
            layout.counts[0] = 0
            graph.replay()
            empty = unpack(result)
            self.assertEqual(empty[:7].count_nonzero().item(), 0)
            self.assertEqual(empty[sum(lengths[:batch]) :].count_nonzero().item(), 0)

    @unittest.skipUnless(_SM == 10, "requires SM10x")
    @torch.inference_mode()
    def test_mx_adaln_updates_residual_and_smooths_before_packing(self):
        from irodori_tts.kernels.cutedsl.sm10x.mx_norm import norm
        from irodori_tts.kernels.triton.blackwell import fused

        col = torch.arange(1280, device="cuda")
        row = torch.arange(144, device="cuda")[:, None]
        x = ((row + col) % 17 - 8).half()[None]
        w = torch.stack((col % 3 - 1, col % 5, col % 7 - 3)).half()
        smooth = (2.0 ** (col % 6 - 3)).half()
        for update in (None, x.roll(1, 1)):
            gate = None if update is None else w[2]
            actual, expected = x.clone(), x.clone()
            y, s, _ = norm(actual, w, 1e-6, update, gate, smooth)
            ref, sf, _ = fused.norm(
                expected if update is None else update,
                w,
                1e-6,
                mod=True,
                residual=None if update is None else expected,
                gate=gate,
                mx_weight=(w, None, smooth),
            )
            self.assertTrue(torch.equal(actual, expected))
            torch.testing.assert_close(y.float(), ref.float(), rtol=0, atol=0)
            for buf in (s, sf):
                self.assertEqual(buf.numel(), 2 * 10 * 512)
            active = torch.arange(256, device="cuda").view(2, 4, 32).transpose(1, 2) < 144
            for_scale = active[:, None, :, :, None].expand(-1, 10, -1, -1, 4).flatten()
            self.assertTrue(
                torch.equal(s.view(torch.uint8)[for_scale], sf.view(torch.uint8)[for_scale])
            )

    @torch.inference_mode()
    def test_cfg_context_rows_tag_drop_and_masked_values(self):
        from irodori_tts.kernels.triton.blackwell.mx_attention import attention

        # A single unmasked context value gives a known output after the sigmoid gate.
        x = torch.zeros((5, 17, 5120), device="cuda", dtype=torch.half)
        start = torch.zeros(5, device=x.device, dtype=torch.long)
        mask = torch.zeros((5, 64), device=x.device, dtype=torch.bool)
        mask[:, 18] = True
        norm = SimpleNamespace(weight=x.new_ones((20, 64)), eps=1e-6)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        v = x.new_full((7 + 3 * 47, 20, 64), 8192)
        v[8::47] = x.new_tensor([1, 2, 4])[:, None, None]
        expected = x.new_tensor([0.5, 1, 0.5, 1, 2])[:, None, None].expand(5, 17, 1280)
        for mode in ("int8", "mxfp8"):
            actual = attention(
                x,
                attn,
                start,
                mask,
                (torch.zeros_like(v), v),
                None,
                context=(64, 7, 2, 4),
                qk_precision=mode,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_cached_cfg_masks_and_crossing_tile(self):
        from irodori_tts.kernels.triton.blackwell.mx_attention import attention, prepare_context

        # Two mask-only branches share K but have very different V maxima.
        # The third row has its own tag-drop context. The 64-key attention
        # tile crosses the boundary after the first 32 positions.
        x = torch.zeros((3, 32, 5120), device="cuda", dtype=torch.half)
        mask = x.new_zeros((3, 96), dtype=torch.bool)
        mask[0, 32] = mask[1, 33] = mask[2, 32] = True
        start = x.new_zeros(3, dtype=torch.long)
        layouts = [(96, 96 + i * 128, 1, 2) for i in range(2)]
        # K/V may be views into interleaved storage.
        kv = x.new_zeros((352, 2, 20, 64)).unbind(1)
        v = kv[1]
        v[96] = 8
        v[224] = 2**-7
        v[225] = 8192
        v[288] = 4
        norm = SimpleNamespace(weight=x.new_ones((20, 64)), eps=1e-6)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        for mode in ("int8", "mxfp8"):
            cache = prepare_context(kv, mask, layouts, 32, 2, mode == "int8")
            self.assertIsNotNone(cache)
            for i in (1, 0, 1):
                y = attention(
                    x,
                    attn,
                    start,
                    mask,
                    kv,
                    None,
                    context=layouts[i],
                    qk_precision=mode,
                    cache=cache,
                    layer=i,
                )
                expected = x.new_tensor([2**-8, 4096, 2] if i else [4, 0, 0])
                torch.testing.assert_close(y, expected[:, None, None].expand_as(y), rtol=0, atol=0)

    @torch.inference_mode()
    def test_packed_attention_matches_dense_with_shared_context_and_tag_drop(self):
        from irodori_tts.kernels.triton.blackwell.mx_attention import attention
        from irodori_tts.mx_layers import MXOps
        from irodori_tts.velocity_graphs import _PackedFrames

        # The live rows cross a scale block and share two contexts plus a tag-drop row.
        b, t, width, layers = 5, 64, 37, 4
        x = torch.randn((b, t, 5120), device="cuda", dtype=torch.half)
        col = torch.arange(t, device=x.device)
        frames = col < col.new_tensor([51, 35, 51, 35, 51])[:, None]
        valid = torch.cat((frames, torch.rand(b, width, device=x.device) > 0.4), 1)
        start = col.new_tensor([0, 3, 0, 3, 0])
        norm = SimpleNamespace(weight=x.new_ones((20, 64)), eps=1e-6)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        layout = _PackedFrames(frames, valid, 256, 2, paged_layers=layers, tag_rows=1)
        kv = x.new_empty((2, 3, width, layers, 20, 64)).normal_()
        layout.prepare_pages(*kv.unbind(), fused=True)
        inputs = x.flatten(0, 1)[layout.take][None]
        positions = (start[:, None] + col).flatten()[layout.take][None]
        for mode in ("int8", "mxfp8"):
            ops = MXOps(
                layout,
                positions,
                valid,
                2,
                1,
                precision=mode,
                layers=layers,
                fp16_accum=True,
                deterministic=True,
            )
            self.assertIsNotNone(ops.context_cache)
            dense = attention(
                x,
                attn,
                start,
                valid,
                kv[:, :, :, 1].contiguous().unbind(),
                None,
                context=(t + width, 0, 2, 4),
                qk_precision=mode,
            )
            for cache in (None, ops.context_cache):
                packed = attention(
                    inputs,
                    attn,
                    positions,
                    valid,
                    ops.kv,
                    None,
                    context=ops.context(1),
                    restore=layout.restore,
                    context_stride=layers,
                    qk_precision=mode,
                    layer=1,
                    cache=cache,
                )
                torch.testing.assert_close(packed[0, :223], dense[frames], rtol=0, atol=0)

    @unittest.skipUnless(_SM == 10, "requires SM10x")
    @torch.inference_mode()
    def test_paged_fp16_attention_gates_shared_and_tag_drop_values(self):
        from irodori_tts.kernels import fa4
        from irodori_tts.kernels.triton.blackwell.mxfp8 import pack
        from irodori_tts.mx_layers import MXOps
        from irodori_tts.velocity_graphs import _PackedFrames

        if _SM != 10 and not fa4.usable(torch.device("cuda"), torch.half):
            self.skipTest("requires SM10x or FA4")
        # Two mask-only branches select different values from the shared context.
        # The last row uses the tag-drop context and has only one target frame.
        frames = torch.arange(32, device="cuda") < torch.tensor([2, 2, 1], device="cuda")[:, None]
        context = torch.tensor([[1, 0], [0, 1], [1, 0]], device="cuda", dtype=torch.bool)
        valid = torch.cat((frames, context), 1)
        layout = _PackedFrames(frames, valid, 64, 1, paged_layers=1, tag_rows=1)
        values = torch.tensor([[3, 24], [4, 6]], device="cuda", dtype=torch.half)
        v = values[:, :, None, None, None].expand(2, 2, 1, 20, 64).contiguous()
        layout.prepare_pages(torch.zeros_like(v), v, fused=True)
        ops = MXOps(
            layout,
            layout.take[None] % 32,
            valid,
            1,
            1,
            precision="fp16",
            layers=1,
            use_paged=True,
            fp16_accum=True,
            deterministic=True,
        )
        norm = SimpleNamespace(weight=v.new_ones((20, 64)), eps=1e-6)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm, heads=20, head_dim=64)
        weights = pack(v.new_zeros(5120, 1280)), pack(torch.eye(1280, device="cuda", dtype=v.dtype))
        x = v.new_zeros(1, 64, 1280)
        y = ops.attention(0, attn, x, weights)[0][layout.restore]
        # Zero Q/K averages the active values; sigmoid(0) halves that average.
        expected = v.new_tensor([0.5, 4, 1])[:, None, None].expand_as(y)
        torch.testing.assert_close(y[frames], expected[frames], rtol=0, atol=0)

    @torch.inference_mode()
    def test_interleaved_glu_matches_split_layout(self):
        from irodori_tts.kernels.mx_dispatcher import activation
        from irodori_tts.kernels.triton.blackwell.mxfp8 import pack
        from irodori_tts.mx_weights import _mlp_weights

        # The halves meet in the middle of a 128-row scale tile. Include
        # a final partial M tile and distinct scales on both sides of the split.
        x = torch.zeros((144, 1280), device="cuda", dtype=torch.half)
        x[:, 0] = 1
        x[128:, 0] = -1
        a, sa = pack(x)
        w = x.new_zeros((7360, 1280))
        w[:, 0] = 2.0 ** (torch.arange(7360, device=x.device) % 7 - 3)
        smooth = x.new_ones(3680)
        up = pack(w)
        down = (x.new_empty((1, 3680)), sa, smooth)
        pair, _, down_smooth = _mlp_weights(up, down)
        raw = x[:, 0:1] * w[:, 0]
        expected = activation(raw, down, glu=True)
        if _SM == 10:
            from irodori_tts.kernels.cutedsl.sm10x import mx

            separate = activation(mx.gemm(a, pair[0], sa, pair[1]), down, glu=True, paired=True)
            results = separate, mx.swiglu(a, pair[0], sa, pair[1], down_smooth)
            short, sf = mx.swiglu(a[:112], pair[0], sa[: 29 * 512], pair[1], down_smooth)
            self.assertTrue(
                torch.equal(short.view(torch.uint8), expected[0][:112].view(torch.uint8))
            )
        else:
            from irodori_tts.kernels import tuning
            from irodori_tts.kernels.cutedsl.sm12x import b12x

            separate = activation(
                b12x.gemm(a, pair[0], sa, pair[1], 128), down, glu=True, paired=True
            )
            fused = b12x.swiglu(a, pair[0], sa, pair[1], down_smooth)
            with patch.object(tuning, "projection_orders", return_value=(1,)):
                column_first = b12x.swiglu(a, pair[0], sa, pair[1], down_smooth)
            results = separate, fused, column_first

        def active(scales):
            return (
                scales.view(torch.uint8)
                .view(-1, 29, 32, 4, 4)
                .transpose(1, 3)
                .reshape(-1, 116)[:144]
            )

        if _SM == 10:
            self.assertTrue(torch.equal(active(sf)[:112], active(expected[1])[:112]))
        for actual in results:
            self.assertTrue(torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8)))
            self.assertTrue(torch.equal(active(expected[1]), active(actual[1])))

    @unittest.skipUnless(_SM == 10, "requires SM10x")
    @torch.inference_mode()
    def test_persistent_swiglu_reuses_both_accumulators(self):
        from irodori_tts.kernels.cutedsl.sm10x import mx
        from irodori_tts.kernels.triton.blackwell.mxfp8 import pack

        # More than four waves, including a short final tile. Vary both
        # the activation and smoothing so stale rows or column pairs show up.
        x = torch.zeros((1424, 1280), device="cuda", dtype=torch.half)
        x[:, 0] = (torch.arange(len(x), device=x.device) % 19 - 9) / 4
        w = x.new_zeros((7360, 1280))
        w[:, 0] = 2.0 ** (torch.arange(7360, device=x.device) % 7 - 3)
        smooth = (2.0 ** (torch.arange(3680, device=x.device) % 5 - 2)).half()
        a, sa = pack(x)
        b, sb = pack(w)
        expected, scales = pack(x[:, :1] * w[:, 0], glu=True, smooth=smooth, paired=True)
        actual, sf = mx.swiglu(a, b, sa, sb, smooth)
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))

        def rows(s):
            return s.view(torch.uint8).view(-1, 29, 32, 4, 4).transpose(1, 3).reshape(-1, 116)

        self.assertTrue(torch.equal(rows(sf)[: len(x)], rows(scales)[: len(x)]))
        again = mx.swiglu(a, b, sa, sb, smooth)
        for before, after in zip((actual, sf), again, strict=True):
            self.assertTrue(torch.equal(before.view(torch.uint8), after.view(torch.uint8)))

    @unittest.skipUnless(_SM == 12, "requires SM12x split-K")
    @torch.inference_mode()
    def test_split_k_covers_partial_last_block(self):
        from irodori_tts.kernels.cutedsl.sm12x.b12x import candidates
        from irodori_tts.kernels.mx_dispatcher import sm12x_project
        from irodori_tts.kernels.triton.blackwell.mxfp8 import pack

        # 3680 has 29 K tiles. The four-way split has an uneven final
        # partition and the zero-filled columns must not enter the sum.
        x = torch.ones((64, 3680), device="cuda", dtype=torch.half)
        x[:, ::32] = 2
        a, sa = pack(x)
        w, sw = pack(x)
        param = next(tile for _, tile in candidates(64, 1280, 3680) if tile[-1] == 4)
        expected = torch.full_like(x[:, :64], (31 + 4) * 115)
        actual = sm12x_project(a, w, sa, sw, param)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(_SM == 10, "requires SM10x")
    @torch.inference_mode()
    def test_centered_convolutions_restore_each_tap_and_replay(self):
        from irodori_tts.kernels.cutedsl.sm10x import mx_codec, mx_mean
        from irodori_tts.kernels.mx_layout import WINDOW
        from irodori_tts.kernels.tuning.mx_sweep import MXSweep

        device = torch.device("cuda", torch.cuda.current_device())
        rng = torch.Generator(device=device).manual_seed(19)
        sweep = MXSweep(device, torch.half, False)

        def launch(means, layer, q, scales, skip, y):
            projected = mx_mean.project(means, layer.mean_weight)
            mx_codec.conv(q, scales, layer, projected, skip, y)

        # Cross both a 128-row CTA and a mean-window boundary. The last
        # window of one clip must not contribute to the next clip's halo.
        b, t = 2, 259
        for c, window in WINDOW.items():
            for taps, d in ((1, 1), (7, 9)):
                layer = sweep.layer(c, taps, d)
                q = sweep.tensor(b, t, c).to(torch.float8_e4m3fn)
                scales = torch.randint(124, 130, (b, c // 32, t), device=device, generator=rng)
                scales = scales.byte()
                layer.mx_scale.random_(124, 130, generator=rng)
                means = sweep.tensor(b, (t + window - 1) // window, c)
                skip = sweep.tensor(b, t, c) if taps == 1 else None
                y = means.new_empty(b, t, c)

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    launch(means, layer, q, scales, skip, y)
                    with torch.cuda.graph(graph, stream=stream):
                        launch(means, layer, q, scales, skip, y)
                torch.cuda.current_stream().wait_stream(stream)
                means[0, -1].add_(1)
                means[1].zero_()
                q[1].zero_()
                graph.replay()
                first = y.clone()
                y.fill_(torch.nan)
                graph.replay()
                self.assertTrue(torch.equal(y, first))

                def unpack(x, sf):
                    return x.float() * (sf.float() - 127).exp2().repeat_interleave(32, -1)

                x = unpack(q, scales.transpose(1, 2))
                w = unpack(layer.mx_data.view(c, -1), layer.mx_scale.T).view(c, taps, c)
                projected = (means.double() @ layer.mean_weight.double().T).half()
                ref = torch.nn.functional.conv1d(
                    x.transpose(1, 2), w.transpose(1, 2), padding=d * (taps // 2), dilation=d
                ).transpose(1, 2)
                for tap in range(taps):
                    pos = torch.arange(t, device=device) + (tap - taps // 2) * d
                    valid = (pos >= 0) & (pos < t)
                    panel = projected[:, :, tap * c : (tap + 1) * c]
                    ref[:, valid] += panel[:, pos[valid] // window]
                expected = ref.half() + layer.bias
                if skip is not None:
                    expected += skip
                with self.subTest(channels=c, taps=taps):
                    torch.testing.assert_close(y, expected, rtol=0.002, atol=0.0005)

    @unittest.skipUnless(_SM == 12, "requires SM12x two-warp schedules")
    @torch.inference_mode()
    def test_seven_tap_schedules_agree_at_batch_and_window_boundaries(self):
        from irodori_tts.kernels import mx_decoder
        from irodori_tts.kernels.tuning.mx_sweep import MXSweep

        sweep = MXSweep(torch.device("cuda", torch.cuda.current_device()), torch.half, False)
        dispatch = mx_decoder.dispatch

        def select(schedule):
            def run(x, signature, options, launch):
                if signature[0] == "mx_decoder":
                    return launch(next(opt for opt in options if opt[1][3:] == schedule))
                return dispatch(x, signature, options, launch)

            return patch.object(mx_decoder, "dispatch", run)

        for c in (96, 192):
            # A 27-frame halo spans the three live frames of the final window.
            x = sweep.tensor(2, 259, c)
            x[1, :3] += 1
            x[0, -3:] -= 1
            layer = sweep.layer(c, 7, 9)
            with select(()):
                reference = mx_decoder.convolution(x, layer, None)
            with select((2,) if c == 96 else (2, 2)):
                actual = mx_decoder.convolution(x, layer, None)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    @torch.inference_mode()
    def test_window_means_and_dilated_halo(self):
        from irodori_tts.kernels import mx_decoder
        from irodori_tts.kernels.tuning.mx_sweep import MXSweep

        # The final three samples must be averaged without padded zeros.
        sweep = MXSweep(torch.device("cuda", torch.cuda.current_device()), torch.half, False)
        x = sweep.tensor(2, 387, 96)
        x[:, -3:] += 1
        q = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
        scales = x.new_empty((2, 3, 387), dtype=torch.uint8)
        means = x.new_empty((2, 7, 96))
        smooth = x.new_ones(96)
        mx_decoder._pack_centered(x, None, smooth, q, scales, means)
        expected = torch.stack(
            [x[:, i : i + 64].float().mean(1) for i in range(0, 387, 64)],
            dim=1,
        )
        torch.testing.assert_close(means, expected.half(), rtol=1e-3, atol=2e-6)
        snake = SimpleNamespace(alpha=smooth)
        conv = sweep.layer(96, 7, 9)
        out = sweep.layer(96, 1, 1)
        layers = snake, conv, snake, out
        x = x.transpose(1, 2)
        whole = mx_decoder.residual(x, layers)
        split = mx_decoder._chunked_residual(x, layers, 96 * 256)
        torch.testing.assert_close(split, whole, atol=1e-3, rtol=1e-3)
