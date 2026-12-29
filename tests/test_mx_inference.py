import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.devices import has_b12x, supports_triton_kernels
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


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 12
    and supports_triton_kernels(torch.device("cuda"))
    and has_b12x(),
    "requires SM12x, Triton and CuTe DSL",
)
class MXKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_block_scales_and_partial_rows(self):
        from irodori_tts.kernels.triton.sm12x import projection
        from irodori_tts.kernels.triton.sm12x.mxfp8 import pack, project

        # Distinct powers of two expose incorrect swizzling or ignored E8M0 scales.
        x = torch.ones((109, 128), device="cuda", dtype=torch.half)
        x *= 2.0 ** (torch.arange(len(x), device=x.device)[:, None] // 32)
        x[::2, 32:64] *= 4
        w = torch.ones((128, 128), device=x.device, dtype=x.dtype)
        w[:, 32:64] *= 2
        w[1::2] *= 0.5
        # Four 32-row CTAs share a scale tile. The final CTA is partial.
        a, sa = pack(x)
        tile = next(p for _, p in projection.candidates(len(a), 128, 128) if p[0] == 32)
        expected = x @ w.T
        packed = pack(w)
        torch.testing.assert_close(project(x, packed, b12x=True), expected, rtol=0, atol=0)
        y = projection.project(a, packed[0], sa, packed[1], tile)
        torch.testing.assert_close(y[: len(x)], expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_cfg_context_rows_tag_drop_and_masked_values(self):
        from irodori_tts.kernels.triton.sm12x.mx_attention import attention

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
        from irodori_tts.kernels.triton.sm12x.mx_attention import attention, prepare_context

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
        from irodori_tts.kernels.triton.sm12x.mx_attention import attention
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

    @torch.inference_mode()
    def test_interleaved_glu_matches_split_layout(self):
        from irodori_tts.kernels import tuning
        from irodori_tts.kernels.cutedsl.sm12x import b12x
        from irodori_tts.kernels.triton.sm12x import mxfp8
        from irodori_tts.mx_weights import _mlp_weights

        # The halves meet in the middle of a 128-row scale tile. Include
        # a final partial M tile and distinct scales on both sides of the split.
        x = torch.zeros((144, 1280), device="cuda", dtype=torch.half)
        x[:, 0] = 1
        x[128:, 0] = -1
        a, sa = mxfp8.pack(x)
        w = x.new_zeros((7360, 1280))
        w[:, 0] = 2.0 ** (torch.arange(7360, device=x.device) % 7 - 3)
        smooth = x.new_ones(3680)
        up = mxfp8.pack(w)
        down = (x.new_empty((1, 3680)), sa, smooth)
        pair, _, down_smooth = _mlp_weights(up, down)
        raw = x[:, 0:1] * w[:, 0]
        expected = mxfp8.activation(raw, down, glu=True, b12x=True)
        separate = mxfp8.activation(
            b12x.gemm(a, pair[0], sa, pair[1], 128), down, glu=True, b12x=True, paired=True
        )
        fused = b12x.swiglu(a, pair[0], sa, pair[1], down_smooth)
        with patch.object(tuning, "projection_orders", return_value=(1,)):
            column_first = b12x.swiglu(a, pair[0], sa, pair[1], down_smooth)
        for actual in (separate, fused, column_first):
            self.assertTrue(torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8)))

            def active(scales):
                return (
                    scales.view(torch.uint8)
                    .view(-1, 29, 32, 4, 4)
                    .transpose(1, 3)
                    .reshape(-1, 116)[:144]
                )

            self.assertTrue(torch.equal(active(expected[1]), active(actual[1])))

    @torch.inference_mode()
    def test_split_k_covers_partial_last_block(self):
        from irodori_tts.kernels.triton.sm12x import projection
        from irodori_tts.kernels.triton.sm12x.mxfp8 import pack

        # 3680 has 29 K tiles. The four-way split has an uneven final
        # partition and the zero-filled columns must not enter the sum.
        x = torch.ones((64, 3680), device="cuda", dtype=torch.half)
        x[:, ::32] = 2
        a, sa = pack(x)
        w, sw = pack(x)
        param = next(tile for _, tile in projection.candidates(64, 1280, 3680) if tile[-1] == 4)
        expected = torch.full_like(x[:, :64], (31 + 4) * 115)
        actual = projection.project(a, w, sa, sw, param)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_seven_tap_schedules_agree_at_batch_and_window_boundaries(self):
        from irodori_tts.kernels.triton.sm12x import mx_decoder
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
        from irodori_tts.kernels.triton.sm12x import mx_decoder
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
