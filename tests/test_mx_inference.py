import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from irodori_tts.devices import has_b12x, supports_triton_kernels
from irodori_tts.model_sources import ModelSources
from irodori_tts.packed_weights import FORMAT, check_header


class PackedSelectionTests(unittest.TestCase):
    def test_mx_storage_is_distinct_from_float16_compute_dtype(self):
        header = {"irodori_format": FORMAT, "component": "model", "precision": "w4a8"}
        check_header(header, "model", torch.half, mx_precision="w4a8")
        for mode in (None, "mxfp8"):
            with self.assertRaisesRegex(ValueError, "--model-precision w4a8"):
                check_header(header, "model", torch.half, mx_precision=mode)

    def test_source_resolves_model_and_codec_by_header_independently(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, kind, mode in (
                ("a", "model", "mxfp8"),
                ("b", "model", "w4a8"),
                ("c", "codec", "fp16"),
            ):
                save_file(
                    {"x": torch.zeros(1)},
                    root / (name + ".safetensors"),
                    metadata={"irodori_format": FORMAT, "component": kind, "precision": mode},
                )
            path = root / "sources.json"
            path.write_text(
                json.dumps(
                    {
                        "speech": {"model": ["a.safetensors", "b.safetensors"]},
                        "audio": {"codec": "c.safetensors"},
                    }
                ),
                encoding="utf8",
            )
            sources = ModelSources.read(path)
            choices = {
                "model_source": "speech",
                "codec_source": "audio",
                "model_precision": "w4a8",
                "codec_precision": "fp16",
            }
            resolved = sources.resolve(choices)
            self.assertEqual(Path(resolved["checkpoint_source"]), root / "b.safetensors")
            self.assertEqual(Path(resolved["codec_repo"]), root / "c.safetensors")
            with self.assertRaisesRegex(ValueError, "codec precision"):
                sources.resolve({**choices, "codec_precision": "mxfp8"})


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
        from irodori_tts.kernels.triton.sm12x.mxfp4 import MXFP4
        from irodori_tts.kernels.triton.sm12x.mxfp8 import pack, project

        # Distinct powers of two expose incorrect swizzling or ignored E8M0 scales.
        x = torch.ones((109, 128), device="cuda", dtype=torch.half)
        x *= 2.0 ** (torch.arange(len(x), device=x.device)[:, None] // 32)
        x[::2, 32:64] *= 4
        w = torch.ones((128, 128), device=x.device, dtype=x.dtype)
        w[:, 32:64] *= 2
        w[1::2] *= 0.5
        e = torch.tensor([127, 128, 127, 127], device=x.device, dtype=torch.uint8).repeat(128, 1)
        e[1::2] -= 1
        sw = e.view(4, 32, 4).transpose(0, 1).contiguous().flatten().view(torch.float8_e8m0fnu)
        fp4 = MXFP4(torch.full((128, 64), 0x22, device=x.device, dtype=torch.uint8), sw, None)
        # Four 32-row CTAs share a scale tile. The final CTA is partial.
        a, sa = pack(x)
        tile = next(p for _, p in projection.candidates(len(a), 128, 128) if p[0] == 32)
        expected = x @ w.T
        for packed in (pack(w), fp4):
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
        v = x.new_zeros((352, 20, 64))
        v[96] = 8
        v[224] = 2**-7
        v[225] = 8192
        v[288] = 4
        kv = torch.zeros_like(v), v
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
    def test_interleaved_glu_matches_split_layout(self):
        from irodori_tts.kernels.cutedsl.sm12x import b12x
        from irodori_tts.kernels.triton.sm12x import mxfp8
        from irodori_tts.kernels.triton.sm12x.mxfp4 import MXFP4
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
        for rotated in (False, True):
            if rotated:
                codes = x.new_zeros((7360, 640), dtype=torch.uint8)
                codes[:, 0] = 2
                exp = x.new_full((58 * 128, 40), 127, dtype=torch.uint8)
                exp[:7360, 0] = (w[:, 0].log2() + 127).byte()
                sw = exp.view(-1, 4, 32, 10, 4).transpose(1, 3).contiguous().flatten()
                up = MXFP4(codes, sw.view(torch.float8_e8m0fnu), None)
                rotation = (
                    torch.eye(32, device=x.device, dtype=x.dtype).roll(3, 0).repeat(115, 1, 1)
                )
                down = MXFP4(codes, sw, None, rotation=rotation)
            else:
                up = mxfp8.pack(w)
                down = (x.new_empty((1, 3680)), sa, smooth)
            pair, _, basis = _mlp_weights(up, down)
            raw = x[:, 0:1] * w[:, 0]
            expected = mxfp8.activation(raw, down, glu=True, b12x=True)
            separate = mxfp8.activation(
                b12x.gemm(a, pair[0], sa, pair[1], 128), down, glu=True, b12x=True, paired=True
            )
            fused = b12x.swiglu(a, pair[0], sa, pair[1], basis)
            for actual in (separate, fused):
                self.assertTrue(
                    torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8))
                )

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
        conv = sweep.layer(96, 7, 9, False)
        out = sweep.layer(96, 1, 1, False)
        layers = snake, conv, snake, out
        x = x.transpose(1, 2)
        whole = mx_decoder.residual(x, layers)
        split = mx_decoder._chunked_residual(x, layers, 96 * 256)
        torch.testing.assert_close(split, whole, atol=1e-3, rtol=1e-3)
