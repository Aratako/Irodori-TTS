import importlib.util
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability() == (9, 0)
    and importlib.util.find_spec("triton")
    and importlib.util.find_spec("cutlass")
    and importlib.util.find_spec("tvm_ffi"),
    "requires Hopper and CuTe DSL",
)
class HopperCodecTests(unittest.TestCase):
    @torch.inference_mode()
    def test_short_halo_reuse_at_clip_edges(self):
        from irodori_tts.kernels.cutedsl.sm90.codec import conv

        rng = torch.Generator(device="cuda").manual_seed(89)
        for dtype in (torch.float16, torch.bfloat16):
            opts = {"device": "cuda", "dtype": dtype, "generator": rng}
            x = torch.randn(2, 129, 768, **opts).transpose(1, 2)
            x[1].zero_()
            w = torch.randn(768, 1, 7, 768, **opts).permute(0, 3, 1, 2) * 0.01
            bias = torch.randn(768, **opts)
            alpha = torch.randn(768, **opts).abs() + 0.1
            for dilation in (1, 3):
                ref = torch.empty_like(x.transpose(1, 2))
                conv(x, w, bias, alpha, dilation, None, ref, True, (128, 96, 64))
                for n in (64, 96, 128):
                    y = torch.full_like(ref, torch.nan)
                    conv(x, w, bias, alpha, dilation, None, y, True, (64, n, 64))
                    torch.testing.assert_close(y, ref, rtol=0, atol=0)

    @torch.inference_mode()
    def test_empty_decoder_outputs_and_fused_activations(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        for dtype in (torch.float16, torch.bfloat16):
            x = torch.empty(2, 96, 0, device="cuda", dtype=dtype)
            a = x.new_ones(96)
            w = x.new_empty(96, 1, 7, 96).permute(0, 3, 1, 2)
            proj = x.new_empty(96, 96, 1, 1)
            up = x.new_empty(192, 1, 4, 96).permute(0, 3, 1, 2)
            outputs = [
                f16.snake(x, a),
                f16.decoder_conv(x, w, a, alpha=a),
                *f16.upsample(x.new_empty(2, 192, 0), up, a, True, next_alpha=a),
                *f16.decoder_residual(x, w, a, a, 1, proj, a, x, wide=True, next_alpha=a),
            ]
            for y in outputs:
                self.assertEqual((y.shape, y.device, y.dtype), (x.shape, x.device, x.dtype))

    @torch.inference_mode()
    def test_activated_trials_leave_shortcut_for_exactly_one_live_update(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        def tune(x, signature, options, run, *, trial=None):
            if signature[0] != "decoder_residual":
                return run(options[0])
            for option in options:
                for _ in range(2):
                    _, activation = trial(option)
                    self.assertTrue(torch.isfinite(activation).all())
            return run(options[0])

        for dtype in (torch.float16, torch.bfloat16):
            x = torch.zeros(2, 193, 96, device="cuda", dtype=dtype).transpose(1, 2)
            skip = torch.full_like(x, 0.25)
            bias = x.new_ones(96)
            w = x.new_zeros(96, 1, 7, 96).permute(0, 3, 1, 2)
            proj = x.new_zeros(96, 96, 1, 1)
            with patch.object(f16, "dispatch", tune):
                y, h = f16.decoder_residual(
                    x, w, bias, bias, 3, proj, bias, skip, wide=True, next_alpha=bias
                )
            self.assertTrue(torch.equal(y, torch.full_like(x, 1.25)))
            torch.testing.assert_close(h, (y.float() + y.float().sin().square()).to(dtype))

    @torch.inference_mode()
    def test_mono_unaligned_activated_input(self):
        from irodori_tts.kernels.cutedsl.sm90_plus.mono import mono

        rng = torch.Generator(device="cuda").manual_seed(87)
        for dtype in (torch.float16, torch.bfloat16):

            def rand(n, dtype=dtype):
                return torch.randn(n + 1, dtype=dtype, device="cuda", generator=rng)[1:]

            x = rand(2 * 97 * 96).view(2, 97, 96).transpose(1, 2)
            w = rand(672).view(1, 1, 7, 96).permute(0, 3, 1, 2)
            alpha = rand(96).fill_(1)
            bias = rand(1)
            actual = mono(x, w, bias, alpha)
            ref = mono(x.transpose(1, 2).clone().transpose(1, 2), w.clone(), bias, alpha.clone())
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)

    @torch.inference_mode()
    def test_upsample_ring_reuse_and_partial_wave(self):
        from irodori_tts.kernels.cutedsl.sm90.upsample import upsample

        rng = torch.Generator(device="cuda").manual_seed(47)
        for dtype in (torch.float16, torch.bfloat16):
            opts = {"device": "cuda", "dtype": dtype, "generator": rng}
            for c, stride, rows in ((192, 8, 192), (384, 10, 192), (768, 12, 64)):
                with self.subTest(dtype=dtype, channels=c):
                    length = rows + 1
                    x = torch.randn(2, length, 2 * c, **opts).transpose(1, 2)
                    x[1].zero_()
                    w = torch.randn(2 * c, 1, 2 * stride, c, **opts).permute(0, 3, 1, 2) * 0.01
                    bias = torch.randn(c, **opts) * 0.01
                    y = x.new_full((2, stride * length, c), torch.nan)
                    wide = dtype == torch.bfloat16
                    upsample(x, w, bias, y, wide, (rows, 128))
                    ref = (
                        F.conv_transpose1d(
                            x.float(), w.squeeze(2).float(), stride=stride, padding=stride // 2
                        )
                        .transpose(1, 2)
                        .to(dtype)
                        + bias
                    )
                    self.assertTrue(torch.equal(y[1], bias.expand_as(y[1])))
                    err = (y[0].float() - ref[0].float()).norm() / ref[0].float().norm()
                    self.assertLess(err, 0.001 if wide else 0.004)

    @unittest.skipUnless(importlib.util.find_spec("dacvae"), "requires DACVAE")
    @torch.inference_mode()
    def test_decoder_stage_and_mono_replay(self):
        from dacvae.model.dacvae import DecoderBlock, WatermarkEncoderBlock

        from irodori_tts.dacvae_f16 import Snake, prepare_codec
        from tests.test_kernels import capture

        rng = torch.Generator(device="cuda").manual_seed(31)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(31)
            stages = torch.nn.Sequential(DecoderBlock(384, 192, 8), DecoderBlock(192, 96, 2))
            head = WatermarkEncoderBlock()
        prepare_codec(stages, in_decoder=True)
        prepare_codec(head, in_decoder=True)
        head.pre[-1] = torch.nn.Identity()
        model = torch.nn.Sequential(stages, head.pre).cuda()
        for layer in model.modules():
            if isinstance(layer, Snake):
                layer.alpha.uniform_(0.1, 2.0, generator=rng)

        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model.to(dtype=dtype)
                x = torch.randn(2, 3073, 384, device="cuda", dtype=dtype, generator=rng)
                x = x.transpose(1, 2)
                graph, actual = capture(model, (x,), torch.cuda.Stream())
                x[0].neg_()
                x[1].zero_()
                original = x.clone()
                graph.replay()
                # Run every activation separately, including the one before the
                # seven-tap mono filter. A partial tile straddles each clip end.
                expected = original
                for stage in stages:
                    for index in (0, 1, 4, 5, 8, 9):
                        expected = stage.block[index](expected)
                for layer in head.pre:
                    expected = layer(expected)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(x, original))
                del graph, actual

    @torch.inference_mode()
    def test_residual_tiles_replay_at_clip_edges(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from tests.test_kernels import capture

        rng = torch.Generator(device="cuda").manual_seed(29)

        def native(tensor, signature, options, run):
            return [run(o) for o in options if o[0] in ("cutedsl", "sm90_cute")]

        def apply(x, weight, bias, alpha, proj, proj_bias, skip):
            # Cover every native tile, including the large-grid schedules.
            with patch.object(f16, "dispatch", native):
                hidden = f16.decoder_conv(x, weight, bias, alpha=alpha, dilation=9, wide=True)
                outputs = []
                for h in hidden:
                    outputs.extend(f16.decoder_conv(h, proj, proj_bias, skip=skip))
                if x.size(1) in (96, 192):
                    outputs.extend(
                        f16.decoder_residual(
                            x, weight, bias, alpha, 9, proj, proj_bias, skip, wide=True
                        )
                    )
            return outputs

        for dtype in (torch.float16, torch.bfloat16):
            for c in (96, 192, 384, 768):
                with self.subTest(dtype=dtype, channels=c):
                    # Out-of-bounds taps must not alias the next clip.
                    length = 257 if c == 768 else 193

                    def rand(*shape, dtype=dtype):
                        return torch.randn(*shape, device="cuda", dtype=dtype, generator=rng)

                    x = rand(2, length, c).transpose(1, 2)
                    skip = rand(2, length, c).transpose(1, 2)
                    weight = rand(c, 1, 7, c).permute(0, 3, 1, 2) * 0.02
                    proj = rand(c, c, 1, 1) * 0.05
                    bias, proj_bias, alpha = rand(c), rand(c), rand(c).abs().add_(0.1)

                    args = (x, weight, bias, alpha, proj, proj_bias, skip)
                    graph, outputs = capture(apply, args, torch.cuda.Stream())
                    self.assertTrue(outputs)
                    x[0].neg_()
                    x[1].zero_()
                    skip.neg_()
                    graph.replay()
                    h = F.conv1d(x.float(), weight.squeeze(2).float(), padding=27, dilation=9)
                    h = (h.to(dtype) + bias[:, None]).float()
                    a = alpha[:, None].float()
                    h = (h + torch.sin(a * h).square() / (a + 1.0e-9)).to(dtype)
                    y = F.conv1d(h.float(), proj.squeeze(2).float()).to(dtype)
                    expected = y + proj_bias[:, None] + skip
                    for actual in outputs:
                        self.assertTrue(actual.transpose(1, 2).is_contiguous())
                        for result, ref in zip(actual, expected, strict=True):
                            err = (result.float() - ref.float()).norm() / ref.float().norm()
                            self.assertLess(err, 0.001)
