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

    @torch.inference_mode()
    def test_residual_tiles_replay_at_clip_edges(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from tests.test_kernels import capture

        rng = torch.Generator(device="cuda").manual_seed(29)

        def native(tensor, signature, options, run):
            return [run(o) for o in options if o[0] in ("cutedsl", "sm90_cute")]

        def apply(x, weight, bias, alpha, proj, proj_bias, skip):
            # Cover every native tile even on machines with a cuDNN profile.
            with patch.object(f16, "dispatch", native):
                hidden = f16.decoder_conv(x, weight, bias, alpha=alpha, dilation=9, wide=True)
                outputs = []
                for h in hidden:
                    outputs.extend(f16.decoder_conv(h, proj, proj_bias, skip=skip))
                if x.size(1) == 96:
                    outputs.extend(
                        f16.decoder_residual(
                            x, weight, bias, alpha, 9, proj, proj_bias, skip, wide=True
                        )
                    )
            return outputs

        for dtype in (torch.float16, torch.bfloat16):
            for c in (96, 192, 384, 768):
                with self.subTest(dtype=dtype, channels=c):
                    # A partial final tile and out-of-bounds taps must not
                    # alias the next clip, including the fused 96-channel path.
                    def rand(*shape, dtype=dtype):
                        return torch.randn(*shape, device="cuda", dtype=dtype, generator=rng)

                    x = rand(2, 129, c).transpose(1, 2)
                    skip = rand(2, 129, c).transpose(1, 2)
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
