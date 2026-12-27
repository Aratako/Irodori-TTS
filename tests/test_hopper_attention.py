import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from irodori_tts.velocity_graphs import _PackedFrames


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (9, 0)
    and importlib.util.find_spec("cutlass")
    and importlib.util.find_spec("tvm_ffi"),
    "requires Hopper and CuTe DSL",
)
class HopperPagedAttentionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_paged_gate_without_fa3_and_without_cute(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.kernels import fa3

        rng = torch.Generator(device="cuda").manual_seed(117)
        opts = {"device": "cuda", "dtype": torch.bfloat16, "generator": rng}
        mask = torch.ones(1, 64, device="cuda", dtype=torch.bool)
        valid = torch.nn.functional.pad(mask, (0, 13), value=True)
        q, k, v, gate = torch.randn(4, 64, 20, 64, **opts)
        keys, values = torch.randn(2, 1, 13, 1, 20, 64, **opts)
        expected = (
            F.scaled_dot_product_attention(
                q.transpose(0, 1).float(),
                torch.cat((k, keys[0, :, 0])).transpose(0, 1).float(),
                torch.cat((v, values[0, :, 0])).transpose(0, 1).float(),
            )
            .transpose(0, 1)
            .to(q.dtype)
            * gate.sigmoid()
        )

        def run():
            layout = _PackedFrames(mask, valid, 64, 1, paged_layers=1)
            layout.prepare_pages(keys, values)
            layout.keys[:64, 0].copy_(k)
            layout.values[:64, 0].copy_(v)
            actual = f16.paged_attention(q, layout, 0, gate.flatten(1))
            torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)

        # Neither the probe nor the scheduler may run on the native path.
        with patch.object(fa3, "usable", side_effect=AssertionError("unexpected FA3 probe")):
            run()
        if fa3.usable(q.device, q.dtype):
            with patch.object(f16, "_cute", return_value=None):
                run()

    @torch.inference_mode()
    def test_packed_qkvg_replay_updates_only_frame_pages(self):
        from irodori_tts.kernels.cutedsl.sm90 import norm, projection
        from irodori_tts.kernels.triton.norm import norm_rope
        from tests.test_kernels import capture

        rng = torch.Generator(device="cuda").manual_seed(71)
        for dtype in (torch.float16, torch.bfloat16):

            def rand(*shape, dtype=dtype):
                return torch.randn(*shape, device="cuda", dtype=dtype, generator=rng)

            x = rand(1, 257, 1280)
            weight = rand(5120, 1280) * 0.02
            attn = SimpleNamespace(
                heads=20,
                head_dim=64,
                q_norm=SimpleNamespace(weight=rand(20, 64), eps=1e-6),
                k_norm=SimpleNamespace(weight=rand(20, 64)),
            )
            angle = rand(1, 257, 32).float()
            keys, values = rand(2, 276, 1, 20, 64)
            expected_k, expected_v = keys.clone(), values.clone()

            for tile in (
                None,
                (128, 128, 3, 0),
                (128, 128, 6, 0),
                (128, 128, 3, 1),
                (128, 128, 6, 1),
            ):

                def apply(x, weight, angle, tile, attn, keys, values):
                    cs, sn = angle.cos(), angle.sin()
                    if tile is not None:
                        return projection.qkvg(x, weight, tile, attn, cs, sn, keys, values)
                    q, k, v, gate = F.linear(x, weight).chunk(4, -1)
                    norm.norm_rope(q, k, attn, cs, sn, v, keys, values)
                    return q, gate

                args = (x, weight, angle, tile, attn, keys, values)
                graph, (q, gate) = capture(apply, args, torch.cuda.Stream())
                x.neg_()
                angle.mul_(2)
                weight[1280:2560].neg_()
                graph.replay()
                rq, rk, rv, rg = F.linear(x, weight).chunk(4, -1)
                norm_rope(rq, rk, attn, angle.cos(), angle.sin(), rv, expected_k, expected_v)
                for got, ref in ((q, rq), (gate, rg), (keys, expected_k), (values, expected_v)):
                    err = (got.float() - ref.float()).norm() / ref.float().norm()
                    self.assertLess(err, 0.001)
                self.assertTrue(torch.equal(keys[257:], expected_k[257:]))
                self.assertTrue(torch.equal(values[257:], expected_v[257:]))
                del graph, q, gate

    @staticmethod
    def _attend(mask, context, keys, values, qkvg):
        from irodori_tts.kernels.cutedsl.sm90.attention import paged

        valid = torch.cat((mask, context), dim=1)
        layout = _PackedFrames(mask, valid, 640, 1, paged_layers=2, tag_rows=1)
        layout.prepare_pages(keys, values)
        q, k, v, gate = qkvg.flatten(0, 1)[layout.take].unbind(1)
        layout.keys[: len(k), 0].copy_(k)
        layout.values[: len(v), 0].copy_(v)
        outputs = [paged(q, layout, 1, gate.flatten(1)[None], n=n) for n in (64, 80, 96, 112, 128)]
        return outputs, layout.restore

    @torch.inference_mode()
    def test_replay_changes_frame_boundaries_and_shared_context_pages(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                opts = {"device": "cuda", "dtype": dtype, "generator": generator}
                qkvg = torch.randn(3, 512, 4, 20, 64, **opts)
                keys, values = torch.randn(2, 2, 83, 2, 20, 64, **opts)
                mask = torch.zeros(3, 512, dtype=torch.bool, device="cuda")
                context = torch.zeros(3, 83, dtype=torch.bool, device="cuda")

                # The same graph must handle a partial tile, an empty row, and a
                # tile crossing from contiguous frames to non-contiguous context.
                mask[:, :80] = True
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self._attend(mask, context, keys, values, qkvg)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs, restore = self._attend(mask, context, keys, values, qkvg)
                for lengths in ((0, 125, 125), (64, 63, 120), (82, 82, 82), (511, 64, 65)):
                    order = torch.rand(mask.shape, device="cuda", generator=generator).argsort(1)
                    mask.copy_(order < torch.tensor(lengths, device="cuda")[:, None])
                    context.copy_(
                        torch.rand(context.shape, device="cuda", generator=generator) > 0.4
                    )
                    context[1].zero_()
                    graph.replay()
                    q, k, v, gate = qkvg.unbind(2)
                    expected = F.scaled_dot_product_attention(
                        q.float().transpose(1, 2),
                        torch.cat((k, keys[[0, 0, 1], :, 1]), 1).float().transpose(1, 2),
                        torch.cat((v, values[[0, 0, 1], :, 1]), 1).float().transpose(1, 2),
                        attn_mask=torch.cat((mask, context), 1)[:, None, None, :],
                    ).transpose(1, 2)
                    expected = (expected.to(dtype) * gate.sigmoid()).float()
                    tol = 0.01 if dtype == torch.bfloat16 else 0.002
                    for out in outputs:
                        torch.testing.assert_close(
                            out[restore][mask].float(), expected[mask], atol=tol, rtol=tol
                        )
                        padding = out[sum(lengths) :]
                        pad = v[mask][0] * gate[0, 0].sigmoid()
                        torch.testing.assert_close(padding, pad.expand_as(padding))
