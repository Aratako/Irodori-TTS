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
    def test_final_norm_replay_rounds_gate_before_cancellation(self):
        from irodori_tts.kernels.f16_dispatcher import final_norm
        from irodori_tts.layers import RMSNorm
        from tests.test_kernels import capture

        rng = torch.Generator(device="cuda").manual_seed(44)
        for dtype in (torch.float16, torch.bfloat16):
            opts = {"device": "cuda", "dtype": dtype, "generator": rng}
            x, update = torch.randn(2, 1, 129, 1280, **opts)
            gate = torch.randn(1280, **opts)
            layer = RMSNorm(1280).to(x)
            layer.weight.normal_(generator=rng)
            graph, y = capture(final_norm, (layer, x, update, gate), torch.cuda.Stream())
            gate.neg_()
            x[:, :1].copy_(-gate * update[:, :1])
            graph.replay()
            torch.testing.assert_close(y, layer(x + gate * update))
            self.assertEqual(y[:, :1].count_nonzero().item(), 0)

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
    def test_shared_pages_with_large_scores_and_empty_keys(self):
        from irodori_tts.kernels.cutedsl.sm90.attention import paged

        opts = {"device": "cuda", "dtype": torch.bfloat16}
        # Large equal scores must give each key an equal share. The second
        # sequence has live queries but no keys, unlike the final padding row.
        q = torch.full((1536, 20, 64), 5e4, **opts)
        keys = torch.full((3, 1, 20, 64), 5e4, **opts)
        values = torch.empty_like(keys)
        for page, value in zip(values, (1, 3, 7), strict=True):
            page.fill_(value)
        layout = SimpleNamespace(
            keys=keys,
            values=values,
            pages=torch.tensor(
                [[[1, 2], [-1, -1], [2, 0], [1, 0], [0, 0]]], device="cuda", dtype=torch.int32
            ).repeat(1, 1, 192),
            counts=torch.tensor([384, 0, 1, 2, 1], device="cuda", dtype=torch.int32),
            cu_q=torch.tensor([0, 384, 768, 1152, 1535, 1536], device="cuda", dtype=torch.int32),
            max_q=384,
        )
        expected = torch.tensor([5, 0, 7, 2], **opts).repeat_interleave(384)
        expected[-1] = 1
        # n=64 pairs two query tiles at this medium clip width and batch size.
        for n in (64, 112):
            with self.subTest(n=n):
                y = paged(q, layout, 0, n=n)
                torch.testing.assert_close(y, expected[:, None, None].expand_as(y))

    @torch.inference_mode()
    def test_joined_projection_crosses_int32_offset_without_fa3(self):
        from irodori_tts.kernels import f16_dispatcher as f16
        from irodori_tts.kernels import fa3
        from irodori_tts.kernels.cutedsl.sm90 import norm

        if torch.cuda.mem_get_info()[0] < 10 << 30:
            self.skipTest("large joined projection needs 10 GiB free")
        # 70 requests × 4 CFG branches. The last sequence straddles 2**31
        # elements in joined QKVG, but not in the contiguous output.
        rows, frames, tokens = 280, 1500, 420032
        opts = {"device": "cuda", "dtype": torch.float16}
        mask = (torch.arange(1504, device="cuda") < frames).expand(rows, -1)
        layout = _PackedFrames(mask, mask, tokens, 70, paged_layers=1)
        context = torch.empty(70, 0, 1, 20, 64, **opts)
        joined = torch.zeros(1, tokens, 5120, **opts)
        last = slice((rows - 1) * frames, rows * frames)
        joined[:, last].normal_(generator=torch.Generator(device="cuda").manual_seed(42))
        q, k, v, gate = joined.chunk(4, -1)
        scale = SimpleNamespace(weight=torch.ones(20, 64, **opts), eps=1e-6)
        attn = SimpleNamespace(q_norm=scale, k_norm=scale)
        angle = torch.zeros(1, tokens, 32, device="cuda")

        def heads(t):
            return t[0, last].view(frames, 20, 64).transpose(0, 1).float()

        def normalized(t):
            return F.rms_norm(heads(t), (64,), eps=scale.eps).half().float()

        expected = F.scaled_dot_product_attention(normalized(q), normalized(k), heads(v))
        expected = expected * heads(gate).sigmoid()
        with patch.object(fa3, "usable", side_effect=AssertionError("unexpected FA3 probe")):
            layout.prepare_pages(context, context)
            norm.norm_rope(q, k, attn, angle.cos(), angle.sin(), v, layout.keys, layout.values)
            actual = f16.paged_attention(q.view(tokens, 20, 64), layout, 0, gate)
        torch.testing.assert_close(
            actual[last].transpose(0, 1).float(), expected, atol=0.002, rtol=0.002
        )

    @torch.inference_mode()
    def test_padding_sequence_exceeds_grid_z_limit(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        rows, tokens = 65535, 65536
        mask = torch.ones(rows, 1, device="cuda", dtype=torch.bool)
        layout = _PackedFrames(mask, mask, tokens, 1, paged_layers=1)
        context = torch.empty(1, 0, 1, 20, 64, device="cuda", dtype=torch.bfloat16)
        layout.prepare_pages(context, context)
        layout.keys.zero_()
        layout.values.fill_(1)
        layout.values[0].fill_(2)
        q = layout.keys[:, 0]
        actual = f16.paged_attention(q, layout, 0)
        self.assertTrue(torch.equal(actual[:rows], layout.values[:rows, 0]))
        self.assertTrue(torch.equal(actual[-1], layout.values[0, 0]))

    @torch.inference_mode()
    def test_packed_qkvg_replay_updates_only_frame_pages(self):
        from irodori_tts.kernels.cutedsl.sm90 import norm, projection
        from irodori_tts.kernels.triton.shared.norm import norm_rope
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
                # The 64-key kernel uses two consumer groups at this graph width.
                qkvg = torch.randn(3, 768, 4, 20, 64, **opts)
                keys, values = torch.randn(2, 2, 83, 2, 20, 64, **opts)
                mask = torch.zeros(3, 768, dtype=torch.bool, device="cuda")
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
                for lengths in (
                    (0, 1, 0),
                    (0, 125, 125),
                    (64, 63, 120),
                    (82, 82, 82),
                    (511, 64, 65),
                    (0, 512, 128),
                ):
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
