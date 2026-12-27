"""Latent generation: guidance per condition, the samplers, history and clip limits."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

import torch

from irodori_tts import attention, generation
from irodori_tts.config import TrainConfig
from irodori_tts.generation import generate_latents
from irodori_tts.guidance import DEFAULT_TAG_SCALE, CfgGuidance
from irodori_tts.kernels import fa3, fa4
from irodori_tts.layers import half_rotary
from irodori_tts.model import JointAttention, TextToLatentRFDiT
from irodori_tts.rf import _time_schedule, sample_euler_rf_cfg
from irodori_tts.velocity_graphs import VelocityGraphs, _modernbert, _PackedFrames
from tests.support import batch, make_nonzero, tiny_config, tiny_model
from tests.test_codec import tiny_decoder

requires_graphs = unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and find_spec("triton")
    and torch.cuda.get_device_capability()[0] >= 8,
    "requires NVIDIA Ampere or newer and Triton",
)

requires_fa3 = unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability()[0] in (8, 9)
    and find_spec("flash_attn_3")
    and find_spec("triton"),
    "requires Ampere, Ada or Hopper and flash-attn-3",
)


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    @patch.dict("os.environ", IRODORI_ATTENTION_BACKEND="")
    @patch.object(fa3, "_varlen_func", object())
    def test_fa3_varlen_dispatch_requires_ampere_and_a_working_kernel(self):
        for capability, working, expected in (
            ((7, 5), True, False),
            ((8, 0), True, True),
            ((8, 9), True, True),
            ((8, 6), False, False),
            ((9, 0), True, True),
            ((10, 0), True, False),
            ((12, 0), True, False),
        ):
            with (
                self.subTest(capability=capability, working=working),
                patch.dict(fa3._device_ok_cache, clear=True),
                patch.object(torch.cuda, "get_device_capability", return_value=capability),
                patch.object(fa3, "_probe", return_value=working) as probe,
            ):
                usable = fa3.usable(torch.device("cuda:0"), torch.bfloat16)
                self.assertEqual(usable, expected)
                if capability[0] not in (8, 9):
                    probe.assert_not_called()

    @requires_graphs
    @unittest.skipUnless(torch.backends.cuda.is_flash_attention_available(), "requires FA2")
    @torch.inference_mode()
    def test_blackwell_sampling_uses_optional_fa4_or_torch(self):
        model = tiny_model(model_dim=128, num_heads=2).cuda().bfloat16().eval()
        for major in (10, 12):
            for installed in (True, False):
                with (
                    self.subTest(major=major, installed=installed),
                    patch.object(torch.cuda, "get_device_capability", return_value=(major, 0)),
                    patch.dict(fa3._device_ok_cache, clear=True),
                    patch.object(fa3, "_probe") as probe,
                    patch.object(fa4, "load", return_value=object() if installed else None),
                ):
                    graphs = VelocityGraphs(model)
                    self.assertEqual(graphs.paged, installed)
                    self.assertTrue(graphs.packed)
                    probe.assert_not_called()

    @requires_graphs
    @patch.dict("os.environ", IRODORI_ATTENTION_BACKEND="")
    @torch.inference_mode()
    def test_small_sampling_shares_paged_context(self):
        model = tiny_model(model_dim=1280, num_heads=20, num_layers=1).cuda().eval()
        for dtype in (torch.float16, torch.bfloat16):
            model.to(dtype)
            for sm in ((8, 0), (9, 0), (10, 0), (10, 3), (12, 0)):
                with (
                    self.subTest(sm=sm, dtype=dtype),
                    patch.object(torch.cuda, "get_device_capability", return_value=sm),
                    patch.dict(fa3._device_ok_cache, clear=True),
                    patch.object(fa3, "_varlen_func", object()),
                    patch.object(fa3, "_probe", return_value=True),
                    patch.object(fa4, "load", return_value=object()),
                ):
                    graphs = VelocityGraphs(model)
                    self.assertTrue(graphs.paged)
                    self.assertTrue(graphs.packed)
                    self.assertEqual(graphs.fused, sm[0] in (8, 12))

    @requires_graphs
    @torch.inference_mode()
    def test_sm10x_small_uses_native_pages_without_fa4(self):
        from irodori_tts.kernels.f16_dispatcher import sm10x_cute

        if not sm10x_cute(torch.device("cuda")):
            self.skipTest("requires SM10x and CuTe DSL")
        model = tiny_model(model_dim=1280, num_heads=20, num_layers=1).cuda().half().eval()
        with patch.object(fa4, "load", side_effect=AssertionError("unexpected FA4 probe")):
            self.assertTrue(VelocityGraphs(model).paged)
            model.mx_attention_precision = "int8"
            self.assertTrue(VelocityGraphs(model).mx_paged)

    @requires_graphs
    @torch.inference_mode()
    def test_reference_padding_does_not_change_noise_scale(self):
        model = tiny_model().cuda().eval()
        graphs = VelocityGraphs(model)
        inputs = batch("cuda")
        for width in (7, 3, 8):
            inputs["ref_latent"] = torch.randn(2, width, model.cfg.latent_dim, device="cuda")
            inputs["ref_mask"] = torch.ones(2, width, dtype=torch.bool, device="cuda")
            expected = model.encode_conditions(inputs)
            actual, _ = graphs.encode(inputs, has_reference=True, has_voice=True, has_style=True)
            torch.testing.assert_close(actual.speaker_mask, expected.speaker_mask)
            torch.testing.assert_close(actual.speaker.std(), expected.speaker.std())
        self.assertEqual(len(graphs.encoders), 1)

    def test_nonuniform_rf_schedule_preserves_the_guidance_boundaries(self):
        device = torch.device("cpu")
        full = _time_schedule(40, "linear", -1.0, device)
        fast = _time_schedule(24, "nonuniform", -1.0, device)
        indices = [*range(15), 17, 20, 23, 26, 29, 32, 35, 38, 39, 40]
        torch.testing.assert_close(fast, full[indices], atol=0, rtol=0)
        self.assertEqual(int((fast >= 0.7).sum()), 12)
        self.assertEqual(int((fast >= 0.5).sum()), 16)
        with self.assertRaisesRegex(ValueError, "num_steps=24"):
            _time_schedule(40, "nonuniform", -1.0, device)

    @requires_graphs
    @torch.inference_mode()
    def test_graph_setup_keeps_no_sampler_copies_before_first_bind(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                model = tiny_model().to(device="cuda", dtype=dtype).eval()
                before = torch.cuda.memory_allocated()
                graphs = VelocityGraphs(model)
                allocated = torch.cuda.memory_allocated() - before
                del graphs
                self.assertEqual(allocated, 0)

    @requires_graphs
    @torch.inference_mode()
    def test_duration_graph_refreshes_brackets_scopes_and_padding(self):
        model = tiny_model(use_duration_predictor=True).cuda().eval()
        predictor = model.duration_predictor
        for head in (
            predictor.token_out_proj,
            predictor.unit_out_proj,
            predictor.scope_rate_out_proj,
        ):
            head.weight.normal_(std=0.2)
        graphs = VelocityGraphs(model)
        inputs = batch("cuda")
        for rows in (
            [[2, 3, 0], [10, 11, 4]],
            [[32, 34, 2, 35, 33], [5, 10, 6, 3, 0]],
            [[4, 5, 11, 6], [32, 4, 33, 0]],
            [[4, 2, 11, 10], [3, 0, 0, 0]],
        ):
            ids = torch.tensor(rows)
            mask = ids != 0
            inputs.update(text_ids=ids.cuda(), text_mask=mask.cuda())
            conditions, frames = graphs.encode(
                inputs,
                has_reference=True,
                has_voice=True,
                has_style=True,
                duration_text=(ids, mask),
            )
            expected = model.duration_log_frames(conditions, inputs["text_ids"])
            torch.testing.assert_close(frames, expected)
        self.assertEqual(len(graphs.encoders), 2)

    @requires_graphs
    @torch.inference_mode()
    def test_packed_graph_refreshes_unequal_lengths_and_cfg_masks(self):
        self._check_cfg_replay(tiny_model().cuda().bfloat16().eval(), fused=False)

    @requires_graphs
    @patch("irodori_tts.velocity_ops.prefer_flash_attention", return_value=False)
    @torch.inference_mode()
    def test_fused_graph_refreshes_unequal_lengths_and_cfg_masks(self, _prefer_flash):
        for dtype, accum in ((torch.float16, True), (torch.float16, False), (torch.bfloat16, True)):
            with self.subTest(dtype=dtype, fp16_accum=accum):
                model = tiny_model(model_dim=1280, num_heads=20, num_layers=1, mlp_ratio=2.875)
                self._check_cfg_replay(model.cuda().to(dtype).eval(), fused=True, fp16_accum=accum)

    def _check_cfg_replay(self, model, *, fused, fp16_accum=True):
        if fused:
            model.out_proj.weight.normal_(std=model.cfg.model_dim**-0.5)
        else:
            make_nonzero(model)
        projections = None
        if fused:
            from irodori_tts.packed_weights import join_projections

            projections = join_projections(model.blocks)
            self.assertEqual(
                projections[0][0].data_ptr(), model.blocks[0].attention.wq.weight.data_ptr()
            )
        # Replaying the same mask checks exact equality after other masks use the buffers.
        graphs = VelocityGraphs(
            model, projections=projections, model_fp16_accum=fp16_accum, model_deterministic=True
        )
        self.assertEqual(graphs.model_fp16_accum, fp16_accum and model.dtype == torch.float16)
        self.assertEqual(graphs.fused, fused)
        inputs = batch("cuda")
        inputs["prefix_latent"] = inputs["prefix_latent"].to(model.dtype)
        inputs["ref_latent"] = inputs["ref_latent"].to(model.dtype)
        cond = model.encode_conditions(inputs)
        stripped = cond.text_mask.clone()
        stripped[0] = False
        stripped[1, -2:] = False
        plain = model.encode_text(inputs["text_ids"], stripped), stripped
        noise = torch.randn(2, 32, model.cfg.latent_dim, device="cuda", dtype=model.dtype)
        for tag in (None, plain):
            outputs = []
            for lengths in ([8, 29], [31, 4], [8, 29]):
                mask = (
                    torch.arange(32, device="cuda") < torch.tensor(lengths, device="cuda")[:, None]
                )
                args = {"initial_noise": noise, "untagged_text": tag, "num_steps": 3}
                expected = sample_euler_rf_cfg(model, cond, mask, **args)
                actual = sample_euler_rf_cfg(
                    model, cond, mask, **args, velocity_graphs=graphs, rf_cuda_graph=True
                )
                if fused and model.dtype == torch.bfloat16:
                    # CFG amplifies rounding differences across three Euler updates.
                    delta = actual.float() - expected.float()
                    self.assertLess(delta.norm() / expected.float().norm(), 0.015)
                    torch.testing.assert_close(actual, expected, atol=0.09, rtol=0.02)
                else:
                    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.02)
                outputs.append(actual)
            torch.testing.assert_close(outputs[-1], outputs[0], atol=0, rtol=0)

    @requires_graphs
    @torch.inference_mode()
    def test_decoder_graph_reuses_buffers_without_leaking_the_padded_tail(self):
        graphs = VelocityGraphs(tiny_model().cuda().eval())
        decoder = tiny_decoder().cuda()
        for length in (31, 5, 33, 9, 31):
            clips = torch.randn(1, length, 8, device="cuda")
            expected = decoder(clips.transpose(1, 2)).cpu()
            torch.testing.assert_close(graphs.decode(decoder, clips, [length])[0], expected[0])
        self.assertEqual(len(graphs.decoders), 2)

    @requires_graphs
    @torch.inference_mode()
    def test_packed_decoder_resets_positions_and_isolates_neighbours(self):
        decoder = tiny_decoder().cuda()
        graphs = VelocityGraphs(tiny_model().cuda().eval())
        clips = torch.randn(3, 57, 8, device="cuda")
        for lengths in ([7, 43, 9], [37, 1, 6], [12, 23, 57]):
            actual = graphs.decode(decoder, clips, lengths)
            for i, length in enumerate(lengths):
                expected = decoder(clips[i : i + 1, :length].transpose(1, 2)).cpu()
                torch.testing.assert_close(actual[i], expected[0])
            clips[0].normal_(std=3)
            clips[2].zero_()
            changed = graphs.decode(decoder, clips, lengths)
            torch.testing.assert_close(changed[1], actual[1], atol=0, rtol=0)

    @requires_graphs
    @torch.inference_mode()
    def test_pages_share_context_and_keep_each_branch_mask(self):
        from irodori_tts.kernels.f16_dispatcher import paged_attention

        device = torch.device("cuda")
        if not (fa3.usable(device, torch.bfloat16) or fa4.usable(device, torch.bfloat16)):
            self.skipTest("requires paged attention")
        lengths = torch.tensor([2, 11, 2, 11], device="cuda")
        mask = torch.arange(12, device="cuda")[None] < lengths[:, None]
        context = torch.rand(4, 7, device="cuda") > 0.4
        context[-1] = False
        valid = torch.cat((mask, context), dim=1)
        layout = _PackedFrames(mask, valid, 64, 2, paged_layers=2)
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        keys, values = torch.randn(2, 2, 7, 2, 3, 64, **opts)
        layout.prepare_pages(keys, values)
        for layer in range(2):
            q, k, v = torch.randn(3, 4, 12, 3, 64, **opts)
            layout.keys[:64, 0].copy_(k.flatten(0, 1)[layout.take])
            layout.values[:64, 0].copy_(v.flatten(0, 1)[layout.take])
            actual = paged_attention(q.flatten(0, 1)[layout.take], layout, layer)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q.float().transpose(1, 2),
                torch.cat((k, keys[:, :, layer].repeat(2, 1, 1, 1)), 1).float().transpose(1, 2),
                torch.cat((v, values[:, :, layer].repeat(2, 1, 1, 1)), 1).float().transpose(1, 2),
                attn_mask=valid[:, None, None, :],
            ).transpose(1, 2)
            torch.testing.assert_close(
                actual[layout.restore][mask].float(), expected[mask], atol=0.015, rtol=0.015
            )

    @requires_fa3
    @torch.inference_mode()
    def test_packed_modernbert_matches_padded_attention(self):
        # Exercise the external fallback on builds without windowed PyTorch varlen.
        with (
            patch("irodori_tts.kernels.fa2.modernbert", return_value=None),
            patch("irodori_tts.kernels.fa3._varlen_func", wraps=fa3._varlen_func) as attend,
        ):
            self._check_modernbert(paged=True)
        calls = {call.args[0].shape[0]: call.args for call in attend.call_args_list}
        # Short batches pay for at most one extra sequence.
        short_offsets = calls[12 * 64][3]
        self.assertLessEqual(short_offsets.numel() - 1, 12 + 1)
        # Padding in a mixed batch must not create a longer sequence than the text.
        _, _, _, offsets, _, max_q, max_k = calls[8 * 512]
        self.assertLessEqual(int(offsets.diff().max()), 512)
        self.assertEqual((max_q, max_k), (512, 512))

    @requires_graphs
    @torch.inference_mode()
    def test_blackwell_prefix_and_window_attention(self):
        device = torch.device("cuda")
        if torch.cuda.get_device_capability()[0] not in (10, 11, 12):
            self.skipTest("requires Blackwell")
        with patch.object(fa4, "load", return_value=None):
            self._check_modernbert(paged=True)
        if fa4.usable(device, torch.bfloat16):
            with (
                patch("irodori_tts.kernels.f16_dispatcher._cute", return_value=None),
                patch.object(torch.backends.cuda, "flash_sdp_enabled", return_value=False),
            ):
                self._check_modernbert(paged=True)
        q, k, v = torch.randn(3, 3, 64, 2, 64, device=device, dtype=torch.bfloat16)
        mask = torch.arange(64, device=device) < torch.tensor([64, 21, 0], device=device)[:, None]
        actual = attention.prefix_key_mask_attention(q, k, v, mask)
        expected = attention.masked_sdpa(q.float(), k.float(), v.float(), mask[:, None, None, :])
        torch.testing.assert_close(actual[mask].float(), expected[mask], atol=0.015, rtol=0.015)
        self.assertTrue((actual[~mask] == 0).all())

    @requires_graphs
    @unittest.skipUnless(torch.backends.cuda.is_flash_attention_available(), "requires FA2")
    @torch.inference_mode()
    def test_torch_modernbert_observes_short_and_sliding_windows(self):
        self._check_modernbert(paged=False)

    @requires_graphs
    @torch.inference_mode()
    def test_dense_modernbert(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._check_modernbert(paged=False, dense=True, dtype=dtype)

    def _check_modernbert(self, *, paged, dense=False, dtype=torch.bfloat16):
        from transformers import ModernBertConfig, ModernBertModel

        cfg = ModernBertConfig(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=160,
            num_attention_heads=2,
            num_hidden_layers=2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            cls_token_id=1,
            sep_token_id=2,
            sliding_window=8,
        )
        model = ModernBertModel(cfg).eval().cuda().to(dtype)
        for width, lengths in (
            (8, [8, 8, 3]),
            (32, [31, 12, 3]),
            (64, [64] + [32] * 11),
            (512, [512] + [32] * 7),
        ):
            tokens = torch.randint(1, 64, (len(lengths), width), device="cuda")
            valid = (
                torch.arange(width, device="cuda") < torch.tensor(lengths, device="cuda")[:, None]
            )
            actual = _modernbert(model, tokens, valid, paged=paged, dense=dense)
            expected = model(input_ids=tokens, attention_mask=valid).last_hidden_state
            torch.testing.assert_close(actual[valid], expected[valid], atol=0.04, rtol=0.02)
            self.assertEqual(int(actual[~valid].count_nonzero()), 0)

    @requires_graphs
    @unittest.skipUnless(torch.backends.cuda.is_flash_attention_available(), "requires FA2")
    @torch.inference_mode()
    def test_torch_packed_kv_keeps_cfg_masks_and_distinct_tag_rows(self):
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        lengths = torch.tensor([160, 273, 160, 273, 160], device="cuda")
        mask = torch.arange(288, device="cuda") < lengths[:, None]
        context = torch.rand(5, 192, device="cuda") > 0.5
        context[2] = False
        valid = torch.cat((mask, context), 1)
        tokens = 1088
        layout = _PackedFrames(mask, valid, tokens, 2, tag_rows=1)
        q, k, v, _ = torch.randn(1, tokens, 4, 3, 64, **opts).unbind(2)
        keys, values = torch.randn(2, 3, 192, 2, 3, 64, **opts)
        rows = [0, 1, 0, 1, 2]
        for layer in range(2):
            key, value = keys[:, :, layer], values[:, :, layer]
            actual = layout.attend(q, k, v, key, value)
            start = 0
            for i, length in enumerate(lengths.tolist()):
                stop = start + length
                query = q[0, start:stop].float().transpose(0, 1)
                joint = [
                    torch.cat((frames[0, start:stop], state[rows[i], context[i]]))
                    .float()
                    .transpose(0, 1)
                    for frames, state in ((k, key), (v, value))
                ]
                expected = torch.nn.functional.scaled_dot_product_attention(query, *joint)
                torch.testing.assert_close(
                    actual[start:stop].float(), expected.transpose(0, 1), atol=0.015, rtol=0.015
                )
                start = stop

    @requires_graphs
    @torch.inference_mode()
    def test_packed_gates_round_the_activation_before_multiplication(self):
        from irodori_tts.kernels.triton.shared.norm import gated_product

        left, right = torch.randn(1, 73, 7360, device="cuda", dtype=torch.bfloat16).chunk(2, -1)
        for silu, activation in ((False, torch.sigmoid), (True, torch.nn.functional.silu)):
            expected = activation(left) * right
            actual = gated_product(left, right, silu=silu)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @requires_graphs
    @torch.inference_mode()
    def test_bf16_graph_norms_with_partial_rotary_heads(self):
        from irodori_tts.kernels.triton.shared.norm import modulated_rms, norm_rope

        attn = JointAttention(tiny_config(model_dim=192, num_heads=3)).cuda().bfloat16()
        x = torch.randn(2, 11, 192, device="cuda", dtype=torch.bfloat16)
        shift, scale = torch.randn_like(x[0, :2])
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        expected = (h * (1 + scale) + shift).to(x.dtype)
        torch.testing.assert_close(modulated_rms(x, shift, scale, 1e-6), expected)
        positions = torch.arange(22, device=x.device).view(2, 11)
        angle = positions[..., None] * 10000.0 ** (-torch.arange(0, 64, 2, device=x.device) / 64)
        q, k = attn.wq(x), attn.wk(x)
        expected_q = half_rotary(attn.q_norm(q.view(2, 11, 3, 64)), positions)
        expected_k = half_rotary(attn.k_norm(k.view(2, 11, 3, 64)), positions)
        norm_rope(q, k, attn, angle.cos(), angle.sin())
        torch.testing.assert_close(q, expected_q.flatten(-2), atol=0.016, rtol=0.016)
        torch.testing.assert_close(k, expected_k.flatten(-2), atol=0.016, rtol=0.016)
        update = torch.randn_like(x)
        gate = torch.randn_like(shift)
        residual = x + update * gate
        expected = modulated_rms(residual, shift, scale, 1e-6)
        actual = modulated_rms(x, shift, scale, 1e-6, update, gate)
        torch.testing.assert_close(x, residual, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected)

    @requires_graphs
    @torch.inference_mode()
    def test_graph_replay_refreshes_conditions_masks_schedule_and_rotary_tables(self):
        for flow in ("rf_velocity", "meanflow"):
            model = TextToLatentRFDiT(tiny_config(flow_parameterization=flow)).cuda().eval()
            make_nonzero(model)
            graphs = VelocityGraphs(model)
            first, short, long = (batch(device="cuda") for _ in range(3))
            short["text_ids"] = short["text_ids"][:, :3]
            short["text_mask"] = short["text_mask"][:, :3]
            # A longer reference replaces the speaker encoder's rotary table.
            long["ref_latent"] = long["ref_latent"].repeat(1, 6, 1)
            long["ref_mask"] = long["ref_mask"].repeat(1, 6)
            cases = [(first, 19, 5), (short, 9, 4), (long, 35, 6), (first, 19, 5)]
            outputs = []
            for inputs, frames, steps in cases:
                with self.subTest(flow=flow, frames=frames):
                    args = {"num_steps": steps, "seed": [1, 2], "max_clip_frames": 64}
                    lengths = [frames, frames - 2]
                    expected = generate_latents(model, inputs, lengths, **args)
                    conditions, _ = graphs.encode(
                        inputs, has_reference=True, has_voice=True, has_style=True
                    )
                    actual = generate_latents(
                        model,
                        inputs,
                        lengths,
                        **args,
                        conditions=conditions,
                        velocity_graphs=graphs,
                        rf_options={"rf_cuda_graph": True},
                    )
                    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
                    outputs.append(actual)
            self.assertEqual(len(graphs.encoders), 2)
            torch.testing.assert_close(outputs[-1], outputs[0], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.hip is None, "requires CUDA")
    @torch.inference_mode()
    def test_cuda_graph_matches_eager_with_changing_guidance(self):
        model = TextToLatentRFDiT(tiny_config()).cuda().eval()
        make_nonzero(model)
        inputs = batch(device="cuda")
        cond = model.encode_conditions(inputs)
        stripped_mask = inputs["text_mask"].clone()
        stripped_mask[0] = False
        stripped_mask[1, -2:] = False
        args = {
            "conditions": cond,
            "latent_mask": torch.ones(2, 5, device="cuda", dtype=torch.bool),
            "initial_noise": torch.randn(2, 5, model.cfg.latent_dim, device="cuda"),
            "untagged_text": (model.encode_text(inputs["text_ids"], stripped_mask), stripped_mask),
            "num_steps": 32,
            "speaker_kv_scale": 1.25,
            "speaker_kv_min_t": 0.8,
        }
        for mode in ("independent", "alternating"):
            with self.subTest(mode=mode):
                expected = sample_euler_rf_cfg(model, **args, cfg_guidance_mode=mode)
                actual = sample_euler_rf_cfg(
                    model, **args, cfg_guidance_mode=mode, rf_cuda_graph=True
                )
                torch.testing.assert_close(actual, expected)

    @requires_graphs
    @torch.inference_mode()
    def test_guidance_replay_without_eager_context_projections(self):
        model = TextToLatentRFDiT(tiny_config()).cuda().eval()
        make_nonzero(model)
        inputs = batch(device="cuda")
        cond = model.encode_conditions(inputs)
        plain_mask = inputs["text_mask"].clone()
        plain_mask[0] = False
        plain_mask[1, -2:] = False
        mask = torch.ones(2, 5, device="cuda", dtype=torch.bool)
        args = {
            "initial_noise": torch.randn(2, 5, model.cfg.latent_dim, device="cuda"),
            "untagged_text": (model.encode_text(inputs["text_ids"], plain_mask), plain_mask),
            "num_steps": 8,
            "speaker_kv_min_t": 0.7,
        }
        graphs = VelocityGraphs(model)
        for mode, scale, layers in (
            ("alternating", None, None),
            ("independent", 1.25, 1),
            ("alternating", 1.25, None),
            ("alternating", 0.75, 0),
        ):
            with self.subTest(mode=mode, scale=scale, layers=layers):
                args.update(
                    cfg_guidance_mode=mode, speaker_kv_scale=scale, speaker_kv_max_layers=layers
                )
                expected = sample_euler_rf_cfg(model, cond, mask, **args)
                # Packed MXFP8 models have no dense context weights for model.project_context.
                with patch.object(model, "project_context", side_effect=AssertionError):
                    actual = sample_euler_rf_cfg(
                        model, cond, mask, **args, velocity_graphs=graphs, rf_cuda_graph=True
                    )
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    def test_tag_branch_is_needed_only_when_tags_are_guided_differently_from_text(self):
        for changes, expected in (
            ({}, True),  # defaults: tag scale 5, text scale 3
            ({"scale_tag": 3.0, "min_t_tag": 0.5}, False),
            ({"scale_tag": 3.0}, True),  # same scale, but the tag interval starts later
            ({"scale_tag": 3.0, "min_t": 0.7}, False),
            ({"scale_text": 0.0, "scale_tag": 0.0}, False),
            ({"scale_text": -1.0, "scale_tag": 0.0}, False),  # a negative text scale is off
            ({"scale_text": 0.0}, True),
        ):
            with self.subTest(changes=changes):
                guidance = CfgGuidance(**changes)
                self.assertEqual(guidance.needs_tag_branch, expected)
                cfg = TrainConfig(
                    meanflow_cfg_text_scale=guidance.scale_text,
                    meanflow_cfg_tag_scale=guidance.scale_tag,
                    meanflow_cfg_min_t=guidance.min_t,
                    meanflow_cfg_min_t_tag=guidance.min_t_tag,
                )
                self.assertEqual(cfg.meanflow_guidance, guidance)
                self.assertEqual(cfg.meanflow_needs_untagged_text, expected)

    @torch.inference_mode()
    def test_tag_guidance_velocity_and_branch_counts(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = batch()
        cond = model.encode_conditions(b)
        stripped_mask = b["text_mask"].clone()
        stripped_mask[:, -2:] = False
        stripped = model.encode_text(b["text_ids"], stripped_mask)
        noise = torch.randn(2, 4, 4)
        t = torch.full((2,), 0.999)
        mask = torch.ones(2, 4, dtype=torch.bool)
        full, plain, null = (
            model.velocity(noise, t, c, mask)
            for c in (
                cond,
                replace(cond, text=stripped, text_mask=stripped_mask),
                cond.drop("text"),
            )
        )
        for mode in ("independent", "alternating"):
            for text, tag, branches in (
                (2, 5, 3),
                (3, 1, 3),
                (2, 0, 3),
                (0, 4, 2),
                (3, 3, 2),
                (0, 0, 1),
            ):
                with (
                    self.subTest(mode=mode, text=text, tag=tag),
                    patch.object(
                        model,
                        "velocity",
                        wraps=model.velocity,
                    ) as forward,
                ):
                    result = sample_euler_rf_cfg(
                        model,
                        initial_noise=noise,
                        latent_mask=mask,
                        conditions=cond,
                        untagged_text=(stripped, stripped_mask),
                        num_steps=1,
                        cfg_guidance_mode=mode,
                        guidance=CfgGuidance(
                            scale_text=text,
                            scale_tag=tag,
                            scale_speaker=0,
                            scale_voice=0,
                            scale_style=0,
                        ),
                    )
                    expected = noise - t[0] * (full + text * (plain - null) + tag * (full - plain))
                    torch.testing.assert_close(result, expected)
                    self.assertEqual(
                        sum(call.args[0].shape[0] for call in forward.call_args_list),
                        2 * branches,
                    )

    @torch.inference_mode()
    def test_tag_branch_is_evaluated_for_tagged_rows_only(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = batch()
        c = model.encode_conditions(b)
        noise = torch.randn(2, 4, 4)
        mask = torch.ones(2, 4, dtype=torch.bool)
        plain_mask = b["text_mask"].clone()
        plain_mask[0] = False
        plain_mask[1, -2:] = False
        plain = model.encode_text(b["text_ids"], plain_mask)
        t = torch.full((2,), 0.999)
        full = model.velocity(noise, t, c, mask)
        null = model.velocity(noise, t, c.drop("text"), mask)
        dropped = model.velocity(noise, t, replace(c, text=plain, text_mask=plain_mask), mask)
        velocity = full + 3 * (full - null)
        velocity[1] += 2 * (full[1] - dropped[1])
        for mode, sizes in (("independent", [5]), ("alternating", [2, 2, 1])):
            for cache in (False, True):
                with (
                    self.subTest(mode=mode, cache=cache),
                    patch.object(
                        model,
                        "velocity",
                        wraps=model.velocity,
                    ) as forward,
                ):
                    actual = sample_euler_rf_cfg(
                        model,
                        conditions=c,
                        initial_noise=noise,
                        latent_mask=mask,
                        num_steps=1,
                        untagged_text=(plain, plain_mask),
                        cfg_guidance_mode=mode,
                        use_context_kv_cache=cache,
                        guidance=CfgGuidance(
                            scale_tag=5, scale_speaker=0, scale_style=0, scale_voice=0
                        ),
                    )
                    self.assertEqual(
                        [call.args[0].shape[0] for call in forward.call_args_list], sizes
                    )
                    torch.testing.assert_close(actual, noise - t[0] * velocity)

    @torch.inference_mode()
    def test_per_condition_cfg_intervals(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = batch()
        c = model.encode_conditions(b)
        self.assertTrue(bool(c.voice_mask.any()) and bool(c.style_mask.any()))
        plain_mask = b["text_mask"].clone()
        plain_mask[:, -2:] = False
        plain = model.encode_text(b["text_ids"], plain_mask)
        noise = torch.randn(2, 4, 4)
        mask = torch.ones(2, 4, dtype=torch.bool)
        steps = 5  # t = 0.999, 0.799, 0.599, 0.400, 0.200
        schedule = (1.0 - torch.linspace(0.0, 1.0, steps + 1)) * 0.999
        text, voice, style, tag = 2.0, 4.0, 3.0, 6.0
        dropped = {
            "text": c.drop("text"),
            "voice": c.drop("voice"),
            "style": c.drop("style"),
            "tag": replace(c, text=plain, text_mask=plain_mask),
        }

        def velocity(x, tt, name=None):
            return model.velocity(x, tt, c if name is None else dropped[name], mask)

        # Text guides words from t=0.5; voice, style and tags only from t=0.7. The
        # default tag scale is 5.
        for tag_scale, sizes in (
            (tag, [10, 10, 6, 2, 2]),
            (DEFAULT_TAG_SCALE, [10, 10, 6, 2, 2]),
            (text, [8, 8, 6, 2, 2]),
        ):
            expected = noise.clone()
            for i in range(steps):
                t_value = float(schedule[i])
                tt = torch.full((2,), schedule[i])
                full = velocity(expected, tt)
                v = full.clone()
                text_t = text if t_value >= 0.5 else 0.0
                tag_t = tag_scale if t_value >= 0.7 else 0.0
                if text_t:
                    v = v + text_t * (full - velocity(expected, tt, "text"))
                if t_value >= 0.7:
                    v = v + voice * (full - velocity(expected, tt, "voice"))
                    v = v + style * (full - velocity(expected, tt, "style"))
                if tag_t != text_t:
                    v = v + (tag_t - text_t) * (full - velocity(expected, tt, "tag"))
                expected = expected + v * (schedule[i + 1] - schedule[i])

            for cache in (False, True):
                with (
                    self.subTest(tag=tag_scale, cache=cache),
                    patch.object(
                        model,
                        "velocity",
                        wraps=model.velocity,
                    ) as forward,
                ):
                    actual = sample_euler_rf_cfg(
                        model,
                        conditions=c,
                        initial_noise=noise,
                        latent_mask=mask,
                        num_steps=steps,
                        untagged_text=(plain, plain_mask),
                        use_context_kv_cache=cache,
                        guidance=CfgGuidance(
                            scale_text=text,
                            scale_voice=voice,
                            scale_style=style,
                            scale_tag=tag_scale,
                            scale_speaker=0,
                        ),
                    )
                    # Only active branches are evaluated; between t=0.5 and 0.7 the
                    # tag-drop branch removes the tag part of text guidance.
                    self.assertEqual(
                        [call.args[0].shape[0] for call in forward.call_args_list], sizes
                    )
                    torch.testing.assert_close(actual, expected)

        # Equal intervals reproduce the former single-interval sampler.
        same = sample_euler_rf_cfg(
            model,
            conditions=c,
            initial_noise=noise,
            latent_mask=mask,
            num_steps=steps,
            guidance=CfgGuidance(
                scale_text=text,
                scale_voice=voice,
                scale_style=style,
                scale_speaker=0,
                min_t_voice=0.5,
                min_t_style=0.5,
            ),
        )
        reference = noise.clone()
        for i in range(steps):
            tt = torch.full((2,), schedule[i])
            full = velocity(reference, tt)
            v = full.clone()
            if float(schedule[i]) >= 0.5:
                for name, scale in (("text", text), ("voice", voice), ("style", style)):
                    v = v + scale * (full - velocity(reference, tt, name))
            reference = reference + v * (schedule[i + 1] - schedule[i])
        torch.testing.assert_close(same, reference)

    @torch.inference_mode()
    def test_alternating_cfg_takes_turns_among_active_conditions(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = batch()
        c = model.encode_conditions(b)
        noise = torch.randn(2, 4, 4)
        mask = torch.ones(2, 4, dtype=torch.bool)
        steps = 10  # step 3 (t=0.699) is style's turn by index but only text guides.
        schedule = (1.0 - torch.linspace(0.0, 1.0, steps + 1)) * 0.999
        scales, starts = {"text": 2.0, "style": 3.0}, {"text": 0.5, "style": 0.7}
        expected = noise.clone()
        for i in range(steps):
            tt = torch.full((2,), schedule[i])
            v = model.velocity(expected, tt, c, mask)
            turns = [name for name in scales if float(schedule[i]) >= starts[name]]
            if turns:
                name = turns[i % len(turns)]
                dropped = model.velocity(expected, tt, c.drop(name), mask)
                v = v + scales[name] * (v - dropped)
            expected = expected + v * (schedule[i + 1] - schedule[i])
        actual = sample_euler_rf_cfg(
            model,
            conditions=c,
            initial_noise=noise,
            latent_mask=mask,
            num_steps=steps,
            cfg_guidance_mode="alternating",
            guidance=CfgGuidance(
                scale_text=scales["text"],
                scale_style=scales["style"],
                scale_voice=0,
                scale_speaker=0,
            ),
        )
        torch.testing.assert_close(actual, expected)

    def test_noise_as_unconditional_speaker_keeps_the_reference_mask(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        for mode in ("independent", "alternating"):
            for has_reference in (False, True):
                with self.subTest(mode=mode, has_reference=has_reference):
                    b = batch()
                    b["ref_mask"].zero_()
                    if has_reference:
                        b["ref_mask"][1, :1] = True
                    with patch.object(
                        model,
                        "velocity",
                        wraps=model.velocity,
                    ) as forward:
                        generate_latents(
                            model,
                            b,
                            4,
                            max_prefix_frames=7,
                            num_steps=1,
                            speaker_uncond_mode="noise",
                            guidance=CfgGuidance(
                                scale_speaker=3, scale_text=0, scale_voice=0, scale_style=0
                            ),
                            rf_options={"cfg_guidance_mode": mode},
                        )
                    # Independent CFG packs both branches into one forward.
                    masks = torch.cat([c.args[2].speaker_mask for c in forward.call_args_list])
                    states = torch.cat([c.args[2].speaker for c in forward.call_args_list])
                    if not has_reference:
                        # Without any reference there is no speaker branch to guide.
                        self.assertEqual(masks.any(1).tolist(), [False, False])
                        continue
                    mask, unconditional_mask = masks.chunk(2)
                    conditional, unconditional = states.chunk(2)
                    self.assertEqual(mask.any(1).tolist(), [False, True])
                    self.assertTrue(torch.equal(unconditional_mask, mask))
                    self.assertFalse(torch.equal(conditional[mask], unconditional[mask]))


class GenerationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_history_is_encoded_once_and_the_target_starts_after_it(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = {k: v[:1] for k, v in batch().items()}
        c = model.encode_conditions(b)
        self.assertEqual(int(c.target_start[0]), 9)
        starts = []
        lengths = []
        original = model.encode_prefix

        def observe(x, mask):
            result = original(x, mask)
            _, patch_mask, p, start = result
            starts.append(int(p[0, 0]))
            lengths.append(int(patch_mask.sum()))
            self.assertEqual(int(start[0]), 7)
            return result

        model.encode_prefix = observe
        progress = []
        z = generate_latents(
            model,
            b,
            26,
            max_prefix_frames=7,
            num_steps=2,
            guidance=CfgGuidance(scale_voice=1),
            step_callback=lambda done, total: progress.append((done, total)),
        )
        self.assertEqual(z.shape, (1, 26, 4))
        self.assertTrue(torch.isfinite(z).all())
        # One pass: the history is encoded once and the target is not split.
        self.assertEqual(lengths, [2])
        self.assertEqual(starts, [0])
        self.assertEqual(progress, [(0, 2), (1, 2), (2, 2)])

    def test_generation_applies_the_condition_drop_masks_of_the_batch(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = batch()
        full = generate_latents(model, b, 12, num_steps=2)
        dropped = {
            **b,
            "speaker_drop": torch.tensor([True, False]),
            "voice_drop": torch.tensor([False, True]),
            "style_drop": torch.tensor([True, True]),
            "text_drop": torch.tensor([False, False]),
        }
        with patch.object(
            generation, "sample_euler_rf_cfg", wraps=generation.sample_euler_rf_cfg
        ) as sampler:
            result = generate_latents(model, dropped, 12, num_steps=2)
        conditions = sampler.call_args.args[1]
        self.assertEqual(conditions.speaker_mask.any(1).tolist(), [False, True])
        self.assertEqual(conditions.voice_mask.any(1).tolist(), [True, False])
        self.assertEqual(conditions.style_mask.any(1).tolist(), [False, False])
        self.assertEqual(conditions.text_mask.all(1).tolist(), [True, True])
        self.assertFalse(torch.equal(result, full))
        # A batch without drop masks, as inference builds it, is generated as before.
        torch.testing.assert_close(
            generate_latents(model, b, 12, num_steps=2), full, rtol=0, atol=0
        )
        # A row whose text is dropped does not get it back through the tag branch: its
        # transcript without tags has no influence, while the other row's still has.
        guidance = CfgGuidance(scale_tag=7, min_t_tag=0, min_t=0)
        tagged = {
            **b,
            "untagged_ids": torch.randint(1, 30, (2, 5)),
            "untagged_mask": torch.ones(2, 5, dtype=torch.bool),
            "text_drop": torch.tensor([True, False]),
        }
        with patch.object(
            generation, "sample_euler_rf_cfg", wraps=generation.sample_euler_rf_cfg
        ) as sampler:
            result = generate_latents(model, tagged, 12, num_steps=2, guidance=guidance)
        self.assertEqual(sampler.call_args.args[1].text_mask.any(1).tolist(), [False, True])
        self.assertEqual(
            sampler.call_args.kwargs["untagged_text"][1].any(1).tolist(), [False, True]
        )
        for row, changes_row in ((0, False), (1, True)):
            other = {**tagged, "untagged_ids": tagged["untagged_ids"].clone()}
            other["untagged_ids"][row] = (other["untagged_ids"][row] + 1) % 30
            changed = generate_latents(model, other, 12, num_steps=2, guidance=guidance)
            self.assertEqual(torch.equal(changed, result), not changes_row)
            self.assertTrue(torch.equal(changed[1 - row], result[1 - row]))

    def test_history_shares_the_clip_budget_with_the_target(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        b = batch()  # Only the first row has an external prefix.
        b["prefix_latent"] = torch.randn(2, 3000, 4)
        b["prefix_mask"] = torch.zeros(2, 3000, dtype=torch.bool)
        b["prefix_mask"][0] = True
        b["target_start"][0] = 3750
        with patch.object(model, "encode_prefix", wraps=model.encode_prefix) as encode:
            result = generate_latents(model, b, [300, 1500], num_steps=1)
        self.assertEqual(result.shape, (2, 1500, 4))
        self.assertTrue((result[0, 300:] == 0).all())
        (call,) = encode.call_args_list
        raw, mask = call.args
        # 1500 frames of clip budget leave 1200 for the history of a 300-frame target.
        torch.testing.assert_close(raw[0, mask[0]], b["prefix_latent"][0, -1200:])
        self.assertEqual(mask[1].sum().item(), 0)
        with patch.object(model, "encode_prefix", wraps=model.encode_prefix) as encode:
            generate_latents(model, b, [300, 300], max_prefix_frames=500, num_steps=1)
        self.assertEqual(encode.call_args.args[1][0].sum().item(), 500)
        with self.assertRaisesRegex(ValueError, "one-pass limit"):
            generate_latents(model, b, [300, 1501], num_steps=1)

    def test_target_can_use_the_entire_clip_budget(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        b = {k: v[:1] for k, v in batch().items()}
        with patch.object(model, "encode_prefix", wraps=model.encode_prefix) as encode:
            result = generate_latents(model, b, 12, max_clip_frames=12, num_steps=1)
        self.assertEqual(result.shape, (1, 12, 4))
        self.assertEqual(encode.call_args.args[1].sum().item(), 0)
        with self.assertRaisesRegex(ValueError, "one-pass limit"):
            generate_latents(model, b, 13, max_clip_frames=12, num_steps=1)

    def test_step_callback_and_cancellation(self):
        for flow in ("rf_velocity", "meanflow"):
            with self.subTest(flow=flow):
                model = TextToLatentRFDiT(tiny_config(flow_parameterization=flow)).eval()
                make_nonzero(model)
                b = batch()
                args = {"max_prefix_frames": 7, "num_steps": 6, "seed": [7, 11]}
                expected = generate_latents(model, b, [25, 17], **args)
                progress = []
                actual = generate_latents(
                    model,
                    b,
                    [25, 17],
                    **args,
                    step_callback=lambda done, total, progress=progress: progress.append(
                        (done, total)
                    ),
                )
                self.assertEqual(progress, [(i, 6) for i in range(7)])
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

                progress.clear()

                def cancel(done, total, progress=progress):
                    progress.append((done, total))
                    if done == 3:
                        raise RuntimeError("sampling canceled")

                with self.assertRaisesRegex(RuntimeError, "sampling canceled"):
                    generate_latents(model, b, [25, 17], **args, step_callback=cancel)
                self.assertEqual(progress, [(i, 6) for i in range(4)])

    def test_batched_rows_and_sampler_options_match_individual_requests(self):
        for flow in ("rf_velocity", "meanflow"):
            model = TextToLatentRFDiT(tiny_config(flow_parameterization=flow)).eval()
            make_nonzero(model)
            b = batch()
            options = {
                "cfg_guidance_mode": "alternating",
                "t_schedule_mode": "sway",
                "sway_coeff": -0.5,
                "speaker_kv_scale": 1.3,
                "speaker_kv_min_t": 0.6,
                "speaker_kv_max_layers": 1,
                "truncation_factor": 0.9,
                "rescale_k": 1.1,
                "rescale_sigma": 1.0,
            }
            args = {
                "max_prefix_frames": 7,
                "num_steps": 3,
                "rf_options": options,
            }
            actual = generate_latents(model, b, [25, 17], seed=[7, 11], **args)
            for i, (n, seed) in enumerate(((25, 7), (17, 11))):
                single = {k: v[i : i + 1] for k, v in b.items()}
                expected = generate_latents(model, single, n, seed=seed, **args)
                torch.testing.assert_close(actual[i : i + 1, :n], expected, rtol=2e-5, atol=2e-5)
            self.assertEqual(int(torch.count_nonzero(actual[1, 17:])), 0)

    def test_noise_as_unconditional_speaker_supports_several_rows(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        result = generate_latents(
            model,
            batch(),
            25,
            max_prefix_frames=7,
            num_steps=2,
            speaker_uncond_mode="noise",
        )
        self.assertEqual(result.shape, (2, 25, 4))
        self.assertTrue(torch.isfinite(result).all())
        upper_case = generate_latents(
            model,
            batch(),
            25,
            max_prefix_frames=7,
            num_steps=2,
            speaker_uncond_mode=" NOISE ",
        )
        self.assertTrue(torch.isfinite(upper_case).all())
