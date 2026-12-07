"""The model's forward pass: how conditions and preceding audio are encoded and attended to."""

import copy
import unittest

import torch

from irodori_tts.encoders import LatentEncoder
from irodori_tts.layers import patch_sequence_with_mask
from irodori_tts.model import TextToLatentRFDiT
from tests.support import batch, make_nonzero, tiny_config, tiny_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_history_encoder_is_bidirectional_and_never_sees_the_target(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        b = batch()
        make_nonzero(model)
        c = model.encode_conditions(b)
        changed = copy.deepcopy(b)
        changed["prefix_latent"][:, 5:] += 10
        cc = model.encode_conditions(changed)
        self.assertFalse(torch.allclose(c.prefix[0, :1], cc.prefix[0, :1]))
        # Target clean audio is never fed to the prefix encoder.
        changed = copy.deepcopy(b)
        changed["latent"] += 100
        cc = model.encode_conditions(changed)
        torch.testing.assert_close(c.prefix, cc.prefix, rtol=0, atol=0)
        # Changing padded prefix values must not affect any target output.
        changed = copy.deepcopy(b)
        changed["prefix_latent"][1] += 20
        cc = model.encode_conditions(changed)
        args = (b["latent"], torch.ones(2) * 0.5)
        y = model.velocity(*args, c, b["latent_mask"])
        yy = model.velocity(*args, cc, b["latent_mask"])
        torch.testing.assert_close(y[1], yy[1])

    def test_dropped_voice_caption_has_no_effect_with_or_without_context_cache(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = batch()
        c = model.encode_conditions(b).drop("voice")
        changed = copy.deepcopy(b)
        changed["voice_ids"][:] = 2
        cc = model.encode_conditions(changed).drop("voice")
        torch.testing.assert_close(c.style, cc.style)
        t = torch.ones(2) * 0.4
        y = model.velocity(b["latent"], t, c, b["latent_mask"])
        yy = model.velocity(b["latent"], t, cc, b["latent_mask"])
        torch.testing.assert_close(y, yy)
        context_kv = model.project_context(c)
        torch.testing.assert_close(
            y, model.velocity(b["latent"], t, c, b["latent_mask"], context_kv=context_kv)
        )
        for name in ("text", "speaker", "style"):
            c = c.drop(name)
        self.assertTrue(torch.isfinite(model.velocity(b["latent"], t, c, b["latent_mask"])).all())

    def test_dropped_caption_gives_its_projections_no_gradient(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(model)
        b = batch()
        for dropped, active in (("voice", "style"), ("style", "voice")):
            model.zero_grad()
            c = model.encode_conditions(b).drop(dropped)
            y = model.velocity(b["latent"], torch.full((2,), 0.5), c, b["latent_mask"])
            y.square().mean().backward()
            for block in model.blocks:
                for projection in ("wk_", "wv_"):
                    masked_grad = getattr(block.attention, projection + dropped).weight.grad
                    active_grad = getattr(block.attention, projection + active).weight.grad
                    self.assertEqual(masked_grad.abs().max().item(), 0)
                    self.assertGreater(active_grad.abs().max().item(), 0)

    def test_partial_patches_keep_history_and_reference_frames(self):
        values = torch.arange(36, dtype=torch.float32).reshape(1, 9, 4)
        for length in (0, 1, 3, 4, 5, 7, 8, 9):
            with self.subTest(length=length):
                mask = torch.arange(9)[None] < length
                patched, valid = patch_sequence_with_mask(values, mask, 4)
                self.assertEqual(int(valid.sum()), (length + 3) // 4)
                flat = patched.reshape(1, -1, 4)
                torch.testing.assert_close(flat[:, :length], values[:, :length], rtol=0, atol=0)
                self.assertEqual(int(torch.count_nonzero(flat[:, length:])), 0)

        model = TextToLatentRFDiT(tiny_config()).eval()
        self.assertIsInstance(model.prefix_encoder, LatentEncoder)
        b = batch()
        b["prefix_mask"][:] = False
        b["prefix_mask"][0, :5] = True
        b["ref_mask"][:] = False
        b["ref_mask"][0, :5] = True
        c = model.encode_conditions(b)
        self.assertEqual(c.prefix_mask.sum(1).tolist(), [2, 0])
        self.assertEqual(c.speaker_mask.sum(1).tolist(), [3, 0])  # plus the mean token
        changed = copy.deepcopy(b)
        for key, mask in (("prefix_latent", b["prefix_mask"]), ("ref_latent", b["ref_mask"])):
            changed[key][~mask] = 1000
        cc = model.encode_conditions(changed)
        torch.testing.assert_close(c.prefix, cc.prefix, rtol=0, atol=0)
        torch.testing.assert_close(c.speaker, cc.speaker, rtol=0, atol=0)
        changed = copy.deepcopy(b)
        changed["prefix_latent"][0, 4] += 5
        changed["ref_latent"][0, 4] += 5
        cc = model.encode_conditions(changed)
        self.assertFalse(torch.allclose(c.prefix[0], cc.prefix[0]))
        self.assertFalse(torch.allclose(c.speaker[0], cc.speaker[0]))

    def test_history_patches_have_clip_local_positions_and_gradients(self):
        model = TextToLatentRFDiT(tiny_config())
        lengths = torch.tensor([3000, 2999, 3, 0])
        mask = torch.arange(3000)[None] < lengths[:, None]
        raw = torch.randn(4, 3000, 4, requires_grad=True)
        state, pm, positions, target_start = model.encode_prefix(raw, mask)
        self.assertEqual(state.shape, (4, 750, model.cfg.prefix_dim))
        self.assertEqual(pm.sum(1).tolist(), [750, 750, 1, 0])
        # Positions are local to the clip: the history starts at 0 whatever the
        # elapsed time, and padding must not round the 2999-frame start up to 3000.
        torch.testing.assert_close(target_start, lengths)
        self.assertEqual(positions[0, :3].tolist(), [0, 4, 8])
        self.assertEqual(int(target_start[1]), 2999)
        self.assertTrue(torch.isfinite(state).all())
        state[:, :, 0].sum().backward()
        self.assertGreater(float(raw.grad[0, -1].abs().sum()), 0)
        self.assertGreater(float(raw.grad[1, 2998].abs().sum()), 0)
        self.assertEqual(int(torch.count_nonzero(raw.grad[~mask])), 0)
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.prefix_encoder.parameters()
            )
        )

    def test_forward_with_encoded_conditions_is_the_velocity_alone(self):
        model = tiny_model(use_duration_predictor=True).eval()
        b = batch()
        c = model.encode_conditions(b)
        t = torch.full((2,), 0.5)
        with torch.no_grad():
            torch.testing.assert_close(
                model(conditions=c, x_t=b["latent"], t=t, latent_mask=b["latent_mask"]),
                model.velocity(b["latent"], t, c, b["latent_mask"]),
                rtol=0,
                atol=0,
            )
        for flag in ("duration_only", "return_duration"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "velocity alone"):
                model(batch=b, conditions=c, **{flag: True})
        with self.assertRaisesRegex(ValueError, "batch or conditions is required"):
            model()

    def test_registration_order_and_copied_initial_values(self):
        # Optimizer state is positional, so the order in which a model registers its
        # modules and parameters is part of the checkpoint format.
        model = tiny_model(use_duration_predictor=True)
        self.assertEqual(
            [name for name, _ in model.named_children()],
            [
                "pretrained_text_backbone",
                "text_encoder",
                "caption_encoder",
                "caption_norm",
                "speaker_encoder",
                "text_norm",
                "speaker_norm",
                "duration_predictor",
                "cond_module",
                "in_proj",
                "blocks",
                "out_norm",
                "out_proj",
                "pretrained_caption_backbone",
                "style_encoder",
                "style_norm",
                "prefix_encoder",
                "prefix_norm",
            ],
        )
        for block in model.blocks:
            self.assertEqual(
                [name for name, _ in block.named_children()],
                ["attention", "mlp", "attention_adaln", "mlp_adaln", "dropout"],
            )
            attention = block.attention
            self.assertEqual(
                [name.removesuffix(".weight") for name, _ in attention.named_parameters()],
                [
                    "wq",
                    "wk",
                    "wv",
                    "wk_text",
                    "wv_text",
                    "wk_speaker",
                    "wv_speaker",
                    "gate",
                    "wo",
                    "q_norm",
                    "k_norm",
                    "wk_voice",
                    "wv_voice",
                    "wk_style",
                    "wv_style",
                    "wk_latent",
                    "wv_latent",
                ],
            )
            # Style projections start as copies of the voice ones, with their own storage.
            for kind in ("wk", "wv"):
                voice = getattr(attention, kind + "_voice").weight
                style = getattr(attention, kind + "_style").weight
                self.assertTrue(torch.equal(voice, style))
                self.assertIsNot(voice, style)
                self.assertGreater(voice.abs().max().item(), 0)
        # Each block has its own initial values.
        self.assertFalse(
            torch.equal(model.blocks[0].attention.wq.weight, model.blocks[1].attention.wq.weight)
        )
        for duplicate, original in (
            (model.style_encoder, model.caption_encoder),
            (model.style_norm, model.caption_norm),
            (model.pretrained_caption_backbone, model.pretrained_text_backbone),
        ):
            for (name, copied), (_, source) in zip(
                duplicate.state_dict().items(), original.state_dict().items(), strict=True
            ):
                self.assertTrue(torch.equal(copied, source), name)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_bf16_backward_with_gradient_checkpointing_on_cuda(self):
        model = TextToLatentRFDiT(tiny_config()).cuda()
        make_nonzero(model)
        model.gradient_checkpointing = True
        b = batch("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(
                batch=b,
                x_t=b["latent"],
                t=torch.ones(2, device="cuda") * 0.5,
                latent_mask=b["latent_mask"],
            )
            loss = y.float().square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(
            all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        )
        for name in (
            "prefix_encoder.in_proj.weight",
            "blocks.0.attention.wk_latent.weight",
            "style_encoder.projector.weight",
            "pretrained_caption_backbone.backbone.embeddings.tok_embeddings.weight",
        ):
            self.assertIsNotNone(dict(model.named_parameters())[name].grad)
