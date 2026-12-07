"""Speaker Inversion: only the embedding is trained, on the model it will be used with."""

import tempfile
import unittest
from pathlib import Path

import torch

from irodori_tts.config import TrainConfig
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.checkpoint_init import load_run_base
from irodori_tts.training.cli import RunConfig
from irodori_tts.training.condition_dropout import draw_condition_dropout
from irodori_tts.training.freezing import freeze_for_speaker_inversion
from tests.support import (
    batch,
    make_nonzero,
    save_base,
    save_v41_checkpoint,
    tiny_config,
    tiny_model,
)


class SpeakerInversionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_speaker_inversion_updates_only_the_embedding(self):
        b = batch()
        model = TextToLatentRFDiT(tiny_config())
        make_nonzero(model)
        model.enable_speaker_inversion(num_tokens=2, init_std=0.01)
        freeze_for_speaker_inversion(model)
        b = draw_condition_dropout(
            b,
            "cpu",
            TrainConfig(speaker_inversion_enabled=True, voice_probability_with_reference=1),
        )
        y = model(batch=b, x_t=b["latent"], t=torch.full((2,), 0.5), latent_mask=b["latent_mask"])
        y.square().mean().backward()
        self.assertIsNotNone(model.speaker_inversion.embedding.grad)
        self.assertTrue(torch.isfinite(model.speaker_inversion.embedding.grad).all())
        self.assertGreater(model.speaker_inversion.embedding.grad.abs().max().item(), 0)
        self.assertTrue(
            all(
                p.grad is None
                for name, p in model.named_parameters()
                if not name.startswith("speaker_inversion.")
            )
        )
        direct = {
            **b,
            "speaker_state_override": model.speaker_inversion.embedding.detach()[None],
            "speaker_mask_override": torch.ones(1, 2, dtype=torch.bool),
        }
        encoded = model.encode_conditions(direct)
        self.assertEqual(encoded.speaker.shape, (2, 2, model.cfg.speaker_dim))


class SpeakerInversionBaseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_speaker_inversion_refuses_the_v41_weights(self):
        def start(base, **model):
            run = RunConfig(
                model_cfg=tiny_config(**model),
                train_cfg=TrainConfig(speaker_inversion_enabled=True),
                init_checkpoint=str(self.root / base),
                resume=None,
                optimizer_explicit=False,
            )
            return load_run_base(run)

        save_base(self.root / "duration.pt", tiny_model(use_duration_predictor=True))
        save_v41_checkpoint(self.root / "v41.safetensors")
        # Only the embedding is saved: the v5 model made from the v4.1 weights would be lost.
        with self.assertRaisesRegex(ValueError, "Speaker Inversion needs a v5 base checkpoint"):
            start("v41.safetensors", text_special_tokens=[])
        start("duration.pt", use_duration_predictor=True)

    def test_speaker_inversion_refuses_to_add_a_duration_predictor(self):
        def start(base, **model):
            run = RunConfig(
                model_cfg=tiny_config(**model),
                train_cfg=TrainConfig(speaker_inversion_enabled=True),
                init_checkpoint=str(self.root / base),
                resume=None,
                optimizer_explicit=False,
            )
            return load_run_base(run)

        save_base(self.root / "rf.pt", tiny_model())
        save_base(self.root / "duration.pt", tiny_model(use_duration_predictor=True))
        # The predictor would be untrained and frozen, and the embedding file has no place
        # for it.
        with self.assertRaisesRegex(
            ValueError, "has no Duration Predictor.*use_duration_predictor to match the base"
        ):
            start("rf.pt", use_duration_predictor=True)
        start("rf.pt")
        start("duration.pt", use_duration_predictor=True)
        # The embedding is then trained without the predictor of the base, which it does
        # not need.
        start("duration.pt")
