"""Duration diagnostics per speaker, voice and style condition and per clip length."""

import itertools
import unittest

import torch

from irodori_tts.config import TrainConfig
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.condition_dropout import duration_condition_presence
from irodori_tts.training.duration_metrics import (
    duration_condition_group_log_suffix,
    duration_condition_group_metrics,
    duration_condition_group_totals,
    duration_condition_group_wandb_metrics,
    duration_length_bucket_metrics,
    duration_length_bucket_totals,
)
from irodori_tts.training.step import StepContext
from irodori_tts.training.validation import run_validation
from tests.support import batch as tiny_batch
from tests.support import tiny_config


class DurationMetricsTests(unittest.TestCase):
    def setUp(self):
        self.flags = torch.tensor(list(itertools.product((False, True), repeat=3)))

    def test_split_groups_cover_all_condition_combinations(self):
        speaker, voice, style = self.flags.T
        metrics = duration_condition_group_metrics(
            duration_condition_group_totals(
                duration_loss_per_sample=torch.arange(8, dtype=torch.float32),
                pred_frames=torch.arange(8, dtype=torch.float32) + 100,
                target_frames=torch.full((8,), 100),
                has_speaker=speaker,
                has_voice=voice,
                has_style=style,
            )
        )
        for i, row in enumerate(self.flags.tolist()):
            name = "_".join(
                ("" if present else "no_") + condition
                for condition, present in zip(("speaker", "voice", "style"), row, strict=True)
            )
            self.assertEqual(metrics["duration_samples_" + name], 1)
            self.assertEqual(metrics["duration_loss_" + name], i)
            self.assertEqual(metrics["duration_mae_frames_" + name], i)
        for name in ("speaker", "no_speaker", "voice", "no_voice", "style", "no_style"):
            self.assertEqual(metrics["duration_samples_" + name], 4)
        self.assertEqual(metrics["duration_loss_speaker"], 5.5)
        self.assertEqual(metrics["duration_loss_no_speaker"], 1.5)
        self.assertIn("dur_voice=", duration_condition_group_log_suffix(metrics))
        wandb = duration_condition_group_wandb_metrics("valid", metrics)
        self.assertEqual(wandb["valid/duration_samples_no_voice_style"], 2)

    def test_presence_uses_independent_dropout_and_actual_reference(self):
        batch = {
            "voice_mask": torch.ones(8, 2, dtype=torch.bool),
            "style_mask": torch.ones(8, 3, dtype=torch.bool),
            "ref_mask": torch.ones(8, 4, dtype=torch.bool),
            "speaker_drop": ~self.flags[:, 0],
            "voice_drop": ~self.flags[:, 1],
            "style_drop": ~self.flags[:, 2],
        }
        actual = duration_condition_presence(batch)
        torch.testing.assert_close(torch.stack(actual, dim=1), self.flags)
        batch["ref_mask"].zero_()
        self.assertFalse(duration_condition_presence(batch)[0].any())
        inversion = duration_condition_presence(batch, speaker_inversion=True)
        torch.testing.assert_close(inversion[0], self.flags[:, 0])

    def test_length_buckets_include_long_clips_in_global_error(self):
        target = torch.tensor([1, 100, 101, 200, 201, 400, 401, 750, 751, 1500, 1501, 3000, 3001])
        error = torch.arange(len(target), dtype=torch.float32) - 3
        metrics = duration_length_bucket_metrics(
            duration_length_bucket_totals(
                pred_frames=target + error,
                target_frames=target,
            )
        )
        self.assertEqual(metrics["duration_samples_frames_751_1500"], 2)
        self.assertEqual(metrics["duration_samples_frames_1501_3000"], 2)
        self.assertEqual(metrics["duration_samples_frames_3001_plus"], 1)
        self.assertAlmostEqual(metrics["duration_mae_frames"], error.abs().mean().item(), places=6)
        self.assertAlmostEqual(metrics["duration_bias_frames"], error.mean().item(), places=6)

    def test_short_speaker_reference_matches_model_patch_mask(self):
        inputs = tiny_batch()
        inputs["ref_latent"] = inputs["ref_latent"][:, :5]
        inputs["ref_mask"] = torch.tensor(
            [[True, True, False, False, False], [True, True, True, True, True]]
        )
        model = TextToLatentRFDiT(tiny_config(speaker_patch_size=4)).eval()
        with torch.no_grad():
            conditions = model.encode_conditions(inputs)
        present, _, _ = duration_condition_presence(inputs)
        torch.testing.assert_close(present, conditions.speaker_mask.any(1))
        self.assertEqual(present.tolist(), [True, True])

    def test_validation_reports_style_only_and_long_clips(self):
        speaker, voice, style = self.flags.T
        target = torch.tensor([50, 100, 200, 400, 750, 751, 1501, 3000])

        class Predictor(torch.nn.Module):
            cfg = tiny_config(use_duration_predictor=True)

            def forward(self, **kwargs):
                return torch.log1p(target.float()) + 0.1

        batch = {
            "text_ids": torch.ones(8, 2, dtype=torch.long),
            "text_mask": torch.ones(8, 2, dtype=torch.bool),
            "voice_ids": torch.ones(8, 2, dtype=torch.long),
            "voice_mask": voice[:, None].expand(-1, 2),
            "style_ids": torch.ones(8, 2, dtype=torch.long),
            "style_mask": style[:, None].expand(-1, 2),
            "ref_mask": speaker[:, None].expand(-1, 2),
            "num_frames": target,
        }
        metrics = run_validation(
            Predictor(),
            [batch],
            StepContext(
                train_cfg=TrainConfig(
                    train_mode="duration_only",
                    voice_probability_with_reference=1.0,
                    duration_voice_dropout=0,
                    duration_style_dropout=0,
                    duration_speaker_dropout=0,
                ),
                device=torch.device("cpu"),
                use_bf16=False,
                use_duration_predictor=True,
            ),
            distributed=False,
        )
        self.assertEqual(metrics["target_frames_mean"], target.float().mean().item())
        self.assertEqual(metrics["duration_samples_no_voice_no_style"], 2)
        self.assertEqual(metrics["duration_samples_no_voice_style"], 2)
        self.assertEqual(metrics["duration_samples_frames_1501_3000"], 2)
        expected = (torch.expm1(torch.log1p(target.float()) + 0.1) - target).abs().mean()
        self.assertAlmostEqual(metrics["duration_mae_frames"], expected.item(), places=4)

    def test_validation_counts_only_valid_target_frames(self):
        inputs = tiny_batch()
        rf = TextToLatentRFDiT(tiny_config())
        mf = TextToLatentRFDiT(tiny_config(flow_parameterization="meanflow"))
        for mode, model, teacher in (("rf", rf, None), ("meanflow_distill", mf, rf)):
            with self.subTest(mode=mode):
                metrics = run_validation(
                    model,
                    [inputs],
                    StepContext(
                        train_cfg=TrainConfig(
                            train_mode=mode, teacher_steps=1, meanflow_cfg_tag_scale=3.0
                        ),
                        device=torch.device("cpu"),
                        use_bf16=False,
                        use_duration_predictor=False,
                        teacher=teacher,
                    ),
                    distributed=False,
                )
                self.assertEqual(metrics["target_frames_mean"], (12 + 7) / 2)
