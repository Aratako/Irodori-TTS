"""Condition dropout in training: which speaker source a row uses and which conditions it drops."""

import unittest
from dataclasses import replace

import torch

from irodori_tts.config import TrainConfig
from irodori_tts.training.condition_dropout import (
    condition_usage_metrics,
    condition_usage_totals,
    draw_condition_dropout,
)
from tests.support import batch


class ConditionDropoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_speaker_identity_comes_from_one_source_per_row(self):
        # Four equal groups: both sources, voice only, reference only, neither.
        n = 12000
        source = torch.arange(4).repeat_interleave(n)
        inputs = {
            "voice_ids": torch.ones(4 * n, 1, dtype=torch.long),
            "voice_mask": (source < 2)[:, None],
            "ref_mask": ((source == 0) | (source == 2))[:, None],
        }
        for mode in ("rf", "duration_only", "meanflow_distill"):
            cfg = TrainConfig(
                train_mode=mode,
                voice_probability_with_reference=0.5,
                voice_condition_dropout=0.1,
                speaker_condition_dropout=0.1,
                duration_speaker_dropout=0.1,
                duration_voice_dropout=0.1,
            )
            sampled = draw_condition_dropout(inputs, "cpu", cfg, include_duration=(mode == "rf"))
            for prefix in ("", "duration_") if mode == "rf" else ("",):
                voice = ~sampled[prefix + "voice_drop"]
                ref = ~sampled[prefix + "speaker_drop"]
                self.assertFalse((voice & ref).any())
                for i, (pv, pr) in enumerate(((0.45, 0.45), (0.9, 0), (0, 0.9), (0, 0))):
                    with self.subTest(mode=mode, prefix=prefix, group=i):
                        self.assertAlmostEqual(
                            voice[source == i].float().mean().item(), pv, delta=0.02
                        )
                        self.assertAlmostEqual(
                            ref[source == i].float().mean().item(), pr, delta=0.02
                        )
        # Inversion retains the learned tokens even when normal RF/Duration
        # settings would select voice or drop every reference.
        cfg = TrainConfig(
            speaker_inversion_enabled=True,
            voice_probability_with_reference=1,
            speaker_condition_dropout=1,
            duration_speaker_dropout=1,
        )
        selected = draw_condition_dropout(inputs, "cpu", cfg, include_duration=True)
        for prefix in ("", "duration_"):
            self.assertFalse(selected[prefix + "speaker_drop"].any())
            self.assertTrue(selected[prefix + "voice_drop"].all())

    def test_duration_voice_and_style_dropout_overrides(self):
        inputs = batch()
        # Both rows select Voice. RF retains Voice and Style throughout.
        cfg = TrainConfig(
            voice_probability_with_reference=1,
            voice_condition_dropout=0,
            style_condition_dropout=0,
        )
        for voice, style, expected in (
            (1, 1, (True, True)),
            (0, 1, (False, True)),
            (1, 0, (True, False)),
            (0, 0, (False, False)),
        ):
            for mode in ("duration_only", "rf"):
                with self.subTest(mode=mode, voice=voice, style=style):
                    current = replace(
                        cfg,
                        train_mode=mode,
                        duration_voice_dropout=voice,
                        duration_style_dropout=style,
                    )
                    result = draw_condition_dropout(inputs, "cpu", current, include_duration=True)
                    prefix = "duration_" if mode == "rf" else ""
                    for name, dropped in zip(("voice", "style"), expected, strict=True):
                        self.assertTrue((result[prefix + name + "_drop"] == dropped).all())
                        if mode == "rf":
                            self.assertFalse(result[name + "_drop"].any())

    def test_usage_metrics_count_voice_and_style_separately(self):
        inputs = {
            "voice_mask": torch.tensor([[1], [1], [1], [1], [0]], dtype=torch.bool),
            "style_mask": torch.tensor([[1], [1], [1], [1], [0]], dtype=torch.bool),
            "voice_drop": torch.tensor([0, 0, 1, 1, 1], dtype=torch.bool),
            "speaker_drop": torch.tensor([1, 1, 0, 0, 1], dtype=torch.bool),
            "style_drop": torch.tensor([0, 1, 0, 1, 1], dtype=torch.bool),
        }
        metrics = condition_usage_metrics(condition_usage_totals(inputs))
        for name in (
            "voice_missing",
            "style_missing",
            "voice_style",
            "voice_no_style",
            "no_voice_style",
        ):
            self.assertEqual(metrics["conditioning/" + name + "_rate"], 0.2)
        self.assertEqual(metrics["conditioning/no_voice_no_style_rate"], 0.4)
        self.assertEqual(metrics["conditioning/identity_voice_rate"], 0.4)
        self.assertEqual(metrics["conditioning/identity_reference_rate"], 0.4)
        self.assertEqual(metrics["conditioning/identity_none_rate"], 0.2)
        self.assertEqual(metrics["conditioning/voice_random_drop_rate"], 0.5)
        self.assertEqual(metrics["conditioning/style_random_drop_rate"], 0.5)


class TaggedStyleDropoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(12)

    def test_tagged_style_dropout_applies_to_rows_with_scoped_tags_only(self):
        inputs = batch()
        inputs["has_scoped_tag"] = torch.tensor([True, False])
        cfg = TrainConfig(style_condition_dropout=0, duration_style_dropout=0)
        for tagged, expected in (
            (None, [False, False]),
            (1.0, [True, False]),
            (0.0, [False, False]),
        ):
            with self.subTest(tagged=tagged):
                result = draw_condition_dropout(
                    inputs,
                    "cpu",
                    replace(cfg, style_condition_dropout_tagged=tagged),
                    include_duration=True,
                )
                self.assertEqual(result["style_drop"].tolist(), expected)
                # The Duration profile and validation keep their own rule.
                self.assertFalse(result["duration_style_drop"].any())
        kept = draw_condition_dropout(
            inputs,
            "cpu",
            replace(cfg, style_condition_dropout_tagged=1.0),
            drop_text_style=False,
        )
        self.assertNotIn("style_drop", kept)
        # Untagged rows keep the base rate.
        inputs["has_scoped_tag"] = torch.tensor([False, False])
        result = draw_condition_dropout(
            inputs, "cpu", replace(cfg, style_condition_dropout=1, style_condition_dropout_tagged=0)
        )
        self.assertTrue(result["style_drop"].all())
