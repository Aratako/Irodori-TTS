"""infer.py options reach the runtime key and the sampling request."""

import contextlib
import io
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import infer
from irodori_tts.inference_runtime import SamplingRequest


class InferCliTests(unittest.TestCase):
    def run_cli(self, *options):
        """Run infer.main() with a stand-in runtime; return (RuntimeKey, SamplingRequest)."""
        seen = {}

        class Runtime:
            def predict_seconds(self, request):
                seen["predicted"] = request
                return 1.5

            def synthesize(self, request, log_fn=None):
                seen["request"] = request
                audio = torch.zeros(1, 4)
                return SimpleNamespace(
                    used_seed=7,
                    audio=audio,
                    audios=[audio] * request.num_candidates,
                    sample_rate=8,
                    stage_timings=[],
                    total_to_decode=0.0,
                )

        def from_key(key):
            seen["key"] = key
            return Runtime()

        with (
            tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint,
            patch.object(infer.InferenceRuntime, "from_key", from_key),
            patch.object(infer, "save_wav", lambda path, audio, sample_rate: path),
            patch.object(
                sys, "argv", ["infer.py", "--checkpoint", checkpoint.name, "--text", "hi", *options]
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            infer.main()
        self.seen = seen
        return seen["key"], seen.get("request")

    def test_explicit_rf_steps_and_schedule_reach_the_runtime(self):
        _, request = self.run_cli("--num-steps", "24", "--t-schedule-mode", "nonuniform")
        self.assertEqual(request.num_steps, 24)
        self.assertEqual(request.t_schedule_mode, "nonuniform")
        _, uniform = self.run_cli("--num-steps", "24")
        self.assertEqual(uniform.t_schedule_mode, "linear")

    def test_defaults_are_those_of_the_request(self):
        key, request = self.run_cli()
        self.assertTrue(request.rf_cuda_graph)
        self.assertTrue(request.mf_cuda_graph)
        self.assertTrue(request.split_long_text)
        self.assertIs(key.split_rare_tokens, False)
        self.assertTrue(key.model_deterministic)
        defaults = SamplingRequest(text="hi")
        for name in (
            "t_schedule_mode",
            "sway_coeff",
            "context_kv_cache",
            "cfg_guidance_mode",
            "cfg_scale_text",
            "cfg_scale_tag",
            "cfg_scale_speaker",
            "cfg_scale_voice",
            "cfg_scale_style",
            "cfg_min_t",
            "cfg_max_t",
            "cfg_min_t_voice",
            "cfg_min_t_style",
            "cfg_min_t_tag",
            "speaker_kv_scale",
            "speaker_uncond_mode",
            "num_candidates",
            "trim_tail",
        ):
            with self.subTest(name):
                self.assertEqual(getattr(request, name), getattr(defaults, name))

    def test_sampler_options_reach_the_request(self):
        key, request = self.run_cli(
            "--t-schedule-mode",
            "sway",
            "--sway-coeff",
            "-0.8",
            "--no-context-kv-cache",
            "--cfg-guidance-mode",
            "alternating",
            "--cfg-scale-tag",
            "4.5",
            "--cfg-min-t-tag",
            "0.6",
            "--speaker-kv-scale",
            "1.5",
            "--speaker-kv-min-t",
            "0.8",
            "--speaker-uncond-mode",
            "noise",
            "--num-candidates",
            "2",
            "--seed",
            "3",
            "--model-precision",
            "bf16",
            "--split-rare-tokens",
        )
        self.assertEqual(request.t_schedule_mode, "sway")
        self.assertEqual(request.sway_coeff, -0.8)
        self.assertIs(request.context_kv_cache, False)
        self.assertEqual(request.cfg_guidance_mode, "alternating")
        self.assertEqual(request.cfg_scale_tag, 4.5)
        self.assertEqual(request.cfg_min_t_tag, 0.6)
        self.assertEqual(request.speaker_kv_scale, 1.5)
        self.assertEqual(request.speaker_kv_min_t, 0.8)
        self.assertEqual(request.speaker_uncond_mode, "noise")
        self.assertEqual(request.num_candidates, 2)
        self.assertEqual(request.seed, 3)
        self.assertEqual(key.model_precision, "bf16")
        self.assertIs(key.split_rare_tokens, True)

    def test_predict_seconds_predicts_and_does_not_generate(self):
        _, request = self.run_cli("--predict-seconds", "--style-caption", "calm")
        self.assertIsNone(request)
        self.assertEqual(self.seen["predicted"].style_caption, "calm")

    def test_every_option_sets_one_field_and_every_field_has_an_option(self):
        args = infer.build_parser().parse_args(["--checkpoint", "x", "--text", "hi"])
        self.assertEqual(infer.unmapped_names(args), set())
        # A stray option or a field without one is reported, not silently dropped.
        args.unknown_option = 1
        del args.seed
        self.assertEqual(infer.unmapped_names(args), {"unknown_option", "seed"})

    def test_options_reach_the_field_of_the_same_name(self):
        key, request = self.run_cli(
            "--rf-cuda-graph",
            "--no-split-long-text",
            "--voice-caption",
            "low",
            "--max-seconds",
            "12.5",
            "--ref-normalize-db",
            "none",
            "--no-ref-ensure-max",
            "--tail-window-size",
            "7",
            "--codec-precision",
            "bf16",
            "--no-codec-deterministic-decode",
            "--no-model-deterministic",
        )
        self.assertEqual(request.text, "hi")
        self.assertEqual(request.voice_caption, "low")
        self.assertTrue(request.rf_cuda_graph)
        self.assertFalse(request.split_long_text)
        self.assertEqual(request.max_seconds, 12.5)
        self.assertIsNone(request.ref_normalize_db)
        self.assertIs(request.ref_ensure_max, False)
        self.assertEqual(request.tail_window_size, 7)
        # The threshold of the speaker K/V scaling is unset while the scaling is off.
        self.assertIsNone(request.speaker_kv_min_t)
        self.assertEqual(key.codec_precision, "bf16")
        self.assertIs(key.codec_deterministic_decode, False)
        self.assertIs(key.model_deterministic, False)
        self.assertEqual(key.checkpoint[-12:], ".safetensors")

    def test_fp16_components_are_independent(self):
        for model, codec in (("fp16", "fp32"), ("bf16", "fp16"), ("fp16", "fp16")):
            key, _ = self.run_cli("--model-precision", model, "--codec-precision", codec)
            self.assertEqual((key.model_precision, key.codec_precision), (model, codec))
            self.assertTrue(key.model_fp16_accum)
            self.assertFalse(key.decoder_fp16_accum)
        key, _ = self.run_cli("--no-model-fp16-accum", "--decoder-fp16-accum")
        self.assertFalse(key.model_fp16_accum)
        self.assertTrue(key.decoder_fp16_accum)

    def test_low_vram_is_an_opt_in_runtime_setting(self):
        default, _ = self.run_cli()
        enabled, _ = self.run_cli("--low-vram")
        pageable, _ = self.run_cli("--low-vram", "--no-pin-memory")
        self.assertFalse(default.low_vram)
        self.assertTrue(enabled.low_vram)
        self.assertTrue(enabled.pin_memory)
        self.assertTrue(pageable.low_vram)
        self.assertFalse(pageable.pin_memory)

    def test_disable_cuda_graphs(self):
        _, req = self.run_cli("--no-rf-cuda-graph", "--no-mf-cuda-graph")
        self.assertFalse(req.rf_cuda_graph)
        self.assertFalse(req.mf_cuda_graph)

    def test_unknown_and_abbreviated_options_are_rejected(self):
        for options in (
            ("--cfg-guidance-mode", "joint"),
            ("--cfg-scale", "3"),
            ("--num-step", "4"),
            ("--second", "2"),
        ):
            with (
                self.subTest(options),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.run_cli(*options)
