"""The Gradio page turns its control values into the runtime key and the sampling request."""

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr
import torch
from safetensors.torch import save_file

import gradio_app
from gradio_app import (
    DURATION_AUTO,
    DURATION_MANUAL,
    SPEAKER_EMBEDDING,
    SPEAKER_NONE,
    SPEAKER_REFERENCE,
    SPEAKER_VOICE_CAPTION,
    CheckpointTraits,
    build_request,
    build_runtime_key,
)
from irodori_tts.inference_runtime import RuntimeKey, SamplingRequest, default_runtime_device
from irodori_tts.packed_weights import FORMAT
from irodori_tts.request import check_condition_inputs

ALL_SOURCES = (SPEAKER_NONE, SPEAKER_VOICE_CAPTION, SPEAKER_REFERENCE, SPEAKER_EMBEDDING)


def stub_runtime(
    *,
    meanflow=False,
    voice_dropout=None,
    duration_predictor=True,
    clip_frames=1500,
    split_rare_tokens=False,
    rare_token_splitter=None,
):
    """What CheckpointTraits and the actions read from a runtime, with a synthesize() that
    records its request."""
    seen = []

    def synthesize(request, step_callback=None):
        seen.append(request)
        audio = torch.zeros(1, 80)
        return SimpleNamespace(
            audio=audio,
            audios=[audio] * request.num_candidates,
            sample_rate=8000,
            stage_timings=[("sample_rf", 0.25)],
            total_to_decode=0.5,
            used_seed=1234,
            messages=["info: a note"],
        )

    return SimpleNamespace(
        is_meanflow=meanflow,
        model_cfg=SimpleNamespace(
            flow_parameterization="meanflow" if meanflow else "rf",
            use_duration_predictor=duration_predictor,
        ),
        train_cfg=None if voice_dropout is None else {"voice_condition_dropout": voice_dropout},
        defaults=SimpleNamespace(max_clip_frames=clip_frames),
        watermarker=SimpleNamespace(ready=False),
        key=RuntimeKey(
            checkpoint="model.safetensors",
            model_device="cpu",
            split_rare_tokens=split_rare_tokens,
        ),
        tokenizer=SimpleNamespace(rare_token_splitter=rare_token_splitter),
        synthesize=synthesize,
        seen=seen,
    )


class GradioAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo, cls.controls = gradio_app.build_ui(checkpoint="owner/model")
        cls.defaults = {name: control.value for name, control in cls.controls.items()}

    def values(self, **changes):
        self.assertLessEqual(set(changes), set(self.defaults))
        return {**self.defaults, **changes}

    # ------------------------------------------------------------------ the page itself

    def test_page_builds_with_the_three_actions(self):
        self.assertIsInstance(self.demo, gr.Blocks)
        endpoints = set(self.demo.get_api_info()["named_endpoints"])
        self.assertEqual(endpoints, {"/load_model", "/generate", "/unload_model"})
        self.assertEqual(self.defaults["checkpoint_source"], "owner/model")

    def test_untouched_page_asks_for_the_dataclass_defaults(self):
        self.assertEqual(build_request(self.values(text="hi")), SamplingRequest(text="hi"))
        device = default_runtime_device()
        self.assertEqual(
            build_runtime_key(self.defaults, checkpoint_path="model.safetensors"),
            RuntimeKey(checkpoint="model.safetensors", model_device=device, codec_device=device),
        )

    def test_every_request_field_has_a_control(self):
        settable = (
            set(gradio_app.COMMON_FIELDS)
            | set(gradio_app.MF_ONLY_FIELDS)
            | set(gradio_app.RF_ONLY_FIELDS)
            | set(gradio_app.REFERENCE_FIELDS)
            | {"text", "seed", "seconds", "voice_caption", "ref_wavs", "ref_embed"}
            | {"original_text", "continuation_wav"}
        )
        # Single-clip and pre-encoded latent inputs, and the bound without a CLI option.
        not_offered = {"ref_wav", "ref_latent", "ref_latents", "continuation_latent", "min_seconds"}
        self.assertEqual(settable | not_offered, {f.name for f in fields(SamplingRequest)})
        self.assertFalse(settable & not_offered)
        self.assertLessEqual(settable, set(self.controls))
        self.assertLessEqual(set(gradio_app.KEY_FIELDS), set(self.controls))

    def test_parser_defaults_and_no_abbreviations(self):
        args = gradio_app.build_parser().parse_args([])
        self.assertEqual(args.checkpoint, gradio_app.DEFAULT_HF_CHECKPOINT)
        self.assertTrue(args.model_fp16_accum)
        self.assertTrue(args.model_deterministic)
        self.assertFalse(args.decoder_fp16_accum)
        self.assertEqual((args.server_name, args.share), ("127.0.0.1", False))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            gradio_app.build_parser().parse_args(["--server", "0.0.0.0"])

    def test_model_and_codec_startup_options(self):
        argv = [
            "gradio_app.py",
            "--model-precision",
            "fp16",
            "--codec-precision",
            "bf16",
            "--no-model-fp16-accum",
            "--no-model-deterministic",
            "--decoder-fp16-accum",
        ]
        with (
            patch("sys.argv", argv),
            patch.object(gradio_app, "build_ui", return_value=(Mock(), {})) as build,
        ):
            gradio_app.main()
        options = build.call_args.kwargs
        self.assertEqual(options["model_precision"], "fp16")
        self.assertEqual(options["codec_precision"], "bf16")
        self.assertFalse(options["model_fp16_accum"])
        self.assertFalse(options["model_deterministic"])
        self.assertTrue(options["decoder_fp16_accum"])

    def test_fp16_selection_tracks_component_device_support(self):
        with patch.object(
            gradio_app, "list_available_runtime_precisions", return_value=["fp32", "bf16", "fp16"]
        ):
            self.assertEqual(gradio_app._precision_choices("cuda", "fp16")["value"], "fp16")
        self.assertEqual(gradio_app._precision_choices("cpu", "fp16")["value"], "fp32")

    def test_precision_follows_packed_checkpoint_and_resets_on_regular_file(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                gradio_app,
                "list_available_runtime_precisions",
                return_value=["fp32", "fp16", "mxfp8"],
            ),
        ):
            for role, mode in (("model", "mxfp8"), ("codec", "fp16")):
                save_file(
                    {"x": torch.zeros(1)},
                    Path(folder) / f"{role}.safetensors",
                    metadata={"irodori_format": FORMAT, "component": role, "precision": mode},
                )
            path = Path(folder) / "model.safetensors"
            _, controls = gradio_app.build_ui(
                checkpoint=str(path), codec_repo=str(Path(folder) / "codec.safetensors")
            )
            self.assertEqual(controls["model_precision"].value, "mxfp8")
            self.assertEqual(controls["codec_precision"].value, "fp16")
            self.assertIn("MXFP8", controls["model_precision"].info)
            self.assertIn("FP16", controls["codec_precision"].info)
            update = gradio_app._precision_choices("cuda", "fp32", str(path))
            self.assertEqual(update["choices"], ["mxfp8"])
            self.assertEqual(update["value"], "mxfp8")
            self.assertFalse(update["interactive"])
            self.assertEqual(update["info"], controls["model_precision"].info)
            save_file({"x": torch.zeros(1)}, path)
            update = gradio_app._precision_choices("cuda", "mxfp8", str(path))
            self.assertEqual(update["choices"], ["fp32", "fp16"])
            self.assertEqual(update["value"], "fp32")
            self.assertTrue(update["interactive"])
            self.assertEqual(update["info"], "")

    def test_official_mxfp8_repo_locks_only_the_selected_component_before_download(self):
        repo = "Aratako/Irodori-TTS-v5-Small-MXFP8"
        with (
            patch("huggingface_hub.snapshot_download", side_effect=AssertionError),
            patch("huggingface_hub.hf_hub_download", side_effect=AssertionError),
        ):
            _, controls = gradio_app.build_ui(checkpoint=repo)
            self.assertEqual(controls["model_precision"].value, "mxfp8")
            self.assertFalse(controls["model_precision"].interactive)
            self.assertTrue(controls["codec_precision"].interactive)
            update = gradio_app._precision_choices("cuda", "fp16", f"hf://{repo}/")
            self.assertEqual(update["choices"], ["mxfp8"])
            self.assertFalse(update["interactive"])
            for source in ("other/Irodori-TTS-v5-Small-MXFP8", f"{repo}/other"):
                update = gradio_app._precision_choices("cpu", "mxfp8", source)
                self.assertTrue(update["interactive"])
                self.assertEqual(update["value"], "fp32")

    def test_hosted_packed_files_override_ui_before_load_and_update_both_dropdowns(self):
        values = self.values(
            checkpoint_source="owner/mirror",
            codec_repo="other/repo/codec",
            model_precision="fp32",
            codec_precision="fp32",
        )
        runtime = stub_runtime()

        def cached(key):
            runtime.key = key
            return runtime, True

        on_load = next(
            fn for fn in self.demo.fns.values() if getattr(fn.fn, "__name__", "") == "on_load"
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("huggingface_hub.snapshot_download", return_value=folder),
            patch("huggingface_hub.hf_hub_download") as download,
            patch.object(gradio_app, "get_cached_runtime", cached),
        ):
            for role, mode in (("model", "mxfp8"), ("codec", "fp16")):
                save_file(
                    {"x": torch.zeros(1)},
                    Path(folder) / f"{role}.safetensors",
                    metadata={"irodori_format": FORMAT, "component": role, "precision": mode},
                )
            download.return_value = str(Path(folder) / "codec.safetensors")
            data = {control: values[name] for name, control in self.controls.items()}
            updates = dict(zip(on_load.outputs, on_load.fn(data), strict=True))
            download.assert_called_once_with(
                repo_id="other/repo", subfolder="codec", filename="codec.safetensors"
            )
            self.assertEqual(runtime.key.model_precision, "mxfp8")
            self.assertEqual(runtime.key.codec_precision, "fp16")
            for role, mode in (("model", "mxfp8"), ("codec", "fp16")):
                update = updates[self.controls[f"{role}_precision"]]
                self.assertEqual(update["choices"], [mode])
                self.assertEqual(update["value"], mode)
                self.assertFalse(update["interactive"])

            change = next(
                fn
                for fn in self.demo.fns.values()
                if fn.fn is gradio_app._precision_choices
                and fn.outputs[0] is self.controls["model_precision"]
            )
            resolved = updates[change.inputs[-1]]
            self.assertFalse(change.fn("cpu", "mxfp8", "owner/mirror", resolved)["interactive"])
            self.assertTrue(change.fn("cpu", "mxfp8", "owner/another", resolved)["interactive"])

    def test_regular_hub_codec_keeps_the_dacvae_loader(self):
        from huggingface_hub.errors import EntryNotFoundError

        with patch("huggingface_hub.hf_hub_download", side_effect=EntryNotFoundError):
            self.assertEqual(gradio_app.resolve_codec_path("owner/codec"), "owner/codec")

    def test_tag_buttons_cover_the_scoped_tags(self):
        self.assertEqual(len(gradio_app.SCOPED_TAGS), 7)
        script = gradio_app.insert_tag_js("<whisper>", "</whisper>")
        self.assertIn('["<whisper>", "</whisper>"]', script)
        self.assertIn(f"#{gradio_app.TEXT_ELEM_ID} textarea", script)

    def test_tag_suggestions_come_from_the_tag_list(self):
        tags = gradio_app.load_tag_suggestions()
        self.assertEqual(set(tags), set(gradio_app.TAG_TIER_LABELS))
        everything = [tag for tier in tags.values() for tag in tier]
        self.assertGreater(len(everything), 10000)
        self.assertEqual(len(everything), len(set(everything)))
        # The most common tier is the smallest; every starter belongs to it.
        self.assertLess(len(tags[1]), len(tags[2]))
        self.assertLess(len(tags[2]), len(tags[3]))
        self.assertLessEqual(set(gradio_app.TAG_STARTERS), set(tags[1]))
        missing = gradio_app.load_tag_suggestions(Path("no-such-file.csv"))
        self.assertEqual(missing, {1: [], 2: [], 3: []})
        head = gradio_app.tag_autocomplete_head({1: ["breathy sigh", "pause"], 2: [], 3: []})
        self.assertTrue(head.startswith("<script>") and head.endswith("</script>"))
        self.assertIn('{"1": ["breathy sigh", "pause"], "2": [], "3": []}', head)
        self.assertIn(json.dumps(list(gradio_app.SCOPED_TAGS)), head)
        self.assertIn(f"#{gradio_app.TEXT_ELEM_ID} textarea", head)
        options = gradio_app.launch_options(gradio_app.build_parser().parse_args([]))
        self.assertEqual(options["head"], gradio_app.tag_autocomplete_head(tags))

    # ------------------------------------------------------------------- runtime key

    def test_model_controls_reach_the_runtime_key(self):
        key = build_runtime_key(
            self.values(
                model_device="cpu",
                model_precision="fp32",
                low_vram=True,
                pin_memory=False,
                codec_device="cpu",
                codec_repo="weights.pth",
                model_fp16_accum=False,
                model_deterministic=False,
                decoder_fp16_accum=True,
                codec_deterministic_decode=False,
                split_rare_tokens=True,
            ),
            checkpoint_path="model.safetensors",
        )
        self.assertEqual(
            key,
            RuntimeKey(
                checkpoint="model.safetensors",
                low_vram=True,
                pin_memory=False,
                model_device="cpu",
                codec_repo="weights.pth",
                model_fp16_accum=False,
                model_deterministic=False,
                decoder_fp16_accum=True,
                codec_device="cpu",
                codec_deterministic_decode=False,
                split_rare_tokens=True,
            ),
        )

    def test_checkpoint_is_a_local_file_or_a_repo_id(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as checkpoint:
            self.assertEqual(gradio_app.resolve_checkpoint_path(checkpoint.name), checkpoint.name)
        with self.assertRaisesRegex(FileNotFoundError, "Checkpoint not found"):
            gradio_app.resolve_checkpoint_path("missing/model.safetensors")
        with self.assertRaisesRegex(ValueError, "checkpoint path or a Hugging Face repo id"):
            gradio_app.resolve_checkpoint_path("  ")
        with patch.object(gradio_app, "download_hf_checkpoint", lambda repo: f"cache/{repo}"):
            self.assertEqual(
                gradio_app.resolve_checkpoint_path(" owner/model "), "cache/owner/model"
            )

    # ---------------------------------------------------------------- speaker source

    def filled_speaker_inputs(self, source):
        """Every speaker panel filled in, as after switching between sources."""
        return self.values(
            text="hi",
            speaker_source=source,
            voice_caption="a calm woman",
            ref_wavs=["a.wav", "b.wav"],
            ref_embed="voice.speaker.safetensors",
            ref_normalize_db=None,
            max_ref_seconds=12.0,
        )

    def test_no_speaker_sends_no_speaker_input(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_NONE))
        self.assertEqual(request, SamplingRequest(text="hi"))

    def test_voice_caption_source(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_VOICE_CAPTION))
        self.assertEqual(request, SamplingRequest(text="hi", voice_caption="a calm woman"))
        self.assertEqual(request.speaker_kind, "none")

    def test_reference_audio_source_keeps_clip_order_and_processing(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_REFERENCE))
        self.assertEqual(
            request,
            SamplingRequest(
                text="hi", ref_wavs=["a.wav", "b.wav"], ref_normalize_db=None, max_ref_seconds=12.0
            ),
        )
        self.assertEqual(request.speaker_kind, "reference")

    def test_speaker_embedding_source(self):
        request = build_request(self.filled_speaker_inputs(SPEAKER_EMBEDDING))
        self.assertEqual(request, SamplingRequest(text="hi", ref_embed="voice.speaker.safetensors"))
        self.assertEqual(request.speaker_kind, "embed")

    def test_each_source_passes_the_runtime_condition_check(self):
        for source in ALL_SOURCES:
            check_condition_inputs(build_request(self.filled_speaker_inputs(source)))

    def test_selected_source_without_input_is_no_speaker(self):
        for source in ALL_SOURCES:
            request = build_request(
                self.values(text="hi", speaker_source=source, voice_caption=" ")
            )
            self.assertEqual(request, SamplingRequest(text="hi"))

    def test_style_caption_goes_with_any_source(self):
        for source in ALL_SOURCES:
            values = {**self.filled_speaker_inputs(source), "style_caption": "whispering"}
            self.assertEqual(build_request(values).style_caption, "whispering")

    # ------------------------------------------------------- continuation and length

    def test_continuation_is_sent_only_when_enabled(self):
        filled = {"original_text": "before", "continuation_wav": "before.wav", "text": "after"}
        request = build_request(self.values(continuation_enabled=True, **filled))
        self.assertEqual(
            request,
            SamplingRequest(text="after", original_text="before", continuation_wav="before.wav"),
        )
        check_condition_inputs(request)
        self.assertEqual(
            build_request(self.values(continuation_enabled=False, **filled)),
            SamplingRequest(text="after"),
        )

    def test_incomplete_continuation_is_left_to_the_runtime(self):
        request = build_request(
            self.values(text="after", continuation_enabled=True, original_text="before")
        )
        self.assertIsNone(request.continuation_wav)
        with self.assertRaisesRegex(ValueError, "Continuation requires"):
            check_condition_inputs(request)

    def test_manual_length_is_sent_only_in_manual_mode(self):
        values = self.values(text="hi", seconds=7.5, duration_scale=1.2, max_seconds=20)
        request = build_request({**values, "duration_mode": DURATION_AUTO})
        self.assertEqual(
            (request.seconds, request.duration_scale, request.max_seconds), (None, 1.2, 20)
        )
        request = build_request({**values, "duration_mode": DURATION_MANUAL})
        self.assertEqual(request.seconds, 7.5)

    def test_seed_is_exact_text_and_blank_is_random(self):
        self.assertIsNone(build_request(self.values(seed="  ")).seed)
        self.assertEqual(build_request(self.values(seed=" 9223372036854775807 ")).seed, 2**63 - 1)
        with self.assertRaisesRegex(ValueError, "Seed must be an integer or blank"):
            build_request(self.values(seed="abc"))

    def test_sampling_controls_reach_the_request(self):
        changed = {
            "split_long_text": False,
            "rf_cuda_graph": False,
            "num_steps": 12,
            "num_candidates": 3,
            "lora_adapter": "adapters/a",
            "cfg_guidance_mode": "alternating",
            "cfg_scale_text": 2.0,
            "cfg_scale_tag": 4.0,
            "cfg_min_t_tag": 0.6,
            "truncation_factor": 0.9,
            "rescale_k": 1.1,
            "rescale_sigma": 0.5,
            "speaker_kv_scale": 1.5,
            "speaker_kv_min_t": 0.8,
            "speaker_kv_max_layers": 4,
            "speaker_uncond_mode": "noise",
            "t_schedule_mode": "sway",
            "sway_coeff": 0.5,
            "context_kv_cache": False,
            "decode_mode": "batch",
            "trim_tail": False,
            "tail_window_size": 10,
            "max_text_len": 100,
        }
        request = build_request(self.values(text="hi", **changed))
        self.assertEqual(request, SamplingRequest(text="hi", **changed))

    # --------------------------------------------------------------------- MeanFlow

    def test_meanflow_request_leaves_rf_only_controls_out(self):
        rf_only = {
            "rf_cuda_graph": False,
            "cfg_guidance_mode": "alternating",
            "cfg_scale_text": 9.0,
            "cfg_scale_tag": 9.0,
            "cfg_min_t": 0.1,
            "rescale_k": 1.1,
            "speaker_kv_scale": -1.0,
            "speaker_uncond_mode": "noise",
            "t_schedule_mode": "sway",
            "sway_coeff": 1.0,
            "truncation_factor": 0.8,
        }
        self.assertLessEqual(set(rf_only), set(gradio_app.RF_ONLY_FIELDS))
        kept = {
            "mf_cuda_graph": False,
            "num_steps": 2,
            "num_candidates": 2,
            "style_caption": "bright",
            "decode_mode": "batch",
        }
        request = build_request(self.values(text="hi", **rf_only, **kept), is_meanflow=True)
        self.assertEqual(request, SamplingRequest(text="hi", **kept))

    def test_traits_of_rf_and_meanflow_checkpoints(self):
        self.assertEqual(CheckpointTraits.of(stub_runtime()), gradio_app.UNLOADED_TRAITS)
        traits = CheckpointTraits.of(
            stub_runtime(
                meanflow=True, voice_dropout=1.0, duration_predictor=False, clip_frames=750
            )
        )
        self.assertEqual(
            traits,
            CheckpointTraits(
                is_meanflow=True,
                supports_voice_caption=False,
                has_duration_predictor=False,
                max_seconds=30.0,
            ),
        )
        self.assertEqual((traits.default_steps, gradio_app.UNLOADED_TRAITS.default_steps), (4, 40))
        with_voice = CheckpointTraits.of(stub_runtime(meanflow=True, voice_dropout=0.1))
        self.assertTrue(with_voice.supports_voice_caption)

    def test_meanflow_checkpoint_hides_rf_controls_and_voice_caption(self):
        traits = CheckpointTraits(is_meanflow=True, supports_voice_caption=False)
        updates = gradio_app.trait_updates(
            traits, self.values(speaker_source=SPEAKER_VOICE_CAPTION)
        )
        self.assertEqual(set(updates), set(gradio_app.TRAIT_OUTPUTS))
        self.assertFalse(updates["rf_panel"]["visible"])
        self.assertTrue(updates["meanflow_note"]["visible"])
        self.assertFalse(updates["voice_caption"]["visible"])
        self.assertTrue(updates["voice_caption_unsupported"]["visible"])
        self.assertIn("default: 4 ", updates["num_steps"]["placeholder"])

        updates = gradio_app.trait_updates(
            gradio_app.UNLOADED_TRAITS, self.values(speaker_source=SPEAKER_VOICE_CAPTION)
        )
        self.assertTrue(updates["rf_panel"]["visible"])
        self.assertFalse(updates["meanflow_note"]["visible"])
        self.assertTrue(updates["voice_caption"]["visible"])
        self.assertFalse(updates["voice_caption_unsupported"]["visible"])
        self.assertIn("default: 40 ", updates["num_steps"]["placeholder"])

    def test_speaker_panels_follow_the_selected_source(self):
        expected = {
            SPEAKER_NONE: [],
            SPEAKER_VOICE_CAPTION: ["voice_caption"],
            SPEAKER_REFERENCE: ["reference_panel"],
            SPEAKER_EMBEDDING: ["ref_embed"],
        }
        for source, panels in expected.items():
            shown = gradio_app.speaker_panel_visibility(source, gradio_app.UNLOADED_TRAITS)
            self.assertEqual(set(shown), set(gradio_app.SPEAKER_PANELS))
            self.assertEqual([name for name, visible in shown.items() if visible], panels)

    def test_length_controls_follow_the_checkpoint(self):
        traits = CheckpointTraits(has_duration_predictor=False, max_seconds=30.0)
        updates = gradio_app.trait_updates(traits, self.values(seconds=45.0))
        self.assertEqual(updates["duration_mode"]["value"], DURATION_MANUAL)
        self.assertFalse(updates["duration_mode"]["interactive"])
        self.assertEqual((updates["seconds"]["maximum"], updates["seconds"]["value"]), (30.0, 30.0))
        self.assertTrue(updates["seconds"]["visible"])

        updates = gradio_app.trait_updates(gradio_app.UNLOADED_TRAITS, self.values())
        self.assertEqual(updates["duration_mode"]["value"], DURATION_AUTO)
        self.assertTrue(updates["duration_mode"]["interactive"])
        self.assertEqual(updates["seconds"]["maximum"], 60.0)
        self.assertFalse(updates["seconds"]["visible"])

    def test_checkpoint_with_a_shorter_limit_lowers_the_length_values(self):
        # The browser refuses a value above its control's maximum before any action runs,
        # so a lowered maximum must come with a value inside it.
        traits = CheckpointTraits(max_seconds=30.0)
        # "Max seconds" is a text box: blank stays blank, other text is left to be reported.
        cases = (("50", "30"), ("30", "30"), (" 12.5 ", "12.5"), ("0", "0"), ("", ""), ("x", "x"))
        for given, kept in cases:
            with self.subTest(max_seconds=given):
                updates = gradio_app.trait_updates(traits, self.values(max_seconds=given))
                self.assertEqual(updates["max_seconds"]["value"], kept)
        self.assertEqual(gradio_app.clamp_seconds(50.0, traits), 30.0)
        self.assertIsNone(gradio_app.clamp_seconds(None, traits))
        for given, kept in ((45.0, 30.0), (10.0, 10.0)):
            updates = gradio_app.trait_updates(traits, self.values(seconds=given))
            self.assertEqual(updates["seconds"]["value"], kept)
        # A longer limit leaves what was entered alone.
        updates = gradio_app.trait_updates(
            gradio_app.UNLOADED_TRAITS, self.values(max_seconds="50", seconds=45.0)
        )
        self.assertEqual((updates["max_seconds"]["value"], updates["seconds"]["value"]), ("50", 45))

    def test_optional_numbers_are_text_boxes_that_may_stay_blank(self):
        # A number box of the browser cannot be blank: it shows and sends 0.
        _, controls = gradio_app.build_ui(checkpoint="none")
        optional = {**gradio_app.OPTIONAL_INT_FIELDS, **gradio_app.OPTIONAL_FLOAT_FIELDS}
        for name in optional:
            with self.subTest(name=name):
                self.assertIsInstance(controls[name], gr.Textbox)
                self.assertEqual(controls[name].value, "")
        blank = gradio_app.build_request(self.values(text="hi"))
        defaults = SamplingRequest(text="hi")
        for name in optional:
            self.assertEqual(getattr(blank, name), getattr(defaults, name), name)
        typed = gradio_app.build_request(
            self.values(text="hi", num_steps=" 12 ", speaker_kv_scale="2.5", max_seconds="20")
        )
        self.assertEqual(
            (typed.num_steps, typed.speaker_kv_scale, typed.max_seconds), (12, 2.5, 20)
        )
        for name, text in (
            ("num_steps", "1.5"),
            ("speaker_kv_scale", "high"),
            ("rescale_k", "nan"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, optional[name]):
                gradio_app.build_request(self.values(text="hi", **{name: text}))

    def test_actions_on_the_shared_runtime_run_one_at_a_time(self):
        actions = {
            fn.fn.__name__: fn
            for fn in self.demo.fns.values()
            if fn.concurrency_id == gradio_app.RUNTIME_CONCURRENCY_ID
        }
        self.assertEqual(set(actions), {"on_load", "on_unload", "on_generate"})
        named = [
            fn
            for fn in self.demo.fns.values()
            if getattr(fn.fn, "__name__", "") in ("on_load", "on_unload", "on_generate")
        ]
        # Load is registered twice: on its button and in front of Generate.
        self.assertEqual(len(named), 4)
        for fn in named:
            self.assertEqual(fn.concurrency_id, gradio_app.RUNTIME_CONCURRENCY_ID)
            self.assertEqual(fn.concurrency_limit, 1)

    def test_output_directory_is_served(self):
        with tempfile.TemporaryDirectory() as tmp:
            for given in (tmp, str(Path(tmp) / "sub" / ".." / "outputs")):
                args = gradio_app.build_parser().parse_args(["--output-dir", given])
                options = gradio_app.launch_options(args)
                (allowed,) = options["allowed_paths"]
                self.assertTrue(Path(allowed).is_absolute())
                self.assertEqual(Path(allowed), Path(given).resolve())
        self.assertEqual(options["css"], gradio_app.TAG_HELPER_CSS)
        self.assertEqual((options["server_name"], options["server_port"]), ("127.0.0.1", 7860))
        relative = gradio_app.launch_options(gradio_app.build_parser().parse_args([]))
        self.assertEqual(relative["allowed_paths"], [str(Path("gradio_outputs").resolve())])

    # ---------------------------------------------------------------------- actions

    def test_generate_saves_one_wav_per_candidate(self):
        runtime = stub_runtime(meanflow=True)
        keys = []

        def cached(key):
            keys.append(key)
            return runtime, True

        values = self.values(
            checkpoint_source="owner/model", text="hi", num_candidates=2, cfg_scale_text=9.0
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gradio_app, "download_hf_checkpoint", lambda repo: f"cache/{repo}"),
            patch.object(gradio_app, "get_cached_runtime", cached),
        ):
            paths, result = gradio_app.generate(values, output_dir=Path(tmp) / "out")
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(Path(path).is_file() for path in paths))
        self.assertEqual(keys[0].checkpoint, "cache/owner/model")
        self.assertEqual(runtime.seen, [SamplingRequest(text="hi", num_candidates=2)])
        self.assertEqual(
            gradio_app.format_timings(result), "sample_rf: 250.0 ms\ntotal_to_decode: 0.500 s"
        )
        shown = gradio_app.candidate_updates(paths)
        self.assertEqual(len(shown), gradio_app.MAX_CANDIDATES)
        self.assertEqual([update["visible"] for update in shown[:4]], [True, True, False, False])

    def test_status_reports_model_kind_and_missing_watermark(self):
        status = gradio_app.describe_runtime(
            stub_runtime(meanflow=True, voice_dropout=1.0, duration_predictor=False),
            loaded_now=True,
        )
        self.assertIn("MeanFlow, default steps 4, up to 60 s", status)
        self.assertIn("manual only", status)
        self.assertIn("voice caption: not available", status)
        self.assertIn("SilentCipher watermark is unavailable", status)

    def test_status_reports_whether_misread_words_are_split(self):
        def line(**stub):
            status = gradio_app.describe_runtime(stub_runtime(**stub), loaded_now=False)
            return [text for text in status.splitlines() if "misread words" in text]

        self.assertEqual(line(), [])
        self.assertEqual(
            line(split_rare_tokens=True, rare_token_splitter=object()),
            ["splitting of misread words: on"],
        )
        # Requested, but the list is for the vocabulary of another tokenizer.
        (unavailable,) = line(split_rare_tokens=True)
        self.assertIn("splitting of misread words: unavailable", unavailable)

    def test_runtime_errors_become_page_errors(self):
        @gradio_app._readable_errors
        def load():
            raise ValueError("low_vram requires a CUDA model or codec device")

        with self.assertRaisesRegex(gr.Error, "low_vram requires a CUDA model"):
            load()
