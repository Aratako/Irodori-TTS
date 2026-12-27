"""The inference runtime: how a request becomes text, conditions, a length and a batch."""

import tempfile
import threading
import unittest
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch
from weakref import WeakValueDictionary

import torch

from irodori_tts.audio_io import find_flattening_point, save_wav
from irodori_tts.checkpoint import InferenceDefaults, LoadedCheckpoint, build_model
from irodori_tts.codec import DACVAECodec
from irodori_tts.devices import resolve_runtime_dtype
from irodori_tts.generation import generate_latents
from irodori_tts.guidance import DEFAULT_TAG_SCALE
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    batch_compatibility_key,
    list_available_runtime_precisions,
)
from irodori_tts.lfm_decoder import LFMDecoder
from irodori_tts.quantization.torchao import quantize_model
from irodori_tts.reference import ReferenceWavCache
from irodori_tts.request import check_condition_inputs, resolve_schedule, resolve_token_limits
from irodori_tts.watermark import IRODORI_WATERMARK_PAYLOAD, SilentCipherWatermarker
from tests.support import tiny_model


class WavOutputTests(unittest.TestCase):
    def test_overshoot_gets_one_gain_across_channels_in_both_writers(self):
        audio = torch.tensor([[0.25, -0.5, 0.0], [1.001, 0.75, -1.002]])
        original = audio.clone()
        expected = audio / 1.002
        with (
            patch("irodori_tts.audio_io.torchaudio.save") as save,
            patch("soundfile.write") as write,
        ):
            save_wav("test.wav", audio, 48000)
            torch.testing.assert_close(save.call_args.args[1], expected)
            write.assert_not_called()

            save.side_effect = RuntimeError("backend unavailable")
            save_wav("test.wav", audio, 48000)
            torch.testing.assert_close(torch.from_numpy(write.call_args.args[1]), expected.T)
        torch.testing.assert_close(audio, original)

    def test_crossing_full_scale_does_not_introduce_a_volume_step(self):
        audio = torch.tensor([[1.0, -1.0, 0.5]])
        with patch("irodori_tts.audio_io.torchaudio.save") as save:
            for peak in (1.0, 1.0 + torch.finfo(torch.float32).eps):
                with self.subTest(peak=peak):
                    save_wav("test.wav", audio * peak, 48000)
                    torch.testing.assert_close(save.call_args.args[1], audio)

    def test_in_range_audio_is_not_normalized(self):
        with patch("irodori_tts.audio_io.torchaudio.save") as save:
            for samples in ([], [0.0], [0.25, -0.5], [-1.0, 1.0]):
                with self.subTest(samples=samples):
                    audio = torch.tensor([samples], dtype=torch.bfloat16)
                    save_wav("test.wav", audio, 48000)
                    torch.testing.assert_close(save.call_args.args[1], audio.float())


class TailTrimmingTests(unittest.TestCase):
    def test_first_flat_window_including_zero_padded_tail(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                with self.subTest(device=device, dtype=dtype):
                    latent = torch.tensor(
                        [[1, -1], [1, 1], [0, 0], [0, 0], [1, 1], [0, 0]],
                        device=device,
                        dtype=dtype,
                    )
                    self.assertEqual(find_flattening_point(latent, window_size=2), 2)
                    self.assertEqual(find_flattening_point(latent, window_size=8), 5)
                    self.assertEqual(find_flattening_point(latent[:2], window_size=1), 2)
                    self.assertEqual(find_flattening_point(latent[2:4]), 0)
                    self.assertEqual(find_flattening_point(latent[:0]), 0)
                    self.assertEqual(find_flattening_point(latent, window_size=0), 6)

    def test_flat_window_uses_population_std_and_strict_thresholds(self):
        latent = torch.tensor([[0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
        for std, expected in [(0.5, 2), (0.6, 0)]:
            self.assertEqual(
                find_flattening_point(
                    latent, target_value=0.5, window_size=1, std_threshold=std, mean_threshold=0.5
                ),
                expected,
            )


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_mxfp8_accepts_base_model_aliases_and_rejects_adapters(self):
        runtime = object.__new__(InferenceRuntime)
        runtime.key = RuntimeKey(checkpoint="unused", model_device="cpu", model_precision="mxfp8")
        runtime.model = tiny_model()
        runtime.model_device = torch.device("cpu")
        runtime._graph_adapter = None
        runtime._adapters_disabled = False

        def select(name):
            request = SamplingRequest(text="a", lora_adapter=name)
            return runtime._select_lora_adapter(
                request, messages=[], stage_timings=[], log_fn=lambda _: None
            )

        for alias in ("base", "off", "None"):
            with self.subTest(alias=alias):
                self.assertIsInstance(select(alias), nullcontext)
        with self.assertRaisesRegex(ValueError, "dense model"):
            select("adapters/test")

    def test_fp16_availability_and_runtime_agree(self):
        for major, cuda, supported in (
            (7, "12.8", True),
            (8, "12.8", True),
            (12, "13.0", True),
            (12, None, False),
        ):
            with (
                self.subTest(major=major, cuda=cuda),
                patch.object(torch.version, "cuda", cuda),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_capability", return_value=(major, 0)),
            ):
                device = torch.device("cuda:0")
                self.assertEqual("fp16" in list_available_runtime_precisions(device), supported)
                if supported:
                    self.assertIs(
                        resolve_runtime_dtype(precision="fp16", device=device), torch.float16
                    )
                else:
                    with self.assertRaisesRegex(ValueError, "CUDA"):
                        resolve_runtime_dtype(precision="fp16", device=device)
        self.assertEqual(list_available_runtime_precisions("cpu"), ["fp32"])
        with self.assertRaisesRegex(ValueError, "fp16"):
            resolve_runtime_dtype(precision="fp16", device=torch.device("cpu"))

    def test_low_vram_requires_a_cuda_device(self):
        key = RuntimeKey(checkpoint="unused", model_device="cpu", low_vram=True)
        with self.assertRaisesRegex(ValueError, "low_vram.*CUDA"):
            InferenceRuntime.from_key(key)

    def test_watermark_blocks_stay_in_phase_and_trim_short_tail(self):
        calls = []

        def encode(block, rate, message, *, calc_sdr):
            calls.append(len(block))
            self.assertEqual(message, list(IRODORI_WATERMARK_PAYLOAD))
            self.assertFalse(calc_sdr)
            if len(block) == 2 * rate:
                self.assertTrue((block[rate:] == 0).all())
            return block + 1, None

        backend = SimpleNamespace(device="cpu", encode_wav=encode)
        with patch.object(SilentCipherWatermarker, "_load_backend", return_value=backend):
            marker = SilentCipherWatermarker(device="cpu")
        for rate, size in ((24000, 327680), (48000, 655360)):
            calls.clear()
            audio = torch.randn(1, 2 * size + rate)
            result = marker.encode_one(
                audio, sample_rate=rate, payload=iter(IRODORI_WATERMARK_PAYLOAD)
            )
            self.assertEqual(calls, [size, size, 2 * rate])
            torch.testing.assert_close(result, audio + 1)

    def test_cached_reference_does_not_activate_codec_weights(self):
        cache = ReferenceWavCache()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.wav"
            path.touch()
            with (
                patch(
                    "irodori_tts.reference.encode_reference_wavs", return_value=(torch.zeros(1), [])
                ),
                patch.object(InferenceRuntime, "_use_weights") as activate,
            ):
                for _ in range(2):
                    cache.encode(
                        object(),
                        [str(path)],
                        before_encode=lambda: activate("codec"),
                        normalize_db=None,
                        ensure_max=True,
                        max_ref_seconds=5,
                        max_frames=None,
                    )
            activate.assert_called_once_with("codec")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_low_vram_parks_weights_on_phase_switch_and_exception(self):
        runtime = object.__new__(InferenceRuntime)
        runtime.key = RuntimeKey(checkpoint="unused", model_device="cuda", low_vram=True)
        runtime.model_device = runtime.codec_device = torch.device("cuda")
        runtime._active_weights = None
        runtime._host_parameters = []
        runtime.model = torch.nn.Linear(2, 2)
        runtime.model.register_buffer("counter", torch.zeros(1))
        runtime._pin_for_upload(runtime.model)
        original_storage = runtime.model.weight.data_ptr()
        runtime.codec = object.__new__(DACVAECodec)
        runtime.codec.model = torch.nn.utils.weight_norm(torch.nn.Linear(2, 2))
        with self.assertRaisesRegex(RuntimeError, "cancel"), runtime._offload_after_request():
            runtime._use_weights("model")
            self.assertTrue(runtime.model.weight.is_cuda)
            runtime.model.counter.add_(1)
            runtime._use_weights("codec")
            self.assertFalse(runtime.model.weight.is_cuda)
            self.assertEqual(runtime.model.weight.data_ptr(), original_storage)
            self.assertEqual(runtime.model.counter.item(), 1)
            runtime.codec.model(torch.ones(1, 2, device="cuda"))
            self.assertTrue(runtime.codec.model.weight.is_cuda)
            raise RuntimeError("cancel")
        self.assertIsNone(runtime._active_weights)
        self.assertFalse(runtime.codec.model.weight.is_cuda)
        self.assertTrue(all(p.device.type == "cpu" for p in runtime.codec.model.parameters()))
        self.assertEqual(runtime._host_parameters, [])

        # A failed adapter load can mutate an existing parameter before raising.
        runtime._lora_adapter_names = {}

        def change_weight(model, *args, **kwargs):
            with torch.no_grad():
                model.weight.fill_(3)
            raise RuntimeError("adapter failed")

        with (
            patch("irodori_tts.inference_runtime.load_lora_adapter", side_effect=change_weight),
            self.assertRaisesRegex(RuntimeError, "adapter failed"),
            runtime._offload_after_request(),
        ):
            runtime._activate_lora_adapter("test-adapter", messages=[], log_fn=lambda _: None)
        self.assertTrue(torch.equal(runtime.model.weight, torch.full((2, 2), 3.0)))

    def test_low_vram_parks_quantized_weights_inside_inference_mode(self):
        runtime = object.__new__(InferenceRuntime)
        runtime.key = RuntimeKey(checkpoint="unused", model_device="cuda", low_vram=True)
        runtime.model_device = torch.device("cuda")
        runtime._active_weights = "model"
        runtime._host_parameters = []
        runtime.model = torch.nn.Sequential(torch.nn.Linear(16, 16)).eval()
        quantize_model(runtime.model, profile="all-linear")
        # Even a CPU-to-CPU Module._apply detaches torchao wrappers. Exercise that
        # dispatch without CUDA so this regression is also covered on CPU-only CI.
        with (
            torch.inference_mode(),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "empty_cache"),
        ):
            runtime._use_weights(None)
            self.assertTrue(torch.is_inference_mode_enabled())
        self.assertIsNone(runtime._active_weights)
        self.assertFalse(runtime.model[0].weight.qdata.is_cuda)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_low_vram_quantized_weights_survive_repeated_phase_switches(self):
        runtime = object.__new__(InferenceRuntime)
        runtime.key = RuntimeKey(checkpoint="unused", model_device="cuda", low_vram=True)
        runtime.model_device = runtime.codec_device = torch.device("cuda")
        runtime._active_weights = None
        runtime._host_parameters = []
        runtime.model = torch.nn.Sequential(torch.nn.Linear(16, 16)).eval().bfloat16()
        quantize_model(runtime.model, profile="all-linear")
        runtime.model.register_buffer("counter", torch.zeros(1))
        runtime.codec = object.__new__(DACVAECodec)
        runtime.codec.model = torch.nn.Linear(16, 16)
        weight = runtime.model[0].weight
        qdata, scale = weight.qdata.clone(), weight.scale.clone()
        runtime._pin_for_upload(runtime.model)
        self.assertFalse(weight.qdata.is_pinned())
        self.assertTrue(runtime.model[0].bias.is_pinned())
        bias_storage = runtime.model[0].bias.data_ptr()
        x = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            for _ in range(2):
                with (
                    self.assertRaisesRegex(RuntimeError, "cancel"),
                    runtime._offload_after_request(),
                ):
                    runtime._use_weights("model")
                    self.assertTrue(torch.is_inference_mode_enabled())
                    self.assertTrue(runtime.model[0].weight.qdata.is_cuda)
                    self.assertTrue(runtime.model[0].weight.scale.is_cuda)
                    self.assertTrue(
                        all(type(p) is torch.nn.Parameter for p, _ in runtime._host_parameters)
                    )
                    actual = runtime.model(x)
                    runtime.model.counter.add_(1)
                    runtime._use_weights("codec")
                    runtime._use_weights("model")
                    torch.testing.assert_close(runtime.model(x), actual, rtol=0, atol=0)
                    raise RuntimeError("cancel")
                self.assertIsNone(runtime._active_weights)
                self.assertFalse(runtime.model[0].weight.qdata.is_cuda)
                self.assertFalse(runtime.model[0].weight.scale.is_cuda)
                self.assertEqual(runtime.model[0].bias.data_ptr(), bias_storage)
                torch.testing.assert_close(runtime.model[0].weight.qdata, qdata, rtol=0, atol=0)
                torch.testing.assert_close(runtime.model[0].weight.scale, scale, rtol=0, atol=0)
            self.assertEqual(runtime.model.counter.item(), 2)
            self.assertEqual(runtime._host_parameters, [])

    def test_pageable_offload_releases_the_fp32_checkpoint(self):
        source = tiny_model(use_duration_predictor=True)
        original_tensors = WeakValueDictionary()

        def load(_):
            state = source.state_dict()
            original_tensors.update(state)
            return LoadedCheckpoint(state, asdict(source.cfg), None, None)

        def build(checkpoint):
            # A reference to even the last tensor in a conversion loop keeps the file mapped.
            self.assertFalse(original_tensors)
            return build_model(checkpoint)

        key = RuntimeKey(
            checkpoint="model.safetensors",
            model_device="cuda",
            codec_device="cuda",
            model_precision="bf16",
            low_vram=True,
            pin_memory=False,
        )
        with (
            patch("irodori_tts.inference_runtime.load_checkpoint", load),
            patch("irodori_tts.inference_runtime.build_model", build),
            patch("irodori_tts.inference_runtime.resolve_runtime_device", side_effect=torch.device),
            patch("irodori_tts.inference_runtime.load_tokenizer"),
            patch("irodori_tts.inference_runtime.SilentCipherWatermarker"),
            patch.object(DACVAECodec, "load") as load_codec,
            patch.object(InferenceRuntime, "_release_cuda_cache"),
            patch.object(InferenceRuntime, "_pin_for_upload") as pin,
        ):
            load_codec.return_value.latent_dim = source.cfg.latent_dim
            runtime = InferenceRuntime.from_key(key)
        pin.assert_not_called()
        load_codec.return_value.park_weights.assert_called_once_with()
        weights = runtime.model.state_dict()
        for name, original in source.state_dict().items():
            expected = original.bfloat16() if original.is_floating_point() else original
            actual = weights[name]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertNotEqual(actual.data_ptr(), original.data_ptr(), name)

    def test_low_vram_can_use_pageable_memory(self):
        module = torch.nn.Linear(2, 2)
        original_storage = module.weight.data_ptr()
        with patch.object(torch.Tensor, "pin_memory", side_effect=RuntimeError("pin failed")):
            InferenceRuntime._pin_for_upload(module)
        self.assertEqual(module.weight.data_ptr(), original_storage)

    def _runtime(self, **config):
        class Tokens:
            pad_token_id = 0

            def __init__(self):
                self.seen = []

            def encode(self, text):
                self.seen.append(text)
                return torch.ones(max(1, len(text.split())), dtype=torch.long)

        runtime = object.__new__(InferenceRuntime)

        runtime._infer_lock = threading.RLock()
        runtime.key = SimpleNamespace(
            model_device="cpu",
            model_precision="fp32",
            codec_device="cpu",
            codec_precision="fp32",
            low_vram=False,
        )
        runtime.codec_device = torch.device("cpu")
        runtime._select_lora_adapter = lambda *args, **kwargs: nullcontext()
        runtime.model = tiny_model(use_duration_predictor=True, **config).eval()
        runtime.model_cfg = runtime.model.cfg
        runtime.model_device = torch.device("cpu")
        runtime._model_dtype = torch.float32
        runtime.train_cfg = {"sampling": {"max_clip_frames": 200, "max_prefix_frames": 7}}
        runtime.defaults = replace(
            InferenceDefaults.from_train_config(runtime.train_cfg), max_text_len=512
        )
        runtime.tokenizer = Tokens()
        runtime.caption_tokenizer = Tokens()
        runtime.watermarker = SimpleNamespace(ready=False)
        runtime.codec = SimpleNamespace(
            sample_rate=50,
            decode_sample_rate=50,
            decode_hop_length=2,
            model=SimpleNamespace(hop_length=2),
            decode_latent=lambda z: z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1),
        )
        runtime._load_reference_latent = lambda *, batch_size, **kwargs: (
            torch.zeros(batch_size, 4, 4),
            torch.zeros(batch_size, 4, dtype=torch.bool),
        )
        return runtime

    def test_long_reference_text_matches_joined_batches_and_preserves_short_rows(self):
        for flow in ("rf_velocity", "meanflow"):
            runtime = self._runtime(flow_parameterization=flow)
            runtime.model.duration_log_frames = lambda c, ids: torch.log1p(
                c.text_mask.sum(1).float() * 4
            )
            sentences = ["one " * 29 + word + "." for word in ("red", "tan", "end")]
            req = SamplingRequest(
                text=" ".join(sentences), ref_wav="ref", seed=7, num_steps=1, trim_tail=False
            )
            short = replace(req, text="short", seconds=0.5)
            calls = []
            a, long, b = runtime.synthesize_batch(
                [short, req, short], step_callback=lambda i, n, calls=calls: calls.append((i, n))
            )
            torch.testing.assert_close(a.audio, b.audio)
            self.assertEqual(a.audio.shape[-1], 25)
            self.assertEqual(calls, [(0, 1), (1, 1)] * 2)
            pieces = runtime.synthesize_batch(
                [replace(req, text=t, seed=7 + i) for i, t in enumerate(sentences)]
            )
            pause = torch.zeros(1, 15)
            expected = torch.cat(
                [pieces[0].audio, pause, pieces[1].audio, pause, pieces[2].audio], 1
            )
            torch.testing.assert_close(long.audio, expected, rtol=0, atol=0)
            self.assertEqual(runtime.predict_seconds(req), expected.shape[-1] / 50)
            self.assertEqual(long.used_seed, 7)
            self.assertTrue(any("3 chunks" in m for m in long.messages))
            for options in ({"split_long_text": False}, {"seconds": 12}, {"max_seconds": 8}):
                self.assertEqual(runtime.synthesize(replace(req, **options)).audio.shape[-1], 400)

    def test_long_text_respects_resolved_rf_modes_and_per_chunk_seeds(self):
        for flow in ("rf_velocity", "meanflow"):
            runtime = self._runtime(flow_parameterization=flow)
            runtime.model.duration_log_frames = lambda c, ids: torch.log1p(
                c.text_mask.sum(1).float() * 4
            )
            req = SamplingRequest(
                text=("one " * 29 + "end. ") * 4,
                ref_wav="ref",
                seed=7,
                num_steps=1,
                trim_tail=False,
            )
            for field, mode in (
                ("speaker_uncond_mode", "noise"),
                ("cfg_guidance_mode", "alternating"),
            ):
                with (
                    self.subTest(flow=flow, field=field),
                    patch.object(runtime, "_generate", wraps=runtime._generate) as generate,
                ):
                    expected = runtime.synthesize(replace(req, **{field: mode}))
                    actual = runtime.synthesize(replace(req, **{field: f" {mode.upper()} "}))
                    batches = [[p.used_seed for p in c.args[0]] for c in generate.call_args_list]
                    groups = [[7, 8, 9, 10]] if flow == "meanflow" else [[7], [8], [9], [10]]
                    self.assertEqual(batches, groups * 2)
                    torch.testing.assert_close(actual.audio, expected.audio, rtol=0, atol=0)

    def test_long_text_reuses_speaker_embedding_for_both_split_triggers(self):
        runtime = self._runtime()
        runtime.model.duration_log_frames = lambda c, ids: torch.log1p(
            c.text_mask.sum(1).float() * 4
        )
        embedding = torch.randn(4, runtime.model_cfg.speaker_dim)
        for limit in (31, 512):
            req = SamplingRequest(
                text=("one " * 29 + "end. ") * 4,
                ref_embed="voice.speaker.safetensors",
                max_text_len=limit,
                num_candidates=2,
                num_steps=1,
                seed=7,
            )
            with (
                self.subTest(limit=limit),
                patch(
                    "irodori_tts.inference_runtime.load_speaker_inversion_payload",
                    return_value={"speaker_embedding": embedding},
                ) as load,
                patch.object(runtime, "_generate", wraps=runtime._generate) as generate,
            ):
                runtime.synthesize(req)
                load.assert_called_once_with(req.ref_embed)
                states = generate.call_args.kwargs["batch"]["speaker_state_override"]
                torch.testing.assert_close(states, embedding.expand(8, -1, -1))

    def test_long_voice_uses_first_latents_per_candidate_and_keeps_style(self):
        runtime = self._runtime()
        runtime.model.duration_log_frames = lambda c, ids: torch.log1p(
            c.text_mask.sum(1).float() * 4
        )
        req = SamplingRequest(
            text=("one " * 29 + "end. ") * 3,
            voice_caption="bright",
            style_caption="warm",
            num_candidates=2,
            num_steps=1,
            seed=3,
            trim_tail=False,
        )
        calls = []

        def generate(model, inputs, lengths, **options):
            result = generate_latents(model, inputs, lengths, **options)
            calls.append((inputs, options, result))
            return result

        with patch("irodori_tts.inference_runtime.generate_latents", side_effect=generate):
            result = runtime.synthesize(req)
        self.assertEqual(len(result.audios), 2)
        self.assertEqual([r.shape[-1] for r in result.audios], [750, 750])
        self.assertEqual(len(calls), 2)
        first, rest = calls
        self.assertEqual(rest[1]["seed"], [4, 100004, 5, 100005])
        self.assertTrue(first[0]["voice_mask"].any())
        self.assertFalse(rest[0]["voice_mask"].any())
        self.assertTrue(rest[0]["style_mask"].any())
        self.assertTrue(rest[0]["ref_mask"].any(1).all())
        self.assertGreater(rest[1]["guidance"].scale_speaker, 0)
        torch.testing.assert_close(rest[0]["ref_latent"], first[2].repeat(2, 1, 1))

    def test_overflow_retries_smaller_chunks_without_relaxing_caption_limits(self):
        runtime = self._runtime()
        runtime.model.duration_log_frames = lambda c, ids: torch.log1p(
            c.text_mask.sum(1).float() * 15
        )
        req = SamplingRequest(
            text="one two three four five six seven eight",
            max_text_len=2,
            num_steps=1,
            seed=2,
            trim_tail=False,
        )
        short = replace(req, text="one")
        a, b = runtime.synthesize_batch([req, short])
        self.assertGreater(a.audio.shape[-1], 8 * 15 * 2)
        self.assertEqual(b.audio.shape[-1], 30)
        with self.assertRaisesRegex(ValueError, "tokens outside"):
            runtime.synthesize(replace(req, split_long_text=False))
        with self.assertRaisesRegex(ValueError, "style"):
            runtime.synthesize(replace(req, style_caption="many words", max_style_len=1))
        with self.assertRaisesRegex(ValueError, "tag"):
            runtime.synthesize(replace(req, text="<slow>one two three</slow>"))
        with patch("irodori_tts.inference_runtime.MAX_TEXT_CHUNKS", 2):
            with self.assertRaisesRegex(ValueError, "2 chunks"):
                runtime.synthesize(req)

    def test_automatic_split_checks_scaled_frames_and_never_generates_for_prediction(self):
        runtime = self._runtime()
        runtime.model.duration_log_frames = lambda c, ids: torch.log1p(
            c.text_mask.sum(1).float() * 25
        )
        req = SamplingRequest(text="one two three four five six seven eight", seed=2, num_steps=1)
        with patch("irodori_tts.inference_runtime.generate_latents") as sample:
            self.assertEqual(runtime.predict_seconds(req), 8.0)
            self.assertGreater(runtime.predict_seconds(replace(req, duration_scale=1.1)), 8.0)
            self.assertEqual(runtime.predict_seconds(replace(req, seconds=9.0)), 8.0)
            sample.assert_not_called()

    def test_automatic_duration_reuses_the_transcript_and_encoded_conditions(self):
        for flow in ("rf_velocity", "meanflow"):
            with self.subTest(flow=flow):
                runtime = self._runtime(flow_parameterization=flow)
                req = SamplingRequest(
                    text="new words", style_caption="calm", seed=2, num_steps=2, trim_tail=False
                )
                with patch.object(
                    runtime.model, "encode_conditions", wraps=runtime.model.encode_conditions
                ) as encode:
                    automatic = runtime.synthesize(req)
                self.assertEqual(encode.call_count, 1)
                self.assertEqual(runtime.tokenizer.seen, ["new words"])
                seconds = runtime.predict_seconds(req)
                fixed = runtime.synthesize(replace(req, seconds=seconds))
                torch.testing.assert_close(automatic.audio, fixed.audio, rtol=0, atol=0)

    def test_condition_uploads_block_only_on_mps(self):
        runtime = self._runtime()
        runtime._can_replay = False
        plan = SimpleNamespace(
            req=SamplingRequest(text="one", style_caption="calm"), speaker_inputs=None
        )
        for device, non_blocking in (("mps", False), ("cuda", True), ("xpu", True), ("cpu", True)):
            with self.subTest(device=device):
                runtime.model_device = torch.device(device)
                batch = {
                    "text_ids": torch.tensor([[1]]),
                    "text_mask": torch.tensor([[True]]),
                    "style_ids": torch.tensor([[2]]),
                    "style_mask": torch.tensor([[True]]),
                }
                with (
                    patch.object(torch.Tensor, "to") as upload,
                    patch.object(runtime.model, "encode_conditions"),
                ):
                    runtime._encode_conditions(batch, plan)
                self.assertEqual(upload.call_count, len(batch))
                for transfer in upload.call_args_list:
                    self.assertEqual(transfer.kwargs["non_blocking"], non_blocking)

    def test_absent_conditions_keep_their_masked_shape_without_running_encoders(self):
        runtime = self._runtime()
        req = SamplingRequest(
            text="plain speech", seconds=0.8, num_steps=1, seed=11, trim_tail=False
        )
        model = runtime.model
        with (
            patch.object(model, "encode_prefix", wraps=model.encode_prefix) as prefix,
            patch.object(
                model.speaker_encoder, "forward", wraps=model.speaker_encoder.forward
            ) as speaker,
            patch.object(
                model.pretrained_caption_backbone,
                "forward",
                wraps=model.pretrained_caption_backbone.forward,
            ) as caption,
            patch(
                "irodori_tts.inference_runtime.generate_latents", wraps=generate_latents
            ) as sample,
        ):
            out = runtime.synthesize(req)
        prefix.assert_not_called()
        speaker.assert_not_called()
        caption.assert_not_called()
        self.assertEqual(out.audio.shape, (1, 40))
        inputs = sample.call_args.args[1]
        actual = sample.call_args.kwargs["conditions"]
        with torch.inference_mode():
            expected = model.encode_conditions(inputs)
        for name in ("voice", "style", "speaker", "prefix"):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
            self.assertTrue(
                torch.equal(getattr(actual, name + "_mask"), getattr(expected, name + "_mask"))
            )

    def test_tail_trimming_groups_only_matching_requests_and_respects_row_lengths(self):
        runtime = self._runtime()
        req = SamplingRequest(text="one", tail_window_size=2)
        requests = [req, req, replace(req, trim_tail=False), replace(req, tail_window_size=3), req]
        plans = [
            SimpleNamespace(req=r, target_samples=n)
            for r, n in zip(requests, (12, 5, 12, 12, 9), strict=True)
        ]
        latents = torch.ones(5, 6, 4, dtype=torch.bfloat16)
        latents[0, 2:4] = 0
        latents[1, 3:] = 0
        latents[2, 1:] = 0
        latents[3, 1:3] = 0
        latents[3, 4:] = 0
        latents[4] = 0
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            self.assertEqual(runtime._kept_samples(plans, latents.to(device)), [4, 5, 12, 8, 9])

    def test_duration_batch_preserves_candidate_groups_and_per_request_limits(self):
        runtime = self._runtime()
        first = SamplingRequest(
            text="two words",
            num_candidates=2,
            duration_scale=1.2,
            num_steps=1,
            trim_tail=False,
            seed=9,
        )
        manual = replace(first, text="fixed", seconds=0.6, num_candidates=1)
        last = replace(first, text="one", num_candidates=1, max_seconds=1.25)
        with patch.object(
            runtime.model,
            "duration_log_frames",
            return_value=torch.log1p(torch.tensor([20.0, 30.0, 40.0])),
        ) as predict:
            results = runtime.synthesize_batch([first, manual, last])
        predict.assert_called_once()
        self.assertEqual(predict.call_args.args[0].text_mask.sum(1).tolist(), [2, 2, 1])
        self.assertEqual(
            [[audio.shape[-1] for audio in r.audios] for r in results], [[60, 60], [30], [62]]
        )
        self.assertEqual(
            ["predict_duration" in dict(r.stage_timings) for r in results], [True, False, True]
        )

    def test_batch_encodes_once_and_keeps_continuation_transcripts_separate(self):
        runtime = self._runtime()
        req = SamplingRequest(text="one", num_steps=1, trim_tail=False, seed=2)
        second = replace(req, text="two words", seed=3)
        with patch.object(
            runtime.model, "encode_conditions", wraps=runtime.model.encode_conditions
        ) as encode:
            runtime.synthesize_batch([req, second])
            encode.assert_called_once()
            with tempfile.TemporaryDirectory() as tmp:
                history = Path(tmp) / "history.pt"
                torch.save(torch.randn(4, 4), history)
                continuation = replace(
                    second, original_text="three old words ", continuation_latent=str(history)
                )
                runtime.synthesize_batch([req, continuation])
        self.assertEqual(
            [c.args[0]["text_mask"].sum(1).tolist() for c in encode.call_args_list],
            [[1, 2], [1, 2], [1, 5]],
        )

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
    def test_fast_decoder_batches_different_lengths_in_request_order(self):
        runtime = self._runtime()
        decoder = (
            LFMDecoder(
                latent_dim=4,
                dim=16,
                num_heads=2,
                num_kv_heads=1,
                num_layers=3,
                attention_layers=[1],
                upsample=1,
                n_fft=8,
                hop_length=2,
                sample_rate=50,
            )
            .cuda()
            .eval()
        )
        runtime.codec_device = torch.device("cuda")
        runtime.codec.model.decoder = decoder
        runtime.codec.decode_latent = lambda z: decoder(z.transpose(1, 2).cuda())
        requests = [
            SamplingRequest(text="one", seconds=s, seed=i, num_steps=1, trim_tail=False)
            for i, s in enumerate([0.9, 3.5, 1.2])
        ]
        # The longest row is 88 frames. Only two fit the 200-frame budget together.
        with patch.object(decoder, "decode_frames", wraps=decoder.decode_frames) as decode:
            results = runtime.synthesize_batch(requests)
        self.assertEqual([c.args[0].shape[0] for c in decode.call_args_list], [2, 1])
        self.assertEqual([r.audio.shape[-1] for r in results], [45, 175, 60])
        for req, result in zip(requests, results, strict=True):
            expected = runtime.synthesize(req)
            torch.testing.assert_close(result.audio, expected.audio, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10),
        "requires Hopper or datacenter Blackwell",
    )
    @torch.inference_mode()
    def test_dacvae_replay_isolates_padded_rows_and_refreshes_inputs(self):
        precisions = [("fp16", torch.float16), ("bf16", torch.bfloat16)]
        if torch.cuda.get_device_capability()[0] == 10:
            precisions.append(("mxfp8", torch.float16))
        for precision, dtype in precisions:
            with self.subTest(precision=precision):
                self._check_dacvae_replay(precision, dtype)

    def _check_dacvae_replay(self, precision, dtype):
        runtime = self._runtime()
        runtime.key = RuntimeKey("tiny", "cuda", codec_device="cuda", codec_precision=precision)
        runtime.model_device = runtime.codec_device = torch.device("cuda")
        runtime.model.cuda()
        runtime._can_replay = True
        runtime._velocity_graphs = runtime._packed_projections = None
        decoder = torch.nn.Sequential(
            torch.nn.Conv1d(4, 4, 3, padding=1), torch.nn.ConvTranspose1d(4, 1, 2, stride=2)
        ).to("cuda", dtype)
        runtime.codec.model.decoder = decoder
        runtime.codec.decode_latent = lambda z: decoder(z.transpose(1, 2))
        # Blackwell groups consecutive equal-length clips; Hopper replays single rows.
        lengths = [60, 60, 27, 60, 60, 27, 60, 60]
        clips = torch.randn(len(lengths), max(lengths), 4, device="cuda", dtype=dtype)

        def decode(x, enabled):
            req = SamplingRequest(
                text="input", trim_tail=False, rf_cuda_graph=enabled, mf_cuda_graph=enabled
            )
            plans = [
                SimpleNamespace(
                    req=req,
                    num_candidates=1,
                    decode_mode="batch",
                    history_latent=[],
                    target_frames=n,
                    target_samples=2 * n - i % 2,
                    stage_timings=[],
                )
                for i, n in enumerate(lengths)
            ]
            return [
                audio for _, (audio,) in runtime._decode_requests(plans, x, log_fn=lambda _: None)
            ]

        with torch.backends.cudnn.flags(enabled=True, deterministic=True):
            expected = decode(clips, False)
            changed = decode(-clips, False)
        self.assertIsNone(runtime._velocity_graphs)
        original = decode(clips, True)
        torch.testing.assert_close(original, expected, atol=0, rtol=0)
        torch.testing.assert_close(decode(-clips, True), changed, atol=0, rtol=0)
        torch.testing.assert_close(decode(clips, True), original, atol=0, rtol=0)
        self.assertEqual(len(runtime._velocity_graphs.decoders), 2)

    def test_continuation_and_duration_inputs_of_a_request(self):
        runtime = self._runtime()
        # Force 25 frames; inspect that the predictor is called on the additional
        # text while diffusion receives the full transcript.
        runtime.model.duration_log_frames = lambda conditions, text_ids: torch.log1p(
            torch.tensor([25.0])
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "original.pt"
            torch.save(torch.randn(20, 4), path)
            req = SamplingRequest(
                text="new words",
                original_text="old words ",
                continuation_latent=str(path),
                voice_caption="low",
                style_caption="calm",
                num_steps=1,
                seed=2,
            )
            progress = []
            result = runtime.synthesize(
                req,
                log_fn=lambda _: None,
                step_callback=lambda done, total: progress.append((done, total)),
            )
            self.assertEqual(progress, [(0, 1), (1, 1)])
            self.assertEqual(result.audio.shape, (1, 50))
            # The predicted length is the one synthesis uses: 25 frames of 2 samples at
            # 50 Hz, then the same scale and bounds.
            self.assertEqual(runtime.predict_seconds(req), 1.0)
            with (
                patch.object(runtime.key, "low_vram", True),
                patch.object(runtime, "_use_weights") as use_weights,
            ):
                self.assertEqual(runtime.predict_seconds(req), 1.0)
                self.assertEqual(use_weights.call_args_list, [call("model"), call(None)])
            self.assertEqual(runtime.predict_seconds(replace(req, duration_scale=1.2)), 1.2)
            self.assertEqual(runtime.predict_seconds(replace(req, max_seconds=0.5)), 0.5)
            self.assertEqual(runtime.predict_seconds(replace(req, seconds=0.6)), 0.6)
            self.assertIn("new words", runtime.tokenizer.seen)
            self.assertIn("old words new words", runtime.tokenizer.seen)
            self.assertTrue(torch.isfinite(result.audio).all())
            for seconds in (None, 2.0):
                capped = runtime.synthesize(
                    replace(req, seconds=seconds, max_seconds=0.5, trim_tail=False)
                )
                # The 0.5-second limit falls halfway through a codec frame.
                self.assertEqual(capped.audio.shape, (1, 25))
            # Generation is one pass: the limit is the training clip length
            # (200 frames of 2 samples at 50 Hz), and a larger request cannot raise it.
            plan = runtime._plan_request(replace(req, seconds=31), log_fn=lambda _: None)
            self.assertEqual(plan.max_seconds, 8.0)
            plan = runtime._plan_request(replace(req, max_seconds=60), log_fn=lambda _: None)
            self.assertEqual(plan.max_seconds, 8.0)
            # A continuation keeps one second (min_frames) of the budget for history.
            long = runtime.synthesize(replace(req, seconds=31, trim_tail=False))
            self.assertEqual(long.audio.shape, (1, 350))
            self.assertTrue(any("clamped" in message for message in long.messages))
            whole = runtime.synthesize(
                replace(
                    req, seconds=31, trim_tail=False, continuation_latent=None, original_text=None
                )
            )
            self.assertEqual(whole.audio.shape, (1, 400))
            # A decoder at half the encoder's rate: one sample per frame at 25 Hz. Lengths
            # in seconds and frames stay, lengths in samples follow the decoder, also for
            # the second of history that a continuation is decoded with.
            half_rate = SimpleNamespace(
                **{
                    **vars(runtime.codec),
                    "decode_sample_rate": 25,
                    "decode_hop_length": 1,
                    "decode_latent": lambda z: z[:, :, :1].transpose(1, 2),
                }
            )
            with patch.object(runtime, "codec", half_rate):
                slow = runtime.synthesize(req)
                self.assertEqual((slow.sample_rate, slow.audio.shape), (25, (1, 25)))
                self.assertEqual(runtime.predict_seconds(req), 1.0)
                capped = runtime.synthesize(replace(req, max_seconds=0.5, trim_tail=False))
                self.assertEqual(capped.audio.shape, (1, 12))
                long = runtime.synthesize(replace(req, seconds=31, trim_tail=False))
                self.assertEqual(long.audio.shape, (1, 175))
            requests = [
                replace(
                    req,
                    original_text="昨日は雨。",
                    text="今日は晴れ。",
                    seconds=0.6,
                    trim_tail=False,
                ),
                replace(
                    req,
                    original_text="Hello",
                    text=" world.",
                    seconds=1.1,
                    num_candidates=2,
                    trim_tail=False,
                ),
            ]
            progress.clear()
            results = runtime.synthesize_batch(
                requests,
                log_fn=lambda _: None,
                step_callback=lambda done, total: progress.append((done, total)),
            )
            self.assertEqual(progress, [(0, 1), (1, 1)])
            self.assertEqual(results[0].audio.shape, (1, 30))
            self.assertEqual(len(results[1].audios), 2)
            self.assertEqual(results[1].audio.shape, (1, 55))
            self.assertIn("昨日は雨。今日は晴れ。", runtime.tokenizer.seen)
            self.assertIn("Hello world.", runtime.tokenizer.seen)
            tagged = replace(
                req,
                text="[Happy;...]<slow>Ｎｅｗ words！</slow>[n]",
                original_text="[hesitant...]Ｏｌｄ words？",
                trim_tail=False,
            )
            runtime.synthesize(tagged, log_fn=lambda _: None)
            normalized = "[Happy;...]<slow>New words!</slow>[n]"
            self.assertIn(normalized, runtime.tokenizer.seen)
            self.assertIn("[hesitant...]Old words?" + normalized, runtime.tokenizer.seen)
            runtime.tokenizer.seen.clear()
            runtime.synthesize(
                replace(tagged, continuation_latent=None, original_text=None),
                log_fn=lambda _: None,
            )
            self.assertIn(normalized, runtime.tokenizer.seen)
            split = replace(tagged, seconds=0.6, cfg_scale_tag=5.0)
            plain = replace(req, seconds=1.1, cfg_scale_tag=5.0)
            runtime.tokenizer.seen.clear()
            with patch.object(
                runtime.model, "encode_text", wraps=runtime.model.encode_text
            ) as encode:
                runtime.synthesize_batch([plain, split])
                self.assertEqual([call.args[0].shape[0] for call in encode.call_args_list], [2, 1])
            self.assertIn("Old words?New words!", runtime.tokenizer.seen)
            # The default tag interval starts after text, so even the text scale
            # needs the tag-drop branch (tags get no guidance until t=0.7).
            for later in (
                replace(split, cfg_scale_tag=DEFAULT_TAG_SCALE),
                replace(split, cfg_scale_tag=3),
            ):
                with patch.object(
                    runtime.model,
                    "encode_text",
                    wraps=runtime.model.encode_text,
                ) as encode:
                    runtime.synthesize(later)
                    self.assertEqual(encode.call_count, 2)
            for unchanged in (
                replace(split, cfg_scale_tag=3, cfg_min_t_tag=0.5),
                plain,
                replace(plain, original_text=None, continuation_latent=None, text="[laugh]"),
            ):
                runtime.tokenizer.seen.clear()
                with patch.object(
                    runtime.model,
                    "encode_text",
                    wraps=runtime.model.encode_text,
                ) as encode:
                    runtime.synthesize(unchanged)
                    self.assertEqual(encode.call_count, 1)
                self.assertNotIn("Old words?New words!", runtime.tokenizer.seen)
            # Effective condition availability is part of the batch contract.
            # Otherwise the first row can disable speaker CFG for later rows,
            # or alternating CFG can change when another row adds a caption.
            self.assertEqual(
                batch_compatibility_key(plain),
                batch_compatibility_key(replace(plain, cfg_scale_tag=DEFAULT_TAG_SCALE)),
            )
            with patch(
                "irodori_tts.inference_runtime.generate_latents", wraps=generate_latents
            ) as sample:
                runtime.synthesize_batch([plain, replace(plain, cfg_scale_tag=0)])
                self.assertEqual(sample.call_args.kwargs["guidance"].scale_tag, DEFAULT_TAG_SCALE)
                self.assertNotIn("untagged_ids", sample.call_args.args[1])
                # Voice, style and tag guidance start later than text by default.
                runtime.synthesize(plain)
                guidance = sample.call_args.kwargs["guidance"]
                self.assertEqual(
                    [guidance.min_t_voice, guidance.min_t_style, guidance.min_t_tag],
                    [0.7, 0.7, 0.7],
                )
            for pair in (
                [replace(plain, cfg_scale_tag=0), split],
                [split, replace(plain, cfg_scale_tag=DEFAULT_TAG_SCALE)],
            ):
                runtime.synthesize_batch(pair)
            with self.assertRaisesRegex(ValueError, "cannot share a batch"):
                runtime.synthesize_batch([split, replace(split, cfg_scale_tag=4)])
            for incompatible in (
                replace(requests[0], ref_latent="reference.pt"),
                replace(requests[0], voice_caption=None, cfg_guidance_mode="alternating"),
                replace(requests[0], style_caption=None, cfg_guidance_mode="alternating"),
            ):
                base = replace(requests[0], cfg_guidance_mode=incompatible.cfg_guidance_mode)
                with self.assertRaisesRegex(ValueError, "cannot share a batch"):
                    runtime.synthesize_batch([base, incompatible])

            for key, value in (
                ("ref_wav", "ref.wav"),
                ("ref_wavs", ["ref.wav"]),
                ("ref_latent", "ref.pt"),
                ("ref_latents", ["ref.pt"]),
                ("ref_embed", "speaker.safetensors"),
            ):
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(
                        ValueError, "voice_caption cannot be combined with a speaker reference"
                    ),
                ):
                    runtime.synthesize(replace(req, **{key: value}))

            # The runtime accepts references shorter than one speaker patch,
            # rather than rejecting them before the partial-patch encoder runs.
            for length in (1, 3):
                runtime._load_reference_latent = lambda length=length, **kwargs: (
                    torch.ones(kwargs["batch_size"], length, 4),
                    torch.ones(kwargs["batch_size"], length, dtype=torch.bool),
                )
                result = runtime.synthesize(
                    replace(req, voice_caption=None, ref_latent="short-reference.pt", seconds=0.2)
                )
                self.assertTrue(torch.isfinite(result.audio).all())

    @torch.no_grad()
    def test_reference_latents_must_hold_frames(self):
        runtime = object.__new__(InferenceRuntime)
        runtime.model = tiny_model()
        runtime.model_cfg = runtime.model.cfg
        runtime.model_device = torch.device("cpu")
        runtime._model_dtype = torch.float32
        runtime.defaults = InferenceDefaults.from_train_config(None)
        runtime.codec = SimpleNamespace(
            sample_rate=50,
            decode_sample_rate=50,
            decode_hop_length=2,
            model=SimpleNamespace(hop_length=2),
        )

        def load(*shapes, **options):
            paths = []
            for index, shape in enumerate(shapes):
                paths.append(str(Path(tmp) / f"{index}.pt"))
                torch.save(torch.randn(shape), paths[-1])
            request = SamplingRequest(text="a", ref_latents=paths, **options)
            return runtime._load_reference_latent(
                req=request, batch_size=2, messages=[], uses_speaker=True
            )

        with tempfile.TemporaryDirectory() as tmp:
            # Zero frames in either layout, alone or next to a usable reference.
            for shapes in (((0, 4),), ((4, 0),), ((1, 0, 4),), ((6, 4), (0, 4))):
                with self.subTest(shapes), self.assertRaisesRegex(ValueError, "latent is empty"):
                    load(*shapes)
            # The shortest reference and the tightest length cap still leave one frame.
            for shapes, options, frames in (
                (((1, 4),), {}, 1),
                (((6, 4), (3, 4)), {}, 9),
                (((6, 4), (3, 4)), {"max_ref_seconds": 0.001}, 1),
            ):
                latent, mask = load(*shapes, **options)
                self.assertEqual(latent.shape, (2, frames, 4))
                self.assertTrue(mask.all())


class RequestValidationTests(unittest.TestCase):
    def test_short_rf_schedule_is_opt_in(self):
        def schedule(meanflow=False, **kwargs):
            return resolve_schedule(SamplingRequest(text="test", **kwargs), is_meanflow=meanflow)

        self.assertEqual(schedule(), (40, "linear"))
        self.assertEqual(schedule(rf_cuda_graph=False), (40, "linear"))
        self.assertEqual(schedule(num_steps=24), (24, "linear"))
        self.assertEqual(schedule(t_schedule_mode="sway"), (40, "sway"))
        self.assertEqual(schedule(t_schedule_mode="nonuniform"), (24, "nonuniform"))
        self.assertEqual(schedule(meanflow=True), (4, "linear"))

    def test_reference_cap_must_be_finite(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_ref_seconds"):
                check_condition_inputs(SamplingRequest(text="a", max_ref_seconds=value))
        # None is the checkpoint's cap, a value <= 0 no cap.
        for value in (None, 0, -1.0, 12.5):
            check_condition_inputs(SamplingRequest(text="a", max_ref_seconds=value))

    def test_token_limits_default_to_the_checkpoint_and_must_be_positive(self):
        defaults = {"default_text": 10, "default_voice": 20, "default_style": 30}
        self.assertEqual(resolve_token_limits(SamplingRequest(text="a"), **defaults), (10, 20, 30))
        request = SamplingRequest(text="a", max_text_len=1, max_voice_len=2, max_style_len=3)
        self.assertEqual(resolve_token_limits(request, **defaults), (1, 2, 3))
        for name in ("max_text_len", "max_voice_len", "max_style_len"):
            for value in (0, -1):
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaisesRegex(ValueError, f"{name} must be > 0, got {value}"),
                ):
                    resolve_token_limits(SamplingRequest(text="a", **{name: value}), **defaults)

    def test_every_name_of_the_base_model_gives_the_same_batch_key(self):
        base = batch_compatibility_key(SamplingRequest(text="a"))
        for name in ("none", " None ", "", "base", "off"):
            with self.subTest(name=name):
                request = SamplingRequest(text="a", lora_adapter=name)
                self.assertIsNone(request.lora_adapter_dir)
                self.assertEqual(batch_compatibility_key(request), base)
        adapter = SamplingRequest(text="a", lora_adapter=" adapters/a ")
        self.assertEqual(adapter.lora_adapter_dir, "adapters/a")
        self.assertNotEqual(batch_compatibility_key(adapter), base)
