"""The inference runtime: a loaded model, tokenizer and codec that turn requests into audio.

    runtime = InferenceRuntime.from_key(RuntimeKey(checkpoint=path, model_device="cuda"))
    result = runtime.synthesize(SamplingRequest(text="..."))
    save_wav("out.wav", result.audio, result.sample_rate)

A call goes through four steps (:meth:`InferenceRuntime.synthesize_batch`):

1. plan: check each request and resolve its defaults (``request.RequestPlan``);
2. prepare: tokenize, load the speaker reference and the continuation audio, and fix the
   target length, from the request or from the Duration Predictor;
3. generate: one sampler run for all rows of the batch (``generation.generate_latents``);
4. finish: decode each candidate, trim its tail and watermark it.

Lengths are counted in three units: seconds of audio, codec latent frames
(``codec.FRAMES_PER_SECOND`` per second) and audio samples (``hop_length`` per frame).
"""

from __future__ import annotations

import hashlib
import math
import secrets
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

import torch

from .audio_io import find_flattening_points, save_wav
from .checkpoint import (
    InferenceDefaults,
    build_model,
    download_hf_checkpoint,
    load_checkpoint,
    load_tokenizer,
    meanflow_supports_voice_caption,
)
from .codec import FRAMES_PER_SECOND, DACVAECodec
from .conditions import Conditions
from .config import ModelConfig
from .dataset import pad_latents
from .devices import (
    QK_PRECISIONS,
    default_runtime_device,
    elapsed_seconds,
    list_available_runtime_devices,
    list_available_runtime_precisions,
    move_module,
    release_device_memory,
    resolve_runtime_device,
    resolve_runtime_dtype,
    start_timer,
    supports_triton_kernels,
)
from .generation import generate_latents
from .guidance import DEFAULT_TAG_SCALE
from .kernels.flash import is_hopper, prefer_flash_attention
from .lfm_decoder import LFMDecoder
from .lora import apply_lora_in_place, is_lora_adapter_dir, load_lora_adapter
from .model import TextToLatentRFDiT
from .quantization.torchao import is_torchao_quantized_state_dict
from .reference import (
    ReferenceWavCache,
    load_continuation_latent,
    load_reference_latents,
    max_reference_frames,
    reference_paths,
)
from .request import (
    RequestPlan,
    SamplingRequest,
    SamplingResult,
    batch_compatibility_key,
    check_batch_compatible,
    check_condition_inputs,
    conditioning_text,
    resolve_decode_options,
    resolve_duration_bounds,
    resolve_guidance,
    resolve_noise_options,
    resolve_schedule,
    resolve_speaker_kv_options,
    resolve_text,
    resolve_token_limits,
    shared_tag_scale,
)
from .speaker_inversion import load_speaker_inversion_payload, speaker_inversion_batch_tensors
from .text_normalization import split_long_text
from .token_split import SPLIT_TOKENIZER_REPO
from .tokenizer import (
    PretrainedTextTokenizer,
    TranscriptTooLong,
    encode_strict,
    encode_text_conditions,
)
from .velocity_graphs import VelocityGraphs
from .watermark import SilentCipherWatermarker

__all__ = [
    "InferenceRuntime",
    "RuntimeKey",
    "SamplingRequest",
    "SamplingResult",
    "batch_compatibility_key",
    "clear_cached_runtime",
    "default_runtime_device",
    "download_hf_checkpoint",
    "get_cached_runtime",
    "list_available_runtime_devices",
    "list_available_runtime_precisions",
    "save_wav",
]

LogFn = Callable[[str], None]
CHUNK_PAUSE_SECONDS = 0.3
MAX_TEXT_CHUNKS = 512
# Bound the sampling batch independently of the length of a reading.
MAX_CHUNK_ROWS = 12


@dataclass(frozen=True)
class RuntimeKey:
    """Everything that decides what a runtime loads; equal keys can share one runtime.

    ``checkpoint`` is a local ``.safetensors`` or ``.pt`` path (see
    :func:`download_hf_checkpoint` for a Hugging Face source). Devices are names such as
    ``cuda``, ``cuda:1``, ``mps``, ``xpu`` or ``cpu``. FP16 requires CUDA.
    """

    checkpoint: str
    model_device: str
    codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    model_precision: str = "fp32"
    codec_device: str = "cpu"
    codec_precision: str = "fp32"
    codec_deterministic_encode: bool = True
    codec_deterministic_decode: bool = True
    # Split the words that v5 misreads as one token in reading text (see token_split.py). No
    # effect for a checkpoint with another tokenizer than the one the words are listed for.
    split_rare_tokens: bool = False
    low_vram: bool = False
    pin_memory: bool = True
    model_fp16_accum: bool = True
    decoder_fp16_accum: bool = False
    model_deterministic: bool = True
    attention_precision: str = "auto"


def _right_pad_cat(tensors: list[torch.Tensor | None]) -> torch.Tensor | None:
    """Right-pad along dim 1 with zeros (False for masks) and concatenate along dim 0."""
    if tensors[0] is None:
        return None
    if tensors[0].ndim < 2:
        return torch.cat(tensors, dim=0)
    width = max(t.shape[1] for t in tensors)
    if all(t.shape[1] == width for t in tensors):
        return torch.cat(tensors)
    return torch.cat(
        [
            torch.nn.functional.pad(t, (0, 0) * (t.ndim - 2) + (0, width - t.shape[1]))
            if t.shape[1] < width
            else t
            for t in tensors
        ]
    )


def _collate(batches: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if len(batches) == 1:
        return batches[0]
    return {key: _right_pad_cat([batch[key] for batch in batches]) for key in batches[0]}


def _record_stage(
    plans: Sequence[RequestPlan], name: str, seconds: float, log_fn: LogFn, *, detail: str = ""
) -> None:
    """Add a finished stage to the timings of every plan it served, and log it once."""
    for plan in plans:
        plan.stage_timings.append((name, seconds))
    log_fn(f"[runtime] {name}{detail}: {seconds * 1000.0:.1f} ms")


class InferenceRuntime:
    """A model, its tokenizer and a codec on their devices, ready to synthesize.

    Build one with :meth:`from_key` (or share one through :func:`get_cached_runtime`) and
    call :meth:`synthesize` or :meth:`synthesize_batch`. Calls are serialized by a lock, so
    a runtime can be used from several threads.
    """

    def __init__(
        self,
        *,
        key: RuntimeKey,
        model_cfg: ModelConfig,
        train_cfg: dict | None,
        model: TextToLatentRFDiT,
        tokenizer: PretrainedTextTokenizer,
        codec: DACVAECodec,
    ) -> None:
        """``train_cfg`` is the ``train_config`` of ``checkpoint.load_checkpoint``; the
        limits of requests default to its values (``checkpoint.InferenceDefaults``)."""
        self.key = key
        self.model_device = resolve_runtime_device(key.model_device)
        self.codec_device = resolve_runtime_device(key.codec_device)
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.model = model
        # Captions always use the tokenizer as trained; reading text can split listed words.
        self.caption_tokenizer = tokenizer
        self._infer_lock = threading.Lock()
        self.set_split_rare_tokens(key.split_rare_tokens)
        self.codec = codec
        self._host_parameters: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        if key.low_vram:
            if self.model_device.type == "cuda":
                self.model.cpu()
                if key.pin_memory:
                    with torch.cuda.device(self.model_device):
                        self._pin_for_upload(self.model)
            if self.codec_device.type == "cuda":
                self.codec.park_weights()
                if key.pin_memory:
                    with torch.cuda.device(self.codec_device):
                        self._pin_for_upload(self.codec.model)
            self._release_cuda_cache()
        self.defaults = InferenceDefaults.from_train_config(train_cfg)
        self.watermarker = SilentCipherWatermarker(device=str(self.codec_device))
        self._active_weights: str | None = None
        self._model_dtype = next(self.model.parameters()).dtype
        # Adapter directory -> name of the adapter once it is loaded into the model.
        self._lora_adapter_names: dict[str, str] = {}
        self._graph_adapter: str | None = None
        self._base_weights: dict[torch.Tensor, torch.Tensor] = {}
        self._adapters_disabled = False
        self._reference_wavs = ReferenceWavCache()
        self._packed_projections = None
        self._velocity_graphs: VelocityGraphs | None = None
        self._can_replay = (
            not key.low_vram
            and self._model_dtype in (torch.float16, torch.bfloat16, torch.float32)
            and supports_triton_kernels(self.model_device)
            and not is_torchao_quantized_state_dict(self.model.state_dict())
            and (model_cfg.model_dim // model_cfg.num_heads) in (8, 16, 32, 64, 128)
        )

    # ------------------------------------------------------------------------ loading

    @classmethod
    def from_key(cls, key: RuntimeKey) -> InferenceRuntime:
        """Load the checkpoint, its tokenizer and the codec that ``key`` names."""
        model_device = resolve_runtime_device(key.model_device)
        codec_device = resolve_runtime_device(key.codec_device)
        if key.low_vram and model_device.type != "cuda" and codec_device.type != "cuda":
            raise ValueError("low_vram requires a CUDA model or codec device")
        model_dtype = resolve_runtime_dtype(precision=key.model_precision, device=model_device)
        codec_dtype = resolve_runtime_dtype(precision=key.codec_precision, device=codec_device)

        mx_model = key.model_precision == "mxfp8"
        mx_codec = key.codec_precision == "mxfp8"
        if key.attention_precision not in QK_PRECISIONS:
            raise ValueError(f"Expected attention_precision in {QK_PRECISIONS}")
        if key.low_vram and (mx_model or mx_codec):
            raise ValueError("MX weights must stay on the GPU. Disable low-VRAM mode.")
        if mx_model and Path(key.checkpoint).suffix.lower() != ".safetensors":
            raise ValueError(f"{key.model_precision} inference requires a packed model.safetensors")
        checkpoint = load_checkpoint(key.checkpoint)
        offload_model = key.low_vram and model_device.type == "cuda"
        projections = None
        if mx_model or any(name.startswith("_packed.") for name in checkpoint.state):
            from .checkpoint import read_safetensors_metadata
            from .packed_weights import check_header, projection_views

            check_header(
                read_safetensors_metadata(key.checkpoint),
                "model",
                model_dtype,
                mx_precision=key.model_precision if mx_model else None,
            )
            if not mx_model:
                checkpoint, projections = projection_views(
                    checkpoint, torch.device("cpu") if offload_model else model_device, model_dtype
                )
        if (
            offload_model
            and not key.pin_memory
            and model_dtype in (torch.float16, torch.bfloat16)
            and not is_torchao_quantized_state_dict(checkpoint.state)
            and any(t.dtype == torch.float32 for t in checkpoint.state.values())
        ):
            # Release the FP32 weights before allocating the model. Even a small integer
            # buffer can keep the entire safetensors mapping committed on Windows.
            checkpoint = checkpoint._replace(
                state={
                    name: tensor.to(dtype=model_dtype, copy=True)
                    if tensor.is_floating_point()
                    else tensor.clone()
                    for name, tensor in checkpoint.state.items()
                }
            )
        load_device = torch.device("cpu") if offload_model else model_device
        if mx_model:
            from .mx_weights import load_model

            model, projections = load_model(checkpoint, load_device, key.attention_precision)
        else:
            model = move_module(build_model(checkpoint), device=load_device, dtype=model_dtype)
        if (
            model_dtype in (torch.float16, torch.bfloat16)
            and not offload_model
            and supports_triton_kernels(model_device)
            and not is_torchao_quantized_state_dict(checkpoint.state)
        ):
            from .conditioning_graphs import FusedLatentEncoder
            from .packed_weights import join_projections

            if projections is None:
                projections = join_projections(model.blocks)
            if mx_model or not prefer_flash_attention(model_device):
                for name in ("speaker_encoder", "prefix_encoder"):
                    encoder = getattr(model, name)
                    if encoder.head_dim == 64:
                        setattr(model, name, FusedLatentEncoder(encoder))
        model.eval()
        model_cfg = model.cfg
        tokenizer = load_tokenizer(key.checkpoint, model_cfg)
        codec = DACVAECodec.load(
            repo_id=key.codec_repo,
            device=str(codec_device),
            dtype=codec_dtype,
            deterministic_encode=bool(key.codec_deterministic_encode),
            deterministic_decode=bool(key.codec_deterministic_decode),
            decoder_fp16_accum=key.decoder_fp16_accum,
            mx_precision=key.codec_precision if mx_codec else None,
        )
        if model_cfg.latent_dim != codec.latent_dim:
            raise ValueError(
                f"Latent dimension mismatch: checkpoint latent_dim={model_cfg.latent_dim} but codec latent_dim={codec.latent_dim}. "
                "Use a compatible codec/checkpoint pair."
            )
        runtime = cls(
            key=key,
            model_cfg=model_cfg,
            train_cfg=checkpoint.train_config,
            model=model,
            tokenizer=tokenizer,
            codec=codec,
        )
        if not offload_model:
            runtime._packed_projections = projections
        return runtime

    def set_split_rare_tokens(self, enabled: bool) -> None:
        """Turn ``RuntimeKey.split_rare_tokens`` on or off; the loaded weights stay as they are."""
        enabled = bool(enabled)
        tokenizer = self.caption_tokenizer
        if enabled and self.model_cfg.text_tokenizer_repo == SPLIT_TOKENIZER_REPO:
            tokenizer = tokenizer.with_rare_token_split()
        with self._infer_lock:
            self.tokenizer = tokenizer
            self.key = replace(self.key, split_rare_tokens=enabled)

    def unload(self) -> None:
        """Drop the model, tokenizer and codec and release their device memory. The runtime
        cannot be used afterwards."""
        self._velocity_graphs = None
        self._packed_projections = None
        self._base_weights.clear()
        del self.model
        del self.tokenizer
        del self.caption_tokenizer
        del self.codec
        release_device_memory(self.model_device, self.codec_device)

    # ------------------------------------------------------------------ small helpers

    @staticmethod
    def _pin_for_upload(module: torch.nn.Module) -> None:
        for param in module.parameters():
            # Tensor subclasses can wrap several storages; assigning .data does not
            # replace those storages as it does for an ordinary Parameter.
            if type(param) is not torch.nn.Parameter:
                continue
            try:
                pinned = param.detach().pin_memory()
            except RuntimeError:
                # Page-locked RAM is optional; the remaining weights can use ordinary RAM.
                break
            param.data = pinned

    @torch.inference_mode(False)
    def _use_weights(self, component: str | None) -> None:
        """Only the current phase needs weights on CUDA. Called under the inference lock."""
        if not self.key.low_vram or component == self._active_weights:
            return
        # Inference leaves parameters untouched. Reattach their host storage instead of
        # transferring the same bytes back. Mutable buffers still follow the usual move.
        for param, host in self._host_parameters:
            param.data = host
        self._host_parameters.clear()
        if self._active_weights == "model":
            self.model.cpu()
        elif self._active_weights == "codec":
            self.codec.park_weights()
        if self._active_weights is not None:
            previous = self.model_device if self._active_weights == "model" else self.codec_device
            with torch.cuda.device(previous):
                torch.cuda.empty_cache()
        self._active_weights = None
        if component is not None:
            device = self.model_device if component == "model" else self.codec_device
            if device.type == "cuda":
                # Record ownership before transfer so a partial move is also unwound.
                self._active_weights = component
                module = self.model if component == "model" else self.codec.model
                # torchao wrappers must use their own device-transfer dispatch. Their
                # detach/to operations also require version counters (inference mode off).
                self._host_parameters = [
                    (p, p.detach()) for p in module.parameters() if type(p) is torch.nn.Parameter
                ]
                module.to(device, non_blocking=True)

    @contextmanager
    def _offload_after_request(self):
        try:
            yield
        finally:
            self._use_weights(None)
            # Decoding and watermarking also leave allocator blocks after their weights move.
            self._release_cuda_cache()

    def _release_cuda_cache(self) -> None:
        for device in {self.model_device, self.codec_device}:
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()

    @property
    def is_meanflow(self) -> bool:
        """Whether the model is a MeanFlow model (few steps, no guidance at inference)."""
        return self.model_cfg.flow_parameterization == "meanflow"

    @property
    def _hop_length(self) -> int:
        """Samples of decoded audio per latent frame."""
        return int(self.codec.decode_hop_length)

    def _frames_to_seconds(self, frames: int) -> float:
        return frames * self._hop_length / float(self.codec.decode_sample_rate)

    # ---------------------------------------------------------------------------- LoRA

    @staticmethod
    def _resolve_lora_adapter_path(adapter_dir: str | None) -> str | None:
        """The checked, absolute path of the adapter directory a request names
        (``SamplingRequest.lora_adapter_dir``); None stays None, the base model."""
        if adapter_dir is None:
            return None
        path = Path(adapter_dir).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {path}")
        if not is_lora_adapter_dir(path):
            raise ValueError(
                f"LoRA adapter directory must contain adapter_config.json and adapter weights: {path}"
            )
        return str(path.resolve())

    def _select_lora_adapter(
        self,
        req: SamplingRequest,
        *,
        messages: list[str],
        stage_timings: list[tuple[str, float]],
        log_fn: LogFn,
    ) -> AbstractContextManager:
        """Make the model run with the adapter that ``req`` names, or without one.

        Graph replay reads the same weight storage for all adapters. Eager requests
        use PEFT's forward path and suspend it for the base model.
        """
        timed = req.lora_adapter is not None and str(req.lora_adapter).strip() != ""
        if req.lora_adapter_dir is not None and self.key.model_precision == "mxfp8":
            raise ValueError("LoRA adapters require a dense model checkpoint.")
        start = start_timer(self.model_device) if timed else None
        try:
            resolved_path = self._resolve_lora_adapter_path(req.lora_adapter_dir)
            if self._graph_adapter is not None:
                if resolved_path == self._graph_adapter and self._replay_enabled(req):
                    return nullcontext()
                self._restore_base_weights()
            if resolved_path is None:
                return self._without_lora_adapter(messages=messages, log_fn=log_fn)
            # With PEFT's forward branches off, we can read a cached delta by name.
            cached = (
                self._adapters_disabled
                and resolved_path in self._lora_adapter_names
                and self._replay_enabled(req)
            )
            if not cached:
                if self._adapters_disabled:
                    self.model.base_model.enable_adapter_layers()
                    self._adapters_disabled = False
                self._activate_lora_adapter(resolved_path, messages=messages, log_fn=log_fn)
                if not self._replay_enabled(req):
                    return nullcontext()
                # New shapes must also record the base forward, without a second LoRA update.
                self.model.base_model.disable_adapter_layers()
                self._adapters_disabled = True
            try:
                apply_lora_in_place(
                    self.model, self._lora_adapter_names[resolved_path], self._base_weights
                )
            except Exception:
                self._restore_base_weights()
                raise
            self._graph_adapter = resolved_path
            if self._velocity_graphs is not None:
                self._velocity_graphs.weights_changed()
            return nullcontext()
        finally:
            if start is not None:
                seconds = elapsed_seconds(start, self.model_device)
                stage_timings.append(("prepare_lora", seconds))
                log_fn(f"[runtime] prepare_lora: {seconds * 1000.0:.1f} ms")

    @torch.inference_mode()
    def _restore_base_weights(self) -> None:
        # Subtracting the delta would accumulate rounding errors on every BF16 switch.
        for weight, original in self._base_weights.items():
            weight.copy_(original)
        self._base_weights.clear()
        self._graph_adapter = None
        if self._velocity_graphs is not None:
            self._velocity_graphs.weights_changed()

    def _without_lora_adapter(
        self, *, messages: list[str], log_fn: LogFn
    ) -> AbstractContextManager:
        # Only a model that an adapter was loaded into has something to switch off.
        disable_adapter = getattr(self.model, "disable_adapter", None)
        if self._adapters_disabled or not callable(disable_adapter):
            return nullcontext()
        msg = "info: dynamic LoRA disabled for this request; using base model."
        messages.append(msg)
        log_fn(msg)
        return disable_adapter()

    def _activate_lora_adapter(
        self, resolved_path: str, *, messages: list[str], log_fn: LogFn
    ) -> None:
        self._use_weights("model")
        if self.key.low_vram:
            # Adapter loading may replace or mutate parameters. Park the resulting
            # weights normally and capture the new host storage on the next upload.
            self._host_parameters.clear()
        adapter_name = self._lora_adapter_names.get(resolved_path)
        if adapter_name is None:
            digest = hashlib.sha1(resolved_path.encode("utf-8")).hexdigest()[:16]
            adapter_name = f"runtime_{digest}"
            msg = f"info: loading LoRA adapter: {resolved_path}"
        else:
            msg = f"info: using cached LoRA adapter: {resolved_path}"
        messages.append(msg)
        log_fn(msg)
        self.model = load_lora_adapter(
            self.model,
            resolved_path,
            is_trainable=False,
            adapter_name=adapter_name,
            torch_device=str(self.model_device),
        )
        self._lora_adapter_names[resolved_path] = adapter_name
        # Bring the weights of a newly loaded adapter to the model's device and dtype.
        self.model = move_module(self.model, device=self.model_device, dtype=self._model_dtype)
        self.model.eval()
        cfg = self.model.active_peft_config
        if (
            cfg.bias != "none"
            or cfg.use_dora
            or cfg.lora_bias
            or cfg.target_parameters
            or cfg.alora_invocation_tokens
            or cfg.trainable_token_indices
        ):
            # These adapters modify more than the additive projection weights.
            self._velocity_graphs = None
            self._can_replay = False

    # ----------------------------------------------------------------------- synthesis

    def synthesize(
        self,
        req: SamplingRequest,
        *,
        log_fn: LogFn | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> SamplingResult:
        """Synthesize one request; see :meth:`synthesize_batch`."""
        return self.synthesize_batch([req], log_fn=log_fn, step_callback=step_callback)[0]

    def synthesize_batch(
        self,
        requests: Sequence[SamplingRequest],
        *,
        log_fn: LogFn | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> list[SamplingResult]:
        """Synthesize compatible requests, returning one result per request in input order.

        The requests must agree on everything the sampler shares between rows (equal
        :func:`batch_compatibility_key`); text, captions, reference, length, seed and
        candidate count may differ. Each candidate of each request is one row of the batch.
        Automatic durations are predicted together. Rounding can differ from predicting
        each request alone, particularly with reduced precision.

        ``log_fn`` receives progress lines, ``step_callback(done, total)`` is called before
        the first sampling step and after each step of each sampling batch.
        """

        def log(msg: str) -> None:
            if log_fn is not None:
                log_fn(msg)

        if not requests:
            raise ValueError("synthesize_batch requires at least one request.")
        tag_scale = shared_tag_scale(requests)
        check_batch_compatible(requests, tag_scale=tag_scale)

        plans = [self._plan_request(req, log_fn=log) for req in requests]
        started = start_timer(self.model_device, self.codec_device)
        lora_messages: list[str] = []
        lora_timings: list[tuple[str, float]] = []
        with (
            self._infer_lock,
            torch.cuda.device(self.model_device)
            if self.model_device.type == "cuda"
            else nullcontext(),
            self._offload_after_request() if self.key.low_vram else nullcontext(),
            self._select_lora_adapter(
                requests[0],
                messages=lora_messages,
                stage_timings=lora_timings,
                log_fn=log,
            ),
            torch.inference_mode(),
        ):
            for plan in plans:
                plan.messages.extend(lora_messages)
                plan.stage_timings.extend(lora_timings)
            batch, conditions = self._prepare_requests(
                plans, include_untagged_text=tag_scale is not None, log_fn=log
            )
            single_pass = [plan for plan in plans if plan.chunks is None]
            decoded = []
            if single_pass:
                latents = self._generate(
                    single_pass,
                    batch=batch,
                    conditions=conditions,
                    tag_scale=tag_scale,
                    step_callback=step_callback,
                    log_fn=log,
                )
                decoded = [
                    self._finish_request(plan, audios, started=started, log_fn=log)
                    for plan, audios in self._decode_requests(single_pass, latents, log_fn=log)
                ]
            ready = iter(decoded)
            results = []
            for plan in plans:
                if plan.chunks is None:
                    results.append(next(ready))
                    continue
                audios = self._run_chunks(
                    plan,
                    predict_only=False,
                    tag_scale=tag_scale,
                    step_callback=step_callback,
                    log_fn=log,
                )
                results.append(self._finish_request(plan, audios, started=started, log_fn=log))

        log("[runtime] done synthesize")
        return results

    def predict_seconds(self, req: SamplingRequest, *, log_fn: LogFn | None = None) -> float:
        """The length in seconds that :meth:`synthesize` would generate for ``req``, without
        generating it: the Duration Predictor's estimate (or the request's ``seconds``),
        scaled and bounded as for synthesis. Captions, tags and the speaker are taken into
        account, so the references of the request are loaded. The audio of a synthesis can
        be shorter when the trailing silence is trimmed (``trim_tail``). Long-text
        estimates include pauses. Without a reference, the predictor cannot use the
        first chunk's generated voice until synthesis."""

        def log(msg: str) -> None:
            if log_fn is not None:
                log_fn(msg)

        plan = self._plan_request(req, log_fn=log)
        with (
            self._infer_lock,
            torch.cuda.device(self.model_device)
            if self.model_device.type == "cuda"
            else nullcontext(),
            self._offload_after_request() if self.key.low_vram else nullcontext(),
            self._select_lora_adapter(req, messages=[], stage_timings=[], log_fn=log),
            torch.inference_mode(),
        ):
            self._prepare_requests([plan], include_untagged_text=False, log_fn=log)
            if plan.chunks is not None:
                self._run_chunks(
                    plan, predict_only=True, tag_scale=None, step_callback=None, log_fn=log
                )
        return plan.target_samples / float(self.codec.decode_sample_rate)

    # ---------------------------------------------------------------------- 1. planning

    def _plan_request(self, req: SamplingRequest, *, log_fn: LogFn) -> RequestPlan:
        """Check ``req`` against this model and resolve everything it leaves open."""
        check_condition_inputs(req)
        if (req.voice_caption or "").strip() and not meanflow_supports_voice_caption(
            self.model_cfg, self.train_cfg
        ):
            raise ValueError(
                "This MeanFlow model was distilled without voice captions; "
                "use a speaker reference or no speaker condition"
            )
        uses_speaker = req.uses_speaker
        num_steps, schedule = resolve_schedule(req, is_meanflow=self.is_meanflow)
        log_fn(self._start_line(req, num_steps))

        manual_seconds, duration_scale, min_seconds, max_seconds = resolve_duration_bounds(
            req, clip_seconds=self._frames_to_seconds(self.defaults.max_clip_frames)
        )
        num_candidates, decode_mode = resolve_decode_options(req)
        normalized_text = resolve_text(req)
        max_text_len, max_voice_len, max_style_len = resolve_token_limits(
            req,
            default_text=self.defaults.max_text_len,
            default_voice=self.defaults.max_voice_len,
            default_style=self.defaults.max_style_len,
        )
        noise_options = resolve_noise_options(req)
        speaker_kv_options, messages = resolve_speaker_kv_options(req, uses_speaker=uses_speaker)
        guidance, guidance_mode, guidance_messages = resolve_guidance(
            req, is_meanflow=self.is_meanflow, uses_speaker=uses_speaker, num_steps=num_steps
        )
        messages.extend(guidance_messages)
        for msg in guidance_messages:
            log_fn(msg)

        if req.seed is None:
            used_seed = int(secrets.randbits(63))
            msg = f"info: seed not specified; using random seed {used_seed}."
            messages.append(msg)
            log_fn(msg)
        else:
            used_seed = int(req.seed)
            log_fn(f"[runtime] using seed: {used_seed}")
        return RequestPlan(
            req=req,
            messages=messages,
            stage_timings=[],
            uses_speaker=uses_speaker,
            num_steps=num_steps,
            manual_seconds=manual_seconds,
            duration_scale=duration_scale,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            num_candidates=num_candidates,
            decode_mode=decode_mode,
            normalized_text=normalized_text,
            max_text_len=max_text_len,
            max_voice_len=max_voice_len,
            max_style_len=max_style_len,
            guidance=guidance,
            rf_options={
                "cfg_guidance_mode": guidance_mode,
                **noise_options,
                **speaker_kv_options,
                "t_schedule_mode": schedule,
                "sway_coeff": float(req.sway_coeff),
            },
            used_seed=used_seed,
        )

    def _start_line(self, req: SamplingRequest, num_steps: int) -> str:
        return (
            "[runtime] start synthesize "
            "model_device={} model_precision={} codec_device={} codec_precision={} "
            "silentcipher_watermark={} mode={} seconds={} steps={} seed={} candidates={} decode_mode={}"
        ).format(
            self.key.model_device,
            self.key.model_precision,
            self.key.codec_device,
            self.key.codec_precision,
            self.watermarker.ready,
            req.cfg_guidance_mode,
            req.seconds,
            num_steps,
            "random" if req.seed is None else int(req.seed),
            req.num_candidates,
            req.decode_mode,
        )

    # --------------------------------------------------------------------- 2. preparing

    def _replay_enabled(self, req: SamplingRequest) -> bool:
        enabled = req.mf_cuda_graph if self.is_meanflow else req.rf_cuda_graph
        return (
            self.model_device.type == "cuda"
            and self._can_replay
            and enabled
            and req.context_kv_cache
            and not torch.is_autocast_enabled("cuda")
        )

    def _graphs_for(self, req: SamplingRequest) -> VelocityGraphs | None:
        if not self._replay_enabled(req):
            if self.key.model_precision == "mxfp8":
                raise ValueError("MX model inference requires CUDA graphs and context K/V caching.")
            return None
        if self._velocity_graphs is None:
            self._velocity_graphs = VelocityGraphs(
                self.model,
                projections=self._packed_projections,
                model_fp16_accum=self.key.model_fp16_accum,
                model_deterministic=self.key.model_deterministic,
            )
        return self._velocity_graphs

    def _encode_conditions(
        self,
        batch: dict[str, torch.Tensor],
        plan: RequestPlan,
        *,
        predict_duration: bool = False,
    ) -> tuple[Conditions, torch.Tensor | None]:
        # Keep the collated transcript on the host for tag parsing before uploading it.
        req = plan.req
        text = batch["text_ids"], batch["text_mask"]
        # Before PyTorch 2.13, MPS can still be reading the host tensor when replacing
        # its batch entry frees the storage (pytorch/pytorch#139550).
        non_blocking = self.model_device.type != "mps"
        for name, value in batch.items():
            batch[name] = value.to(
                device=self.model_device,
                dtype=self._model_dtype if value.is_floating_point() else value.dtype,
                non_blocking=non_blocking,
            )
        # The batch compatibility key requires identical condition availability across rows.
        graphs = self._graphs_for(req)
        flags = {
            "has_reference": plan.speaker_inputs is not None and req.speaker_kind != "embed",
            "has_voice": bool((req.voice_caption or "").strip()),
            "has_style": bool((req.style_caption or "").strip()),
        }
        if (
            graphs is not None
            and req.speaker_kind != "embed"
            and self.model.pretrained_text_backbone.backbone.config.model_type == "modernbert"
        ):
            return graphs.encode(batch, duration_text=text if predict_duration else None, **flags)
        return self.model.encode_conditions(batch, include_prefix=False, **flags), None

    def _prepare_requests(
        self, plans: Sequence[RequestPlan], *, include_untagged_text: bool, log_fn: LogFn
    ) -> tuple[dict[str, torch.Tensor], Conditions | None]:
        """Resolve lengths, returning only the rows that fit in one pass."""
        ready = []
        automatic = []
        duration_inputs = []
        sample_limits = []
        for plan in plans:
            try:
                new_text = self._prepare_inputs(plan, include_untagged_text, log_fn)
            except TranscriptTooLong:
                if not plan.can_split:
                    raise
                plan.chunks = split_long_text(plan.normalized_text, plan.duration_scale)
                continue
            ready.append(plan)
            max_samples = (
                math.floor(plan.max_seconds * self.codec.decode_sample_rate)
                if math.isfinite(plan.max_seconds)
                else None
            )
            if max_samples is not None and max_samples < 1:
                raise ValueError("max_seconds must allow at least one audio sample")
            if plan.manual_seconds is not None:
                plan.target_frames, plan.target_samples = self._manual_target_length(
                    plan, log_fn=log_fn
                )
                continue
            if not self.model_cfg.use_duration_predictor:
                raise ValueError(
                    "This checkpoint has no Duration Predictor; set seconds (--seconds)."
                )

            automatic.append(plan)
            sample_limits.append(max_samples)
            inputs = plan.condition_batch
            if new_text is not None:
                inputs = {**inputs, "text_ids": new_text[0], "text_mask": new_text[1]}
            duration_inputs.append(inputs)

        if not ready:
            return {}, None
        batch = _collate([plan.condition_batch for plan in ready])
        if not automatic:
            return batch, None

        # The predictor sees only the new text of a continuation, and no fixed-length rows.
        share = len(automatic) == len(ready) and not any(p.req.original_text for p in ready)
        start = start_timer(self.model_device)
        self._use_weights("model")
        inputs = batch if share else dict(_collate(duration_inputs))
        conditions, log_frames = self._encode_conditions(
            inputs, automatic[0], predict_duration=True
        )
        if log_frames is None:
            log_frames = self.model.duration_log_frames(conditions, inputs["text_ids"])
        frames = torch.expm1(log_frames).float()
        if frames.numel() != len(automatic):
            candidates = frames.split([plan.num_candidates for plan in automatic])
            frames = torch.stack([values.mean() for values in candidates])
        predictions = frames.tolist()
        _record_stage(
            automatic, "predict_duration", elapsed_seconds(start, self.model_device), log_fn
        )
        for plan, predicted, limit in zip(automatic, predictions, sample_limits, strict=True):
            if (
                plan.can_split
                and round(predicted * plan.duration_scale) > self.defaults.max_clip_frames
            ):
                plan.chunks = split_long_text(plan.normalized_text, plan.duration_scale)
                continue
            plan.target_frames, plan.target_samples = self._predicted_target_length(
                plan, predicted, max_samples=limit, log_fn=log_fn
            )
        if any(p.chunks is not None for p in ready):
            remaining = [p.condition_batch for p in ready if p.chunks is None]
            return _collate(remaining) if remaining else {}, None
        return batch, conditions if share else None

    def _load_speaker(self, plan: RequestPlan, *, log_fn: LogFn) -> dict[str, torch.Tensor]:
        """Prepare speaker inputs once for all chunks of a request."""
        if plan.speaker_inputs is not None:
            return plan.speaker_inputs
        devices = (self.model_device, self.codec_device) if plan.uses_speaker else ()
        start = start_timer(*devices)
        first_new_message = len(plan.messages)
        speaker_state, speaker_mask = self._load_speaker_embedding_condition(
            req=plan.req, batch_size=plan.num_candidates, messages=plan.messages
        )
        if speaker_state is None:
            ref_latent, ref_mask = self._load_reference_latent(
                req=plan.req,
                batch_size=plan.num_candidates,
                messages=plan.messages,
                uses_speaker=plan.uses_speaker,
            )
            inputs = {"ref_latent": ref_latent, "ref_mask": ref_mask}
        else:
            # The embedding replaces the encoded reference, which stays a masked placeholder.
            inputs = {
                "speaker_state_override": speaker_state,
                "speaker_mask_override": speaker_mask,
                "ref_latent": torch.zeros(plan.num_candidates, 1, self.model_cfg.latent_dim),
                "ref_mask": torch.zeros(plan.num_candidates, 1, dtype=torch.bool),
            }
        seconds = elapsed_seconds(start, *devices)
        plan.stage_timings.append(("prepare_reference", seconds))
        for msg in plan.messages[first_new_message:]:
            log_fn(msg)
        log_fn(f"[runtime] prepare_reference: {seconds * 1000.0:.1f} ms")
        if plan.uses_speaker:
            plan.speaker_inputs = inputs
        return inputs

    def _load_speaker_embedding_condition(
        self, *, req: SamplingRequest, batch_size: int, messages: list[str]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The request's Speaker Inversion embedding as ``(states (batch_size, tokens,
        speaker_dim), mask (batch_size, tokens))``, or ``(None, None)`` if it has none."""
        if req.ref_embed is None:
            return None, None
        if req.ref_wav is not None or req.ref_wavs or req.ref_latent is not None or req.ref_latents:
            raise ValueError(
                "ref_embed/--ref-embed cannot be combined with reference inputs. "
                "Use exactly one speaker conditioning source."
            )
        speaker_embedding = load_speaker_inversion_payload(req.ref_embed)["speaker_embedding"]
        state, mask = speaker_inversion_batch_tensors(
            speaker_embedding,
            batch_size=batch_size,
            device=self.model_device,
            dtype=self._model_dtype,
        )
        messages.append(
            "info: using speaker inversion embedding "
            f"tokens={state.shape[1]} uncond_mode={req.speaker_uncond_mode}."
        )
        return state, mask

    def _load_reference_latent(
        self, *, req: SamplingRequest, batch_size: int, messages: list[str], uses_speaker: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The request's reference audio as ``(latent (batch_size, frames, latent_dim),
        mask (batch_size, frames))`` on the model device, cut to the reference cap. Without
        a speaker it is one masked placeholder patch collated on the CPU."""
        wav_paths, latent_paths = reference_paths(req)
        if not uses_speaker:
            frames = max(1, int(self.model_cfg.speaker_patch_size))
            return (
                torch.zeros(
                    (batch_size, frames, self.model_cfg.latent_dim),
                    dtype=self._model_dtype,
                ),
                torch.zeros((batch_size, frames), dtype=torch.bool),
            )

        max_ref_seconds = (
            self.defaults.max_ref_seconds
            if req.max_ref_seconds is None
            else float(req.max_ref_seconds)
        )
        max_frames = max_reference_frames(max_ref_seconds, self.codec)
        if latent_paths:
            ref_latent, notes = load_reference_latents(
                latent_paths,
                latent_dim=self.model_cfg.latent_dim,
                max_frames=max_frames,
                dtype=self._model_dtype,
            )
        else:
            ref_latent, notes = self._reference_wavs.encode(
                self.codec,
                wav_paths,
                before_encode=lambda: self._use_weights("codec"),
                normalize_db=req.ref_normalize_db,
                ensure_max=req.ref_ensure_max,
                max_ref_seconds=max_ref_seconds,
                max_frames=max_frames,
            )
        messages.extend(notes)
        if max_frames is not None and ref_latent.shape[1] > max_frames:
            messages.append(
                f"warning: combined reference latent steps ({ref_latent.shape[1]}) exceed "
                f"max_ref_seconds bound ({max_frames} steps). "
                "Trimming the concatenated reference latent."
            )
            ref_latent = ref_latent[:, :max_frames]

        ref_latent = ref_latent.to(device=self.model_device, dtype=self._model_dtype)
        if batch_size > 1:
            ref_latent = ref_latent.repeat(batch_size, 1, 1)
        ref_mask = torch.ones(
            (batch_size, ref_latent.shape[1]), dtype=torch.bool, device=self.model_device
        )
        return ref_latent, ref_mask

    def _load_history(self, plan: RequestPlan) -> tuple[torch.Tensor, int]:
        """``(history, elapsed frames)`` of a continuation: the most recent
        ``max_prefix_frames`` frames of the preceding audio, (frames, latent_dim) on the
        CPU, and the length of all of it. Both are empty for a request that starts fresh.

        History and target share the clip length, so a continuation also lowers the plan's
        ``max_seconds`` to keep room for some history.
        """
        if plan.req.continuation_wav:
            self._use_weights("codec")
        preceding = load_continuation_latent(
            plan.req, self.codec, latent_dim=self.model_cfg.latent_dim
        )
        history = preceding[-self.defaults.max_prefix_frames :]
        if len(history):
            room = self.defaults.max_clip_frames - self.defaults.min_frames
            plan.max_seconds = min(plan.max_seconds, self._frames_to_seconds(room))
        return history, len(preceding)

    def _prepare_inputs(
        self, plan: RequestPlan, include_untagged_text: bool, log_fn: LogFn
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Build the generation inputs and tokenize a continuation's new text separately."""
        start = start_timer()
        req = plan.req
        rows = plan.num_candidates
        batch = encode_text_conditions(
            self.tokenizer,
            [conditioning_text(req, plan.normalized_text)] * rows,
            [req.voice_caption or ""] * rows,
            [req.style_caption or ""] * rows,
            max_text_len=plan.max_text_len,
            max_voice_len=plan.max_voice_len,
            max_style_len=plan.max_style_len,
            caption_tokenizer=self.caption_tokenizer,
            include_untagged_text=include_untagged_text and not self.is_meanflow,
        )
        new_text = None
        if req.original_text:
            new_text = encode_strict(
                self.tokenizer, [plan.normalized_text.strip()] * rows, plan.max_text_len, "text"
            )
        _record_stage([plan], "tokenize_text", elapsed_seconds(start), log_fn)
        batch.update(self._load_speaker(plan, log_fn=log_fn))
        plan.history_latent, elapsed_frames = self._load_history(plan)
        batch["prefix_latent"], batch["prefix_mask"] = pad_latents([plan.history_latent] * rows)
        batch["target_start"] = torch.full((rows,), elapsed_frames, dtype=torch.long)
        plan.condition_batch = batch
        return new_text

    def _manual_target_length(self, plan: RequestPlan, *, log_fn: LogFn) -> tuple[int, int]:
        manual_seconds = plan.manual_seconds
        clamped_seconds = min(plan.max_seconds, max(plan.min_seconds, manual_seconds))
        if clamped_seconds != manual_seconds:
            msg = (
                f"warning: manual duration {manual_seconds:.3f}s was clamped to "
                f"{clamped_seconds:.3f}s."
            )
            plan.messages.append(msg)
            log_fn(msg)
        target_samples = max(1, int(clamped_seconds * self.codec.decode_sample_rate))
        target_frames = math.ceil(target_samples / self._hop_length)
        msg = f"info: using manual duration {clamped_seconds:.3f}s."
        plan.messages.append(msg)
        log_fn(msg)
        return target_frames, target_samples

    def _predicted_target_length(
        self,
        plan: RequestPlan,
        predicted_frames: float,
        *,
        max_samples: int | None,
        log_fn: LogFn,
    ) -> tuple[int, int]:
        hop_length = self._hop_length
        min_frames = max(
            1, math.ceil(plan.min_seconds * self.codec.decode_sample_rate / hop_length)
        )
        max_frames = math.inf if max_samples is None else max(1, max_samples // hop_length)
        target_frames = int(round(predicted_frames * plan.duration_scale))
        target_frames = max(min_frames, min(max_frames, target_frames))
        target_samples = int(target_frames * hop_length)
        # The minimum and maximum can fall inside the same codec frame.
        if max_samples is not None:
            target_samples = min(target_samples, max_samples)
        msg = (
            f"info: predicted duration frames={predicted_frames:.1f}, "
            f"scale={plan.duration_scale:.3f}, using_frames={target_frames} "
            f"({target_samples / float(self.codec.decode_sample_rate):.3f}s)."
        )
        plan.messages.append(msg)
        log_fn(msg)
        return target_frames, target_samples

    # -------------------------------------------------------------------- 3. generating

    def _run_chunks(
        self,
        plan: RequestPlan,
        *,
        predict_only: bool,
        tag_scale: float | None,
        step_callback: Callable[[int, int], None] | None,
        log_fn: LogFn,
    ) -> list[torch.Tensor]:
        """Run a long utterance in bounded batches, keeping each candidate's voice."""
        texts = plan.chunks
        pause = round(CHUNK_PAUSE_SECONDS * self.codec.decode_sample_rate)
        pieces = [[] for _ in range(plan.num_candidates)]
        anchored = not plan.uses_speaker and getattr(self.model, "speaker_inversion", None) is None
        req = plan.req
        guidance = plan.guidance
        speaker_inputs = self._load_speaker(plan, log_fn=log_fn) if plan.uses_speaker else None
        size = max(1, MAX_CHUNK_ROWS // plan.num_candidates)
        if (
            self.key.low_vram
            or (not self.is_meanflow and req.uses_speaker_noise)
            or plan.rf_options["cfg_guidance_mode"] == "alternating"
        ):
            size = 1
        start = 0
        while start < len(texts):
            if len(texts) > MAX_TEXT_CHUNKS:
                raise ValueError(f"Text requires more than {MAX_TEXT_CHUNKS} chunks.")
            count = 1 if anchored and start == 0 else size
            timer = start_timer()
            group = [
                replace(
                    plan,
                    req=req,
                    normalized_text=text,
                    used_seed=(plan.used_seed + i) % (1 << 63),
                    speaker_inputs=speaker_inputs,
                    guidance=guidance,
                    chunks=None,
                    condition_batch=None,
                    messages=[],
                    stage_timings=[],
                )
                for i, text in enumerate(texts[start : start + count], start)
            ]
            batch, conditions = self._prepare_requests(
                group, include_untagged_text=tag_scale is not None, log_fn=log_fn
            )
            # A slow or token-dense chunk may still exceed a pass. Refine it
            # before sampling so subsequent seeds follow the final text order.
            if any(chunk.chunks is not None for chunk in group):
                texts[start : start + count] = [
                    part for chunk in group for part in (chunk.chunks or [chunk.normalized_text])
                ]
                continue
            plan.target_samples += sum(chunk.target_samples for chunk in group)
            if not predict_only:
                latents = self._generate(
                    group,
                    batch=batch,
                    conditions=conditions,
                    tag_scale=tag_scale,
                    step_callback=step_callback,
                    log_fn=log_fn,
                )
                if anchored and start == 0:
                    # A generated reference is already in the model's latent space.
                    frames = find_flattening_points(
                        latents,
                        max(1, int(req.tail_window_size)),
                        float(req.tail_std_threshold),
                        float(req.tail_mean_threshold),
                    ).clamp_min(1)
                    mask = torch.arange(latents.shape[1], device=latents.device) < frames[:, None]
                    speaker_inputs = {"ref_latent": latents, "ref_mask": mask}
                    req = replace(req, voice_caption=None)
                    if not self.is_meanflow:
                        guidance = req.guidance()
                for _, audios in self._decode_requests(group, latents, log_fn=log_fn):
                    for clips, audio in zip(pieces, audios, strict=True):
                        if clips:
                            clips.append(audio.new_zeros(1, pause))
                        clips.append(audio)
            _record_stage(
                [plan], f"chunks_{start + 1}-{start + len(group)}", elapsed_seconds(timer), log_fn
            )
            for chunk in group:
                plan.messages.extend(chunk.messages)
            start += len(group)
        plan.target_samples += pause * (len(texts) - 1)
        msg = f"info: split text into {len(texts)} chunks with {CHUNK_PAUSE_SECONDS:g}s pauses."
        plan.messages.append(msg)
        log_fn(msg)
        return [] if predict_only else [torch.cat(clips, dim=-1) for clips in pieces]

    def _generate(
        self,
        plans: Sequence[RequestPlan],
        *,
        batch: dict[str, torch.Tensor],
        conditions: Conditions | None,
        tag_scale: float | None,
        step_callback: Callable[[int, int], None] | None,
        log_fn: LogFn,
    ) -> torch.Tensor:
        """Sample the latents of all plans in one batch: (rows, frames, latent_dim), the
        candidates of each plan in consecutive rows, zero beyond a row's length.

        The sampler settings are those of the first plan (the others agree, see
        :func:`batch_compatibility_key`) with the batch's tag scale.
        """
        first = plans[0]
        guidance = replace(
            first.guidance, scale_tag=DEFAULT_TAG_SCALE if tag_scale is None else tag_scale
        )
        start = start_timer(self.model_device)
        self._use_weights("model")
        if conditions is None:
            conditions, _ = self._encode_conditions(batch, first)
        graphs = self._graphs_for(first.req)
        latents = generate_latents(
            self.model,
            batch,
            [plan.target_frames for plan in plans for _ in range(plan.num_candidates)],
            conditions=conditions,
            velocity_graphs=graphs,
            has_history=any(len(plan.history_latent) for plan in plans),
            max_prefix_frames=self.defaults.max_prefix_frames,
            max_clip_frames=self.defaults.max_clip_frames,
            num_steps=first.num_steps,
            seed=[
                plan.used_seed + candidate * 100000
                for plan in plans
                for candidate in range(plan.num_candidates)
            ],
            use_context_kv_cache=first.req.context_kv_cache,
            guidance=guidance,
            speaker_uncond_mode=first.req.speaker_uncond_mode,
            rf_options={**first.rf_options, "rf_cuda_graph": graphs is not None},
            step_callback=step_callback,
        )
        stage = "sample_meanflow" if self.is_meanflow else "sample_rf"
        _record_stage(plans, stage, elapsed_seconds(start, self.model_device), log_fn)
        return latents

    # --------------------------------------------------------------------- 4. finishing

    def _decode_requests(
        self,
        plans: Sequence[RequestPlan],
        latents: torch.Tensor,
        *,
        log_fn: LogFn,
    ) -> Iterator[tuple[RequestPlan, list[torch.Tensor]]]:
        """Keep decode and watermarking in request order, including in low-VRAM mode."""
        # Keep candidate and continuation decoding independent of other requests.
        rows = self.defaults.max_clip_frames // latents.shape[1]
        resident = (
            self.codec_device.type == "cuda"
            and torch.version.cuda is not None
            and not self.key.low_vram
            and all(p.num_candidates == 1 and not len(p.history_latent) for p in plans)
        )
        fast = resident and isinstance(self.codec.model.decoder, LFMDecoder)
        # Full DACVAE becomes compute-bound on long clips. Limit retained graph
        # workspace and never pad or concatenate convolution inputs.
        replay_full = (
            resident
            and not fast
            and self.model_device == self.codec_device
            and latents.shape[1] <= 512
            and self.key.codec_precision in ("fp16", "bf16", "mxfp8")
            and self.key.codec_deterministic_decode
            and torch.cuda.get_device_capability(self.codec_device)[0] == 10
            and self._replay_enabled(plans[0].req)
        )
        if replay_full or (fast and len(plans) > 1 and rows > 1):
            decoder = self.codec.model.decoder
            graphs = None
            if self.model_device == self.codec_device:
                graphs = self._graphs_for(plans[0].req)
            start = 0
            while start < len(plans):
                if replay_full:
                    length = plans[start].target_frames
                    stop = start + 1
                    limit = min(len(plans), start + min(4, 512 // length))
                    while stop < limit and plans[stop].target_frames == length:
                        stop += 1
                elif graphs is not None:
                    stop = start + 1
                    length = plans[start].target_frames
                    while stop < len(plans):
                        length += plans[stop].target_frames + decoder.gap_frames
                        if length > self.defaults.max_clip_frames:
                            break
                        stop += 1
                else:
                    stop = start + rows
                group = plans[start:stop]
                timer = start_timer(self.model_device, self.codec_device)
                lengths = [p.target_frames for p in group]
                clips = latents[start : start + len(group), : max(lengths)]
                if replay_full:
                    decoded = graphs.decode_dacvae(self.codec, clips)
                elif graphs is not None:
                    decoded = graphs.decode(decoder, clips, lengths)
                else:
                    z = clips.transpose(1, 2).contiguous().to(self.codec_device)
                    counts = torch.tensor(lengths, device=self.codec_device)
                    with torch.cuda.device_of(z):
                        decoded = decoder.decode_frames(z, lengths=counts).cpu()
                keep = self._kept_samples(group, clips)
                audios = [audio[:, :n] for audio, n in zip(decoded, keep, strict=True)]
                _record_stage(
                    group,
                    "decode_latent",
                    elapsed_seconds(timer, self.model_device, self.codec_device),
                    log_fn,
                    detail=" (batch)",
                )
                for plan, audio in zip(group, audios, strict=True):
                    yield plan, [audio]
                start = stop
            return

        candidates = latents.split([plan.num_candidates for plan in plans])
        for plan, group in zip(plans, candidates, strict=True):
            timer = start_timer(self.model_device, self.codec_device)
            self._use_weights("codec")
            audios = self._decode_candidates(plan, group[:, : plan.target_frames])
            _record_stage(
                [plan],
                "decode_latent",
                elapsed_seconds(timer, self.model_device, self.codec_device),
                log_fn,
                detail=f" ({plan.decode_mode})",
            )
            yield plan, audios

    def _finish_request(
        self, plan: RequestPlan, audios: list[torch.Tensor], *, started: float, log_fn: LogFn
    ) -> SamplingResult:
        """Watermark the decoded candidates and return this request's result."""
        if self.watermarker.ready:
            self._use_weights(None)
            start = start_timer(self.codec_device)
            audios = self.watermarker.encode_batch(
                audios, sample_rate=int(self.codec.decode_sample_rate)
            )
            _record_stage(
                [plan], "silentcipher_watermark", elapsed_seconds(start, self.codec_device), log_fn
            )
        else:
            msg = (
                "warning: SilentCipher watermark is unavailable; generated audio was not "
                "watermarked."
            )
            plan.messages.append(msg)
            log_fn(msg)

        total_to_decode = elapsed_seconds(started, self.model_device, self.codec_device)
        log_fn(f"[runtime] total_to_decode: {total_to_decode:.3f} s")
        return SamplingResult(
            audio=audios[0],
            audios=audios,
            sample_rate=int(self.codec.decode_sample_rate),
            stage_timings=plan.stage_timings,
            total_to_decode=total_to_decode,
            used_seed=plan.used_seed,
            messages=plan.messages,
        )

    def _decode_candidates(self, plan: RequestPlan, latents: torch.Tensor) -> list[torch.Tensor]:
        """Decode each candidate and cut it to its length: one (1, samples) tensor each."""
        if plan.decode_mode == "batch":
            decoded = iter(self._decode(plan, latents))
        else:
            decoded = (self._decode(plan, latents[i : i + 1])[0] for i in range(len(latents)))
        keep = self._kept_samples([plan] * len(latents), latents)
        return [audio[:, :n] for audio, n in zip(decoded, keep, strict=True)]

    def _decode(self, plan: RequestPlan, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents (B, frames, latent_dim) to audio (B, 1, samples) on the CPU."""
        history = plan.history_latent
        if len(history) == 0:
            if (
                self.codec_device.type == "cuda"
                and self.model_device == self.codec_device
                and plan.num_candidates == 1
                and latents.shape[1] <= 512
            ):
                decoder = self.codec.model.decoder
                if isinstance(decoder, LFMDecoder):
                    graphs = self._graphs_for(plan.req)
                    if graphs is not None:
                        return graphs.decode(decoder, latents, [latents.shape[1]])[0][None]
                elif (
                    # Longer clips are compute-bound and need larger graph workspaces.
                    latents.shape[1] <= 15 * FRAMES_PER_SECOND
                    and self.key.codec_precision in ("fp16", "bf16")
                    and self.key.codec_deterministic_decode
                    and is_hopper(self.codec_device)
                ):
                    graphs = self._graphs_for(plan.req)
                    if graphs is not None:
                        return graphs.decode_dacvae(self.codec, latents)
            return self.codec.decode_latent(latents).cpu()
        # Decode a continuation with one second of its history as left context,
        # then drop that context from the output.
        context = history[-FRAMES_PER_SECOND:].to(latents)[None].expand(latents.shape[0], -1, -1)
        decoded = self.codec.decode_latent(torch.cat((context, latents), 1)).cpu()
        return decoded[:, :, context.shape[1] * self._hop_length :]

    def _kept_samples(self, plans: Sequence[RequestPlan], latents: torch.Tensor) -> list[int]:
        """Read back the trim points once for adjacent rows with the same settings."""

        def settings(plan):
            req = plan.req
            if req.trim_tail:
                return (
                    max(1, int(req.tail_window_size)),
                    float(req.tail_std_threshold),
                    float(req.tail_mean_threshold),
                )
            return None

        keep = [plan.target_samples for plan in plans]
        start = 0
        for options, group in groupby(plans, settings):
            stop = start + len(list(group))
            if options is not None:
                frames = find_flattening_points(latents[start:stop], *options)
                for i, frame in enumerate(frames.tolist(), start):
                    if frame > 0:
                        keep[i] = min(keep[i], frame * self._hop_length)
            start = stop
        return keep


# One runtime shared by a process, for callers that serve one model at a time.
_RUNTIME_CACHE_LOCK = threading.Lock()
_RUNTIME_CACHE_VALUE: InferenceRuntime | None = None


def get_cached_runtime(key: RuntimeKey) -> tuple[InferenceRuntime, bool]:
    """The process-wide runtime for ``key`` and whether this call loaded it.

    A runtime for another key is unloaded once the new one is built. If the keys differ only
    in ``split_rare_tokens``, the loaded runtime is switched and kept.
    """
    global _RUNTIME_CACHE_VALUE
    with _RUNTIME_CACHE_LOCK:
        old_runtime = _RUNTIME_CACHE_VALUE
        # Compare with the runtime's own key: set_split_rare_tokens() changes it.
        if old_runtime is not None:
            cached_key = old_runtime.key
            if replace(cached_key, split_rare_tokens=key.split_rare_tokens) == key:
                if cached_key != key:
                    old_runtime.set_split_rare_tokens(key.split_rare_tokens)
                return old_runtime, False

        runtime = InferenceRuntime.from_key(key)
        _RUNTIME_CACHE_VALUE = runtime

    if old_runtime is not None:
        old_runtime.unload()

    return runtime, True


def clear_cached_runtime() -> None:
    """Unload the process-wide runtime, if there is one."""
    global _RUNTIME_CACHE_VALUE
    with _RUNTIME_CACHE_LOCK:
        runtime = _RUNTIME_CACHE_VALUE
        _RUNTIME_CACHE_VALUE = None

    if runtime is not None:
        runtime.unload()
