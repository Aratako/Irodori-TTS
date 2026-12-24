#!/usr/bin/env python3
"""Command-line inference: synthesize one text to one WAV file per candidate.

Every option is named after the field it sets: ``--cfg-scale-text`` sets
``SamplingRequest.cfg_scale_text``, ``--model-precision`` sets ``RuntimeKey.model_precision``.
The runtime key and the request are built from the parsed options by field name, so adding
an option for a field takes one ``add_argument`` call and nothing else.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import MISSING, fields
from pathlib import Path

from irodori_tts.devices import QK_PRECISIONS, RUNTIME_PRECISIONS
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    download_hf_checkpoint,
    save_wav,
)

# Options of this script itself; they are not fields of the runtime key or the request.
# (``--checkpoint`` is resolved to the path that becomes ``RuntimeKey.checkpoint``.)
CLI_ONLY_OPTIONS = {"checkpoint", "hf_checkpoint", "output_wav", "show_timings", "predict_seconds"}
# Request fields that have no option.
FIELDS_WITHOUT_OPTION = {"min_seconds"}

_FIELD_DEFAULTS = {
    field.name: field.default
    for cls in (RuntimeKey, SamplingRequest)
    for field in fields(cls)
    if field.default is not MISSING
}


def _parse_optional_float(value: str) -> float | None:
    raw = str(value).strip().lower()
    if raw in {"none", "null", "off", "disable", "disabled"}:
        return None
    try:
        out = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected float or one of [none, null, off, disable, disabled]."
        ) from exc
    if not math.isfinite(out):
        raise argparse.ArgumentTypeError(f"Expected finite float for value={value!r}.")
    return out


def _add(group, field_name: str, **options) -> None:
    """Add the option of a ``RuntimeKey`` / ``SamplingRequest`` field: ``--field-name``,
    with the field's default unless ``options`` gives another."""
    if "default" not in options and not options.get("required"):
        options["default"] = _FIELD_DEFAULTS[field_name]
    group.add_argument("--" + field_name.replace("_", "-"), dest=field_name, **options)


def _add_flag(group, field_name: str, **options) -> None:
    """Add the ``--field-name`` / ``--no-field-name`` pair of a boolean field."""
    _add(group, field_name, action=argparse.BooleanOptionalAction, **options)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inference for Irodori-TTS.", allow_abbrev=False)

    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument(
        "--checkpoint",
        default=None,
        help="Local model checkpoint path (.pt or .safetensors).",
    )
    checkpoint.add_argument(
        "--hf-checkpoint",
        default=None,
        help=(
            "Hugging Face model repo id or repo/subfolder containing model.safetensors "
            "(e.g. your-org/your-model or your-org/your-model/int8-weight-only)."
        ),
    )
    parser.add_argument("--output-wav", default="output.wav")
    parser.add_argument(
        "--predict-seconds",
        action="store_true",
        help=(
            "Print the length in seconds that would be generated for these inputs and exit "
            "without generating audio. Use it to fit a text to a target length."
        ),
    )
    parser.add_argument(
        "--show-timings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Print per-stage timings from post-model-load through latent decode (default: enabled)."
        ),
    )

    runtime = parser.add_argument_group("runtime (RuntimeKey)")
    _add(
        runtime,
        "model_device",
        default=default_runtime_device(),
        help="Model inference device (e.g. cuda, mps, cpu).",
    )
    _add(
        runtime,
        "model_precision",
        choices=RUNTIME_PRECISIONS,
        help="Model precision for weights/compute.",
    )
    _add_flag(
        runtime,
        "low_vram",
        help="Keep idle CUDA model and codec weights in system RAM between inference phases.",
    )
    _add_flag(
        runtime,
        "pin_memory",
        help="Use page-locked RAM for faster uploads in low-VRAM mode. Disable to save host RAM.",
    )
    _add(
        runtime,
        "codec_device",
        default=default_runtime_device(),
        help="Codec device for reference encode/decode (e.g. cuda, mps, cpu).",
    )
    _add(
        runtime,
        "codec_precision",
        choices=RUNTIME_PRECISIONS,
        help="Codec precision for weights/compute.",
    )
    _add(
        runtime,
        "attention_precision",
        choices=QK_PRECISIONS,
        help="Attention Q/K format for MXFP8 and W4A8 model checkpoints.",
    )
    _add_flag(
        runtime,
        "model_fp16_accum",
        help="Allow FP16 accumulation in fused FP16 DiT attention and projections.",
    )
    _add_flag(
        runtime,
        "decoder_fp16_accum",
        help="Allow FP16 accumulation in sensitive FP16 DACVAE decoder kernels.",
    )
    _add_flag(
        runtime,
        "model_deterministic",
        help="Exclude atomic split-K reductions from fused DiT projections.",
    )
    _add_flag(
        runtime,
        "codec_deterministic_encode",
        help="Use deterministic DACVAE encode path (default: enabled).",
    )
    _add_flag(
        runtime,
        "codec_deterministic_decode",
        help="Use deterministic DACVAE decode path (default: enabled).",
    )
    _add(runtime, "codec_repo")
    _add_flag(
        runtime,
        "split_rare_tokens",
        help=(
            "Encode the text without rare long tokens of the modernbert-ja-310m tokenizer, "
            "which the model can misread; captions and annotation tags are unaffected. "
            "The rule was tuned by listening tests on v4.1 Small and is not yet evaluated "
            "on v5 (default: disabled; an error for checkpoints with another tokenizer)."
        ),
    )

    text = parser.add_argument_group("text and captions")
    _add(text, "text", required=True)
    _add(
        text,
        "voice_caption",
        help="Voice description; mutually exclusive with speaker references.",
    )
    _add(text, "style_caption")
    _add(
        text,
        "max_text_len",
        type=int,
        help=(
            "Maximum token length for text conditioning. "
            "Defaults to the max_text_len stored in the checkpoint, else the training default."
        ),
    )
    _add(text, "max_voice_len", type=int)
    _add(text, "max_style_len", type=int)
    _add(
        text,
        "lora_adapter",
        help=(
            "Optional PEFT LoRA adapter directory to load dynamically for this inference run. "
            "The adapter is applied at runtime and is not merged into the base checkpoint."
        ),
    )

    reference = parser.add_argument_group("speaker reference").add_mutually_exclusive_group()
    _add(reference, "ref_wav", help="Reference waveform path for speaker conditioning.")
    _add(
        reference,
        "ref_wavs",
        nargs="+",
        metavar="PATH",
        help=(
            "Reference waveform paths to encode separately and concatenate in input order "
            "before applying the checkpoint's maximum reference length."
        ),
    )
    _add(reference, "ref_latent", help="Reference latent (.pt) path for speaker conditioning.")
    _add(
        reference,
        "ref_latents",
        nargs="+",
        metavar="PATH",
        help=(
            "Reference latent (.pt) paths to concatenate in input order before applying "
            "the checkpoint's maximum reference length."
        ),
    )
    _add(
        reference,
        "ref_embed",
        help="Speaker Inversion embedding (.speaker.safetensors) path for speaker conditioning.",
    )

    reference_options = parser.add_argument_group("reference audio processing")
    _add(
        reference_options,
        "max_ref_seconds",
        type=float,
        help=(
            "Maximum reference duration in seconds. By default, use the cap the checkpoint "
            "was trained with. Set <=0 to disable the cap."
        ),
    )
    _add(
        reference_options,
        "ref_normalize_db",
        type=_parse_optional_float,
        help=(
            "Target loudness (dB/LUFS-like) for reference audio before DACVAE encode "
            "(e.g. -16.0). Set to 'none' to disable. Default: -16."
        ),
    )
    _add_flag(
        reference_options,
        "ref_ensure_max",
        help=(
            "Scale reference audio down only when peak exceeds 1.0 after optional loudness "
            "normalization. Effective only when --ref-normalize-db is none/null/off "
            "(default: enabled)."
        ),
    )

    continuation = parser.add_argument_group("continuation")
    _add(
        continuation,
        "original_text",
        help="Transcript of continuation audio; --text is the new text",
    )
    _add(continuation, "continuation_wav")
    _add(continuation, "continuation_latent")

    length = parser.add_argument_group("length")
    _add_flag(
        length,
        "split_long_text",
        help="Automatically split text that exceeds one pass in automatic duration mode.",
    )
    _add(
        length,
        "seconds",
        type=float,
        help=(
            "Manual output duration in seconds. If omitted, the Duration Predictor sets it; "
            "required for checkpoints without a trained Duration Predictor."
        ),
    )
    _add(
        length,
        "max_seconds",
        type=float,
        help="Bound the output to one pass of at most this many seconds.",
    )
    _add(
        length,
        "duration_scale",
        type=float,
        help="Scale predicted duration when --seconds is omitted (>1 longer, <1 shorter).",
    )

    sampling = parser.add_argument_group("sampling")
    _add(
        sampling,
        "num_steps",
        type=int,
        help="Defaults to 40 steps for RF and 4 for MeanFlow.",
    )
    _add(
        sampling,
        "seed",
        type=int,
        help="Sampling seed. If omitted, a random seed is generated per request.",
    )
    _add(
        sampling,
        "num_candidates",
        type=int,
        help="Number of candidates to generate in a single batched sampling pass.",
    )
    _add(
        sampling,
        "t_schedule_mode",
        choices=["linear", "nonuniform", "sway"],
        help="RF uses uniform steps by default. Select nonuniform for the 24-step schedule.",
    )
    _add(
        sampling,
        "sway_coeff",
        type=float,
        help="Sway Sampling coefficient used when --t-schedule-mode=sway.",
    )
    _add(
        sampling,
        "truncation_factor",
        type=float,
        help=(
            "Scale initial Gaussian noise before Euler sampling "
            "(e.g., 0.8 flat / 0.9 sharp). Default: disabled."
        ),
    )
    _add(
        sampling,
        "rescale_k",
        type=float,
        help=(
            "Temporal score rescaling k (Xu et al., 2025). "
            "Set together with --rescale-sigma. Default: disabled."
        ),
    )
    _add(
        sampling,
        "rescale_sigma",
        type=float,
        help=(
            "Temporal score rescaling sigma (Xu et al., 2025). "
            "Set together with --rescale-k. Default: disabled."
        ),
    )
    _add_flag(
        sampling,
        "context_kv_cache",
        help=(
            "Precompute per-layer text/speaker context K/V projections for faster sampling "
            "(default: enabled)."
        ),
    )

    _add_flag(
        sampling,
        "rf_cuda_graph",
        help="Reuse CUDA Graphs for RF inference on NVIDIA GPUs (default: on).",
    )
    _add_flag(
        sampling,
        "mf_cuda_graph",
        help="Reuse CUDA Graphs for MeanFlow inference on NVIDIA GPUs (default: on).",
    )

    guidance = parser.add_argument_group("classifier-free guidance (RF checkpoints)")
    _add(
        guidance,
        "cfg_guidance_mode",
        choices=["independent", "alternating"],
        help=(
            "CFG formulation. "
            "'independent': each enabled condition uses its own uncond pass, "
            "'alternating': alternate enabled condition unconds each step."
        ),
    )
    _add(guidance, "cfg_scale_text", type=float)
    _add(guidance, "cfg_scale_speaker", type=float)
    _add(guidance, "cfg_scale_voice", type=float)
    _add(guidance, "cfg_scale_style", type=float)
    _add(
        guidance,
        "cfg_scale_tag",
        type=float,
        help="RF guidance for all annotation tags together.",
    )
    _add(guidance, "cfg_min_t", type=float)
    _add(guidance, "cfg_max_t", type=float)
    for name in ("voice", "style", "tag"):
        _add(
            guidance,
            f"cfg_min_t_{name}",
            type=float,
            help=f"RF: {name} guidance starts at this t (t=1 is noise; text/ref use --cfg-min-t).",
        )
    _add(
        guidance,
        "speaker_kv_scale",
        type=float,
        help=(
            "Force-speaker mode: scale speaker K/V projections by this factor (>1 strengthens speaker identity). "
            "Default: disabled."
        ),
    )
    _add(
        guidance,
        "speaker_kv_min_t",
        type=float,
        default=0.9,
        help=(
            "Disable speaker KV scaling after crossing this timestep threshold "
            "(applies while t >= value). Default: 0.9."
        ),
    )
    _add(
        guidance,
        "speaker_kv_max_layers",
        type=int,
        help="Apply speaker KV scaling only to first N diffusion layers (default: all layers).",
    )
    _add(
        guidance,
        "speaker_uncond_mode",
        choices=["mask", "noise"],
        help=(
            "Unconditional speaker embedding formulation. "
            "'mask': zero out the embedding (default, lower VRAM). "
            "'noise': replace with Gaussian noise of the same stddev as the reference embedding."
        ),
    )

    decoding = parser.add_argument_group("decoding")
    _add(
        decoding,
        "decode_mode",
        choices=["sequential", "batch"],
        help=(
            "Codec decode mode. "
            "'sequential': decode each candidate one-by-one (lower VRAM), "
            "'batch': decode all candidates at once (faster, higher VRAM)."
        ),
    )
    _add_flag(
        decoding,
        "trim_tail",
        help=(
            "Trim trailing near-zero latent region with Echo-style flattening heuristic "
            "(default: enabled)."
        ),
    )
    _add(decoding, "tail_window_size", type=int)
    _add(decoding, "tail_std_threshold", type=float)
    _add(decoding, "tail_mean_threshold", type=float)
    return parser


def unmapped_names(args: argparse.Namespace) -> set[str]:
    """Names that break the option-to-field mapping: parsed options that set no field, and
    fields that no option sets. Empty when the parser is consistent."""
    parsed = set(vars(args))
    key_fields = {field.name for field in fields(RuntimeKey)}
    request_fields = {field.name for field in fields(SamplingRequest)}
    stray = parsed - key_fields - request_fields - CLI_ONLY_OPTIONS
    unset = (key_fields | request_fields) - parsed - FIELDS_WITHOUT_OPTION
    return stray | unset | (key_fields & request_fields)


def _fields_from_args(cls, args: argparse.Namespace) -> dict:
    """The parsed options that are fields of the dataclass ``cls``."""
    return {
        field.name: getattr(args, field.name) for field in fields(cls) if hasattr(args, field.name)
    }


def _resolve_checkpoint_path(args: argparse.Namespace) -> str:
    if args.checkpoint is not None:
        checkpoint_path = Path(str(args.checkpoint)).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        print(f"[checkpoint] using local file: {checkpoint_path}", flush=True)
        return str(checkpoint_path)

    repo_id = str(args.hf_checkpoint).strip()
    if repo_id == "":
        raise ValueError("hf_checkpoint must be non-empty.")

    checkpoint_path = download_hf_checkpoint(repo_id)
    print(
        f"[checkpoint] downloaded model.safetensors from hf://{repo_id} -> {checkpoint_path}",
        flush=True,
    )
    return str(checkpoint_path)


def _print_timings(timings: list[tuple[str, float]], total_to_decode: float) -> None:
    print("[timing] ---- post-model-load to decode ----")
    for name, sec in timings:
        print(f"[timing] {name}: {sec * 1000.0:.1f} ms")
    print(f"[timing] total_to_decode: {total_to_decode:.3f} s")


def main() -> None:
    args = build_parser().parse_args()
    if args.speaker_kv_scale is None:
        # The threshold belongs to the scaling; without it the request leaves it unset.
        args.speaker_kv_min_t = None

    key = RuntimeKey(
        **{**_fields_from_args(RuntimeKey, args), "checkpoint": _resolve_checkpoint_path(args)}
    )
    runtime = InferenceRuntime.from_key(key)
    if args.predict_seconds:
        seconds = runtime.predict_seconds(
            SamplingRequest(**_fields_from_args(SamplingRequest, args))
        )
        print(f"Predicted: {seconds:.2f} s")
        return
    result = runtime.synthesize(
        SamplingRequest(**_fields_from_args(SamplingRequest, args)), log_fn=None
    )

    print(f"[seed] used_seed: {result.used_seed}")
    if int(args.num_candidates) == 1:
        out_path = save_wav(args.output_wav, result.audio, result.sample_rate)
        print(f"Saved: {out_path}")
    else:
        base_path = Path(str(args.output_wav))
        suffix = base_path.suffix if base_path.suffix else ".wav"
        for i, audio in enumerate(result.audios, start=1):
            out_path = base_path.with_name(f"{base_path.stem}_{i:03d}{suffix}")
            saved = save_wav(out_path, audio, result.sample_rate)
            print(f"Saved[{i}]: {saved}")
    if args.show_timings:
        _print_timings(result.stage_timings, result.total_to_decode)


if __name__ == "__main__":
    main()
