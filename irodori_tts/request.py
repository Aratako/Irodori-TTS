"""What a caller asks the inference runtime for and gets back.

``SamplingRequest`` describes one utterance, ``SamplingResult`` is its audio. The rest of
the module is what the runtime needs to know about requests before it touches the model:
which requests may share a batch (:func:`batch_compatibility_key`), and the checks that turn
the fields of a request into the resolved values of a :class:`RequestPlan`.

Units: ``*_seconds`` are seconds of audio, ``*_len`` are token counts, frames are codec
latent frames (``codec.FRAMES_PER_SECOND`` per second).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from .guidance import DEFAULT_TAG_SCALE, CfgGuidance
from .text_normalization import normalize_text, tag_dropout_text

DEFAULT_RF_STEPS = 40
NONUNIFORM_RF_STEPS = 24
DEFAULT_MEANFLOW_STEPS = 4
# Flow time down to which speaker_kv_scale applies when a request sets no speaker_kv_min_t.
DEFAULT_SPEAKER_KV_MIN_T = 0.9
# Values of ``lora_adapter`` that select the base model, like None.
BASE_MODEL_ADAPTER_NAMES = {"", "none", "null", "off", "disable", "disabled", "base"}


@dataclass
class SamplingRequest:
    """One utterance to synthesize.

    The speaker comes from at most one source: reference audio (``ref_wav`` / ``ref_wavs``
    / ``ref_latent`` / ``ref_latents``), a Speaker Inversion embedding (``ref_embed``) or a
    ``voice_caption``. A continuation gives the preceding audio (``continuation_wav`` or
    ``continuation_latent``) with its transcript (``original_text``); ``text`` is then only
    what is spoken next.

    ``cfg_guidance_mode`` and the ``cfg_*``, ``truncation_factor``, ``rescale_*``,
    ``speaker_kv_*``, ``speaker_uncond_mode``, ``t_schedule_mode`` and ``sway_coeff`` fields
    apply to RF models; a MeanFlow model has its guidance distilled in and ignores them.
    """

    text: str

    # --- conditions
    voice_caption: str | None = None
    style_caption: str | None = None
    # Paths. The plural forms are concatenated in the given order.
    ref_wav: str | None = None
    ref_wavs: list[str] | None = None
    ref_latent: str | None = None
    ref_latents: list[str] | None = None
    ref_embed: str | None = None
    # Loudness target of reference waveforms before encoding; None leaves the level alone,
    # and ref_ensure_max then only scales down a clip that peaks above 1.
    ref_normalize_db: float | None = -16.0
    ref_ensure_max: bool = True
    # None selects the cap the checkpoint was trained with (30 s if it had none). A
    # non-positive value disables the cap; NaN and infinity are errors.
    max_ref_seconds: float | None = None
    original_text: str | None = None
    continuation_wav: str | None = None
    continuation_latent: str | None = None
    # Token limits; None uses the limits the checkpoint was trained with.
    max_text_len: int | None = None
    max_voice_len: int | None = None
    max_style_len: int | None = None
    # Runtime LoRA adapter directory; None (or a name such as "none", see
    # BASE_MODEL_ADAPTER_NAMES) runs the base model.
    lora_adapter: str | None = None

    # --- length of the generated audio
    # None lets the Duration Predictor decide; duration_scale then stretches its result.
    seconds: float | None = None
    duration_scale: float = 1.0
    min_seconds: float = 0.5
    # None uses the training clip length, which is also the upper bound.
    max_seconds: float | None = None

    # --- sampling
    # An explicit step count uses a linear grid unless a schedule is also supplied.
    num_steps: int | None = None
    # None draws a random seed; candidate i uses seed + 100000 * i.
    seed: int | None = None
    num_candidates: int = 1
    cfg_guidance_mode: str = "independent"
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 5.0
    cfg_scale_voice: float = 3.0
    cfg_scale_style: float = 5.0
    # Guidance of the transcript's annotation tags.
    cfg_scale_tag: float = DEFAULT_TAG_SCALE
    # Guidance interval in flow time (t=1 is noise). The weak conditions guide only at high
    # noise (see guidance.CfgGuidance).
    cfg_min_t: float = 0.5
    cfg_max_t: float = 1.0
    cfg_min_t_voice: float = 0.7
    cfg_min_t_style: float = 0.7
    cfg_min_t_tag: float = 0.7
    truncation_factor: float | None = None
    rescale_k: float | None = None
    rescale_sigma: float | None = None
    context_kv_cache: bool = True
    speaker_kv_scale: float | None = None
    speaker_kv_min_t: float | None = None
    speaker_kv_max_layers: int | None = None
    speaker_uncond_mode: str = "mask"
    t_schedule_mode: str = "auto"
    sway_coeff: float = -1.0

    # --- decoding
    # "sequential" decodes one candidate at a time, "batch" all at once.
    decode_mode: str = "sequential"
    # Cut each candidate where its latent goes flat (see audio_io.find_flattening_point);
    # tail_window_size is in frames.
    trim_tail: bool = True
    tail_window_size: int = 20
    tail_std_threshold: float = 0.05
    tail_mean_threshold: float = 0.1

    # NVIDIA CUDA Graph replay of the selected sampler.
    rf_cuda_graph: bool = True
    mf_cuda_graph: bool = True

    # Split only automatic, unbounded utterances that exceed a single pass.
    split_long_text: bool = True

    @property
    def speaker_kind(self) -> str:
        """Where the speaker condition comes from: ``"embed"`` (a Speaker Inversion
        embedding), ``"reference"`` (reference audio) or ``"none"``."""
        if self.ref_embed is not None:
            return "embed"
        if any((self.ref_wav, self.ref_wavs, self.ref_latent, self.ref_latents)):
            return "reference"
        return "none"

    @property
    def uses_speaker(self) -> bool:
        """Whether the request is conditioned on a speaker."""
        return self.speaker_kind != "none"

    @property
    def uses_speaker_noise(self) -> bool:
        return str(self.speaker_uncond_mode).strip().lower() == "noise"

    @property
    def lora_adapter_dir(self) -> str | None:
        """The adapter directory the request names, as written, or None for the base model."""
        if self.lora_adapter is None:
            return None
        name = str(self.lora_adapter).strip()
        return None if name.lower() in BASE_MODEL_ADAPTER_NAMES else name

    def guidance(self) -> CfgGuidance:
        """The guidance scales and intervals this request asks for."""
        return CfgGuidance(
            scale_text=float(self.cfg_scale_text),
            scale_speaker=float(self.cfg_scale_speaker),
            scale_voice=float(self.cfg_scale_voice),
            scale_style=float(self.cfg_scale_style),
            scale_tag=float(self.cfg_scale_tag),
            min_t=float(self.cfg_min_t),
            max_t=float(self.cfg_max_t),
            min_t_voice=float(self.cfg_min_t_voice),
            min_t_style=float(self.cfg_min_t_style),
            min_t_tag=float(self.cfg_min_t_tag),
        )

    @property
    def separate_tag_scale(self) -> float | None:
        """The tag scale if tags need their own (tag-drop) branch, else None (see
        ``CfgGuidance.needs_tag_branch``)."""
        guidance = self.guidance()
        return guidance.scale_tag if guidance.needs_tag_branch else None


@dataclass
class SamplingResult:
    """The audio of one request.

    ``audios`` holds one (1, samples) tensor per candidate at ``sample_rate`` Hz, and
    ``audio`` is the first of them. ``stage_timings`` lists (stage name, seconds) in
    execution order, ``total_to_decode`` is the seconds from the end of request validation
    to the finished (decoded and watermarked) audio, and ``messages`` are the ``info:`` /
    ``warning:`` notes for the user.
    """

    audio: torch.Tensor
    audios: list[torch.Tensor]
    sample_rate: int
    stage_timings: list[tuple[str, float]]
    total_to_decode: float
    used_seed: int
    messages: list[str]


# ------------------------------------------------------------------------------- batching


def conditioning_text(req: SamplingRequest, normalized_text: str) -> str:
    """The transcript the model is conditioned on: ``normalized_text``, preceded by the
    transcript of the continuation audio if there is one."""
    if req.original_text:
        normalized_text = normalize_text(req.original_text, preserve_tags=True) + normalized_text
    return normalized_text.strip()


def has_droppable_tags(req: SamplingRequest) -> bool:
    """Whether the request's transcript has annotation tags that a tag-drop branch removes."""
    full_text = conditioning_text(req, normalize_text(req.text, preserve_tags=True))
    return tag_dropout_text(full_text) is not None


def shared_tag_scale(requests: Sequence[SamplingRequest]) -> float | None:
    """The tag scale of a batch, or None if no row needs a tag-drop branch.

    Only a tagged transcript can set it. Plain rows may join that batch regardless of the
    tag scale they ask for, since they have no tags to guide.
    """
    for req in requests:
        if req.separate_tag_scale is not None and has_droppable_tags(req):
            return req.separate_tag_scale
    return None


def batch_compatibility_key(
    req: SamplingRequest, *, plain_tag_scale: float | None = None
) -> tuple | None:
    """Requests with equal keys can share one ``synthesize_batch`` call; None means the
    request must run alone.

    A batch runs one sampler with one set of guidance settings, and the set of conditions
    that are present decides which guidance branches exist, so both are part of the key.
    ``plain_tag_scale`` is the batch's tag scale (:func:`shared_tag_scale`), which a
    request without tags adopts.
    """
    if req.uses_speaker_noise:
        return None
    # With only tag guidance enabled on the text axis, alternating CFG has a
    # text turn only for transcripts with droppable tags.
    tag_scale = req.separate_tag_scale
    has_tags = (tag_scale is not None or plain_tag_scale is not None) and has_droppable_tags(req)
    tag_only_turn = (
        str(req.cfg_guidance_mode).strip().lower() == "alternating"
        and req.cfg_scale_text <= 0
        and has_tags
        and tag_scale is not None
        and tag_scale > 0
    )
    return (
        req.lora_adapter_dir,
        req.num_steps,
        req.cfg_guidance_mode,
        req.cfg_scale_text,
        tag_scale if has_tags else plain_tag_scale,
        tag_only_turn,
        req.cfg_scale_speaker,
        req.cfg_scale_voice,
        req.cfg_scale_style,
        req.cfg_min_t,
        req.cfg_max_t,
        req.cfg_min_t_voice,
        req.cfg_min_t_style,
        req.cfg_min_t_tag,
        req.truncation_factor,
        req.rescale_k,
        req.rescale_sigma,
        req.context_kv_cache,
        req.rf_cuda_graph,
        req.mf_cuda_graph,
        req.speaker_kv_scale,
        req.speaker_kv_min_t,
        req.speaker_kv_max_layers,
        req.speaker_uncond_mode,
        req.t_schedule_mode,
        req.sway_coeff,
        req.max_text_len,
        req.speaker_kind,
        req.voice_caption is not None and req.voice_caption.strip() != "",
        req.style_caption is not None and req.style_caption.strip() != "",
    )


def check_batch_compatible(requests: Sequence[SamplingRequest], *, tag_scale: float | None) -> None:
    """Raise unless ``requests`` can share one batch with the tag scale ``tag_scale``."""
    if len(requests) <= 1:
        return
    first_key = batch_compatibility_key(requests[0], plain_tag_scale=tag_scale)
    if first_key is None:
        raise ValueError("Request 0 cannot run in a batch; see batch_compatibility_key.")
    for index, req in enumerate(requests[1:], start=1):
        if batch_compatibility_key(req, plain_tag_scale=tag_scale) != first_key:
            raise ValueError(
                f"Request {index} cannot share a batch with request 0; see batch_compatibility_key."
            )


# --------------------------------------------------------------------- validating a request


@dataclass
class RequestPlan:
    """A request on its way through the runtime.

    Planning checks the request and resolves its defaults (the first block of fields);
    preparing it then loads its inputs and fixes the target length (the second block).
    """

    req: SamplingRequest
    messages: list[str]
    stage_timings: list[tuple[str, float]]
    uses_speaker: bool
    num_steps: int
    # Length of the audio to generate, in seconds: the manual length if the request sets
    # one, and the bounds applied to it or to the predicted length.
    manual_seconds: float | None
    duration_scale: float
    min_seconds: float
    max_seconds: float
    num_candidates: int
    decode_mode: str
    # The new text, normalized; the transcript of a continuation is not part of it.
    normalized_text: str
    # Token limits of the transcript and of the voice and style captions.
    max_text_len: int
    max_voice_len: int
    max_style_len: int
    guidance: CfgGuidance
    # Keyword arguments of rf.sample_euler_rf_cfg; unused for a MeanFlow model.
    rf_options: dict[str, Any]
    used_seed: int

    # One row per candidate, as model.encode_conditions reads it.
    condition_batch: dict[str, torch.Tensor] | None = None
    # (frames, latent_dim) on the CPU: the most recent audio before the target; no frames
    # without a continuation.
    history_latent: torch.Tensor | None = None
    target_frames: int = 0
    target_samples: int = 0
    chunks: list[str] | None = None
    speaker_inputs: dict[str, torch.Tensor] | None = None

    @property
    def can_split(self) -> bool:
        return (
            self.req.split_long_text
            and self.manual_seconds is None
            and self.req.max_seconds is None
            and not self.req.original_text
        )


def check_condition_inputs(req: SamplingRequest) -> None:
    """Raise on condition fields that are out of range or contradict each other."""
    if req.max_ref_seconds is not None and not math.isfinite(req.max_ref_seconds):
        raise ValueError(
            "max_ref_seconds must be a finite number (a value <= 0 disables the cap), "
            f"got {req.max_ref_seconds}"
        )
    if not math.isfinite(req.cfg_scale_tag) or req.cfg_scale_tag < 0:
        raise ValueError("cfg_scale_tag must be finite and nonnegative")
    if req.continuation_wav and req.continuation_latent:
        raise ValueError("Specify one continuation audio source")
    if bool(req.continuation_wav or req.continuation_latent) != bool(
        req.original_text and req.original_text.strip()
    ):
        raise ValueError("Continuation requires original_text and original audio")
    if req.uses_speaker and (req.voice_caption or "").strip():
        raise ValueError(
            "voice_caption cannot be combined with a speaker reference "
            "(reference audio or a Speaker Inversion embedding); choose one"
        )


def default_rf_steps(device: torch.device) -> int:
    if device.type == "cuda" and torch.version.cuda is not None:
        return NONUNIFORM_RF_STEPS
    return DEFAULT_RF_STEPS


def resolve_schedule(
    req: SamplingRequest, *, is_meanflow: bool, device: torch.device
) -> tuple[int, str]:
    """Only an implicit RF schedule on NVIDIA selects the short nonuniform grid."""
    mode = req.t_schedule_mode.strip().lower()
    if is_meanflow:
        default, mode = DEFAULT_MEANFLOW_STEPS, "linear"
    elif mode == "auto" and req.num_steps is None:
        default = default_rf_steps(device)
        mode = "nonuniform" if default == NONUNIFORM_RF_STEPS else "linear"
    else:
        if mode == "auto":
            mode = "linear"
        default = NONUNIFORM_RF_STEPS if mode == "nonuniform" else DEFAULT_RF_STEPS
    num_steps = default if req.num_steps is None else int(req.num_steps)
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {req.num_steps}")
    return num_steps, mode


def resolve_duration_bounds(
    req: SamplingRequest, *, clip_seconds: float
) -> tuple[float | None, float, float, float]:
    """``(manual_seconds, duration_scale, min_seconds, max_seconds)`` of a request.

    These bounds apply to one pass. The runtime checks whether automatic speech
    needs several passes before applying the clip limit.
    """
    manual_seconds = None if req.seconds is None else float(req.seconds)
    if manual_seconds is not None and (not math.isfinite(manual_seconds) or manual_seconds <= 0):
        raise ValueError(f"seconds must be > 0 when provided, got {req.seconds}")
    duration_scale = float(req.duration_scale)
    if not math.isfinite(duration_scale) or duration_scale <= 0:
        raise ValueError(f"duration_scale must be > 0, got {duration_scale}")
    min_seconds = float(req.min_seconds)
    max_seconds = (
        clip_seconds if req.max_seconds is None else min(float(req.max_seconds), clip_seconds)
    )
    if not math.isfinite(min_seconds) or min_seconds <= 0:
        raise ValueError(f"min_seconds must be > 0, got {min_seconds}")
    if math.isnan(max_seconds) or max_seconds < min_seconds:
        raise ValueError(
            f"max_seconds must be >= min_seconds, got min={min_seconds} max={max_seconds}"
        )
    return manual_seconds, duration_scale, min_seconds, max_seconds


def resolve_decode_options(req: SamplingRequest) -> tuple[int, str]:
    """``(num_candidates, decode_mode)`` of a request."""
    num_candidates = int(req.num_candidates)
    if num_candidates <= 0:
        raise ValueError(f"num_candidates must be > 0, got {num_candidates}")
    decode_mode = str(req.decode_mode).strip().lower()
    if decode_mode not in {"sequential", "batch"}:
        raise ValueError(
            f"Unsupported decode_mode={req.decode_mode!r}. Expected one of: sequential, batch."
        )
    return num_candidates, decode_mode


def resolve_text(req: SamplingRequest) -> str:
    """The normalized text of a request."""
    normalized_text = normalize_text(str(req.text), preserve_tags=True)
    if not normalized_text.strip():
        raise ValueError("text became empty after normalization.")
    return normalized_text


def resolve_token_limits(
    req: SamplingRequest, *, default_text: int, default_voice: int, default_style: int
) -> tuple[int, int, int]:
    """``(max_text_len, max_voice_len, max_style_len)`` of a request: its own limits, else
    the given defaults."""
    limits = []
    for name, default in (
        ("max_text_len", default_text),
        ("max_voice_len", default_voice),
        ("max_style_len", default_style),
    ):
        requested = getattr(req, name)
        limit = default if requested is None else int(requested)
        if limit <= 0:
            raise ValueError(f"{name} must be > 0, got {limit}")
        limits.append(limit)
    return tuple(limits)


def resolve_noise_options(req: SamplingRequest) -> dict[str, float | None]:
    """The request's initial-noise truncation and temporal score rescaling, as sampler
    arguments."""
    truncation_factor = None if req.truncation_factor is None else float(req.truncation_factor)
    rescale_k = None if req.rescale_k is None else float(req.rescale_k)
    rescale_sigma = None if req.rescale_sigma is None else float(req.rescale_sigma)
    if truncation_factor is not None and truncation_factor <= 0:
        raise ValueError(f"truncation_factor must be > 0, got {truncation_factor}")
    if (rescale_k is None) != (rescale_sigma is None):
        raise ValueError("rescale_k and rescale_sigma must be set together.")
    if rescale_k is not None and rescale_k <= 0:
        raise ValueError(f"rescale_k must be > 0, got {rescale_k}")
    if rescale_sigma is not None and rescale_sigma <= 0:
        raise ValueError(f"rescale_sigma must be > 0, got {rescale_sigma}")
    return {
        "truncation_factor": truncation_factor,
        "rescale_k": rescale_k,
        "rescale_sigma": rescale_sigma,
    }


def resolve_speaker_kv_options(
    req: SamplingRequest, *, uses_speaker: bool
) -> tuple[dict[str, float | int | None], list[str]]:
    """The request's speaker key/value scaling as sampler arguments, and the notes about
    it. The scaling is dropped when the request has no speaker."""
    scale = None if req.speaker_kv_scale is None else float(req.speaker_kv_scale)
    min_t = None
    max_layers = None if req.speaker_kv_max_layers is None else int(req.speaker_kv_max_layers)
    messages: list[str] = []
    if scale is not None and not uses_speaker:
        messages.append(
            "info: speaker conditioning is disabled for this request; ignoring speaker_kv_scale."
        )
        scale = None
    elif scale is not None:
        if scale <= 0:
            raise ValueError(f"speaker_kv_scale must be > 0, got {scale}")
        min_t = (
            DEFAULT_SPEAKER_KV_MIN_T
            if req.speaker_kv_min_t is None
            else float(req.speaker_kv_min_t)
        )
        if not (0.0 <= min_t <= 1.0):
            raise ValueError(f"speaker_kv_min_t must be in [0, 1], got {min_t}")
        if max_layers is not None and max_layers < 0:
            raise ValueError(f"speaker_kv_max_layers must be >= 0 when specified, got {max_layers}")
    return {
        "speaker_kv_scale": scale,
        "speaker_kv_max_layers": max_layers,
        "speaker_kv_min_t": min_t,
    }, messages


def resolve_guidance(
    req: SamplingRequest, *, is_meanflow: bool, uses_speaker: bool, num_steps: int
) -> tuple[CfgGuidance, str, list[str]]:
    """``(guidance, guidance mode, notes)`` for a request on its own.

    Speaker guidance is switched off for a request without a speaker. A MeanFlow model was
    distilled from guided targets and takes no guidance at inference.
    """
    guidance = req.guidance()
    if is_meanflow:
        return (
            replace(guidance, scale_text=0.0, scale_speaker=0.0),
            "independent",
            [
                f"info: MeanFlow checkpoint uses fused training-time CFG with "
                f"{num_steps} NFE; runtime CFG and RF sampler controls are ignored."
            ],
        )
    mode = str(req.cfg_guidance_mode).strip().lower()
    if mode not in {"independent", "alternating"}:
        raise ValueError(
            f"Unsupported cfg_guidance_mode={req.cfg_guidance_mode!r}. "
            "Expected one of: independent, alternating."
        )
    messages: list[str] = []
    if not uses_speaker:
        if guidance.scale_speaker > 0.0:
            messages.append(
                "info: speaker conditioning is disabled for this checkpoint or request; "
                "ignoring cfg_scale_speaker."
            )
        guidance = replace(guidance, scale_speaker=0.0)
    return guidance, mode, messages
