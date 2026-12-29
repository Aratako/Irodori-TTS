#!/usr/bin/env python3
"""Gradio web UI for Irodori-TTS v5.

The page collects plain values, and three small functions turn them into what the runtime
takes: :func:`build_runtime_key`, :func:`build_request` and :class:`CheckpointTraits` (what
the loaded checkpoint supports, which decides the controls that are shown). Requests are
checked by the runtime alone; its error messages are shown as they are.

Controls are registered under a name. A control named after a ``RuntimeKey`` or
``SamplingRequest`` field sets that field and starts at the field's default.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr
from safetensors import SafetensorError

from irodori_tts.checkpoint import (
    download_hf_packed_codec,
    meanflow_supports_voice_caption,
    read_safetensors_metadata,
)
from irodori_tts.codec import FRAMES_PER_SECOND
from irodori_tts.config import SamplingConfig
from irodori_tts.devices import QK_PRECISIONS, RUNTIME_DTYPES, RUNTIME_PRECISIONS
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    SamplingResult,
    clear_cached_runtime,
    default_runtime_device,
    download_hf_checkpoint,
    get_cached_runtime,
    list_available_runtime_devices,
    list_available_runtime_precisions,
    save_wav,
)
from irodori_tts.packed_weights import FORMAT, PACKED_PRECISIONS
from irodori_tts.request import (
    DEFAULT_MEANFLOW_STEPS,
    DEFAULT_RF_STEPS,
    DEFAULT_SPEAKER_KV_MIN_T,
)
from irodori_tts.token_split import SPLIT_TOKENIZER_REPO

DEFAULT_HF_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small"
MXFP8_REPO = "Aratako/Irodori-TTS-v5-Small-MXFP8"
MAX_CANDIDATES = 32
AUDIO_COLUMNS = 4
# Where the manual-length slider starts, in seconds.
INITIAL_MANUAL_SECONDS = 10.0
# Queue group of the actions that use or replace the cached runtime.
RUNTIME_CONCURRENCY_ID = "runtime"

SPEAKER_NONE = "none"
SPEAKER_VOICE_CAPTION = "voice_caption"
SPEAKER_REFERENCE = "reference"
SPEAKER_EMBEDDING = "embedding"
SPEAKER_SOURCE_CHOICES = [
    ("None", SPEAKER_NONE),
    ("Voice caption", SPEAKER_VOICE_CAPTION),
    ("Reference audio", SPEAKER_REFERENCE),
    ("Speaker embedding file", SPEAKER_EMBEDDING),
]

DURATION_AUTO = "auto"
DURATION_MANUAL = "manual"
DURATION_MODE_CHOICES = [
    ("Automatic (Duration Predictor)", DURATION_AUTO),
    ("Manual", DURATION_MANUAL),
]

SCOPED_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")
TEXT_ELEM_ID = "irodori-text"

KEY_DEFAULTS = {f.name: f.default for f in fields(RuntimeKey) if f.default is not MISSING}
REQUEST_DEFAULTS = {f.name: f.default for f in fields(SamplingRequest) if f.default is not MISSING}

# Request fields that a control of the same name sets directly.
MF_ONLY_FIELDS = ("mf_cuda_graph",)
RF_ONLY_FIELDS = (
    "rf_cuda_graph",
    "cfg_guidance_mode",
    "cfg_scale_text",
    "cfg_scale_speaker",
    "cfg_scale_voice",
    "cfg_scale_style",
    "cfg_scale_tag",
    "cfg_min_t",
    "cfg_max_t",
    "cfg_min_t_voice",
    "cfg_min_t_style",
    "cfg_min_t_tag",
    "truncation_factor",
    "rescale_k",
    "rescale_sigma",
    "speaker_kv_scale",
    "speaker_kv_min_t",
    "speaker_kv_max_layers",
    "speaker_uncond_mode",
    "t_schedule_mode",
    "sway_coeff",
)
COMMON_FIELDS = (
    "style_caption",
    "lora_adapter",
    "duration_scale",
    "split_long_text",
    "max_seconds",
    "num_steps",
    "num_candidates",
    "context_kv_cache",
    "max_text_len",
    "max_voice_len",
    "max_style_len",
    "decode_mode",
    "trim_tail",
    "tail_window_size",
    "tail_std_threshold",
    "tail_mean_threshold",
)
REFERENCE_FIELDS = ("ref_normalize_db", "ref_ensure_max", "max_ref_seconds")
# Fields typed into a text box that may stay blank, with the label an error names them by.
OPTIONAL_INT_FIELDS = {
    "num_steps": "Sampling steps",
    "speaker_kv_max_layers": "Speaker K/V scaling layers",
    "max_text_len": "Max text tokens",
    "max_voice_len": "Max voice caption tokens",
    "max_style_len": "Max style caption tokens",
}
OPTIONAL_FLOAT_FIELDS = {
    "truncation_factor": "Noise truncation factor",
    "rescale_k": "Score rescaling k",
    "rescale_sigma": "Score rescaling sigma",
    "speaker_kv_scale": "Speaker K/V scale",
    "speaker_kv_min_t": "Speaker K/V scaling down to t",
    "max_ref_seconds": "Max reference seconds",
    "max_seconds": "Max seconds",
}
KEY_FIELDS = tuple(f.name for f in fields(RuntimeKey) if f.name != "checkpoint")

Values = Mapping[str, Any]


# --------------------------------------------------------------- UI values -> runtime inputs


def _blank_to_none(value: Any) -> Any:
    """An empty or whitespace-only text box means "not set"."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _optional_int(value: Any, label: str) -> int | None:
    """The integer typed into a text box, or None if it is blank. (Seeds are 63-bit, more
    than a browser number input holds exactly, so they travel as text.)"""
    value = _blank_to_none(value)
    if value is None:
        return None
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{label} must be an integer or blank, got {value!r}") from exc


def _uploaded_paths(files: Any) -> list[str]:
    """Local paths of a file upload: none, one or several files."""
    if files is None:
        return []
    if not isinstance(files, (list, tuple)):
        files = [files]
    return [str(getattr(item, "name", item)) for item in files if item]


def resolve_checkpoint_path(checkpoint: str) -> str:
    """The local file of ``checkpoint``: a ``.safetensors`` / ``.pt`` path as it is, anything
    else downloaded as a Hugging Face repo id (``owner/repo`` or ``owner/repo/subfolder``)."""
    source = str(checkpoint or "").strip()
    if not source:
        raise ValueError("Enter a checkpoint path or a Hugging Face repo id.")
    if Path(source).suffix.lower() in {".pt", ".safetensors"}:
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return str(path)
    return download_hf_checkpoint(source.removeprefix("hf://"))


def resolve_codec_path(codec: str) -> str:
    """Use a hosted codec.safetensors when available, otherwise let DACVAE load the source."""
    source = codec.strip().removeprefix("hf://").rstrip("/")
    path = Path(source).expanduser()
    if path.is_file():
        return str(path)
    if (
        source == KEY_DEFAULTS["codec_repo"]
        or "/" not in source
        or path.suffix.lower() in {".pth", ".safetensors"}
        or path.is_absolute()
        or path.exists()
    ):
        return source
    return download_hf_packed_codec(source) or source


def _optional_float(value: Any, label: str) -> float | None:
    """The number typed into a text box, or None if it is blank."""
    value = _blank_to_none(value)
    if value is None:
        return None
    try:
        number = float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{label} must be a number or blank, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number or blank, got {value!r}")
    return number


def _setting(values: Values, name: str) -> Any:
    """The value of the control ``name`` as the request field of that name takes it."""
    if name in OPTIONAL_INT_FIELDS:
        return _optional_int(values[name], OPTIONAL_INT_FIELDS[name])
    if name in OPTIONAL_FLOAT_FIELDS:
        return _optional_float(values[name], OPTIONAL_FLOAT_FIELDS[name])
    return _blank_to_none(values[name])


def build_runtime_key(values: Values, *, checkpoint_path: str) -> RuntimeKey:
    """Use packed file headers before validating the device and looking up the runtime."""
    settings = {name: values[name] for name in KEY_FIELDS}
    for role, path in (("model", checkpoint_path), ("codec", settings["codec_repo"])):
        mode = _packed_precision(path)
        if mode is not None:
            settings[f"{role}_precision"] = mode
    return RuntimeKey(checkpoint=checkpoint_path, **settings)


def _speaker_fields(values: Values) -> dict[str, Any]:
    """The request fields of the selected speaker source. Inputs left in the panels of the
    other sources are not sent, so a request never names two sources."""
    source = values["speaker_source"]
    if source == SPEAKER_VOICE_CAPTION:
        return {"voice_caption": _blank_to_none(values["voice_caption"])}
    if source == SPEAKER_REFERENCE:
        settings = {name: _setting(values, name) for name in REFERENCE_FIELDS}
        return {"ref_wavs": _uploaded_paths(values["ref_wavs"]) or None, **settings}
    if source == SPEAKER_EMBEDDING:
        paths = _uploaded_paths(values["ref_embed"])
        return {"ref_embed": paths[0] if paths else None}
    return {}


def _continuation_fields(values: Values) -> dict[str, Any]:
    if not values["continuation_enabled"]:
        return {}
    return {
        "original_text": _blank_to_none(values["original_text"]),
        "continuation_wav": _blank_to_none(values["continuation_wav"]),
    }


def build_request(values: Values, *, is_meanflow: bool = False) -> SamplingRequest:
    """The request the page describes.

    A MeanFlow checkpoint has its guidance distilled in, so the RF-only controls (hidden
    for it) are left out and keep their defaults.
    """
    names = COMMON_FIELDS + (MF_ONLY_FIELDS if is_meanflow else RF_ONLY_FIELDS)
    settings = {name: _setting(values, name) for name in names}
    manual = values["duration_mode"] == DURATION_MANUAL
    return SamplingRequest(
        text=str(values["text"] or ""),
        seed=_optional_int(values["seed"], "Seed"),
        seconds=values["seconds"] if manual else None,
        **_speaker_fields(values),
        **_continuation_fields(values),
        **settings,
    )


# ------------------------------------------------------------------- what a checkpoint offers


@dataclass(frozen=True)
class CheckpointTraits:
    """What the page needs to know about the loaded checkpoint to show the right controls."""

    is_meanflow: bool = False
    supports_voice_caption: bool = True
    has_duration_predictor: bool = True
    # Longest audio of one generation, in seconds.
    max_seconds: float = SamplingConfig.max_clip_frames / FRAMES_PER_SECOND

    @classmethod
    def of(cls, runtime: InferenceRuntime) -> CheckpointTraits:
        return cls(
            is_meanflow=runtime.is_meanflow,
            supports_voice_caption=meanflow_supports_voice_caption(
                runtime.model_cfg, runtime.train_cfg
            ),
            has_duration_predictor=bool(runtime.model_cfg.use_duration_predictor),
            max_seconds=runtime.defaults.max_clip_frames / FRAMES_PER_SECOND,
        )

    @property
    def default_steps(self) -> int:
        return DEFAULT_MEANFLOW_STEPS if self.is_meanflow else DEFAULT_RF_STEPS

    @property
    def kind(self) -> str:
        return "MeanFlow" if self.is_meanflow else "RF"


# The page before any checkpoint is loaded: everything an RF checkpoint offers.
UNLOADED_TRAITS = CheckpointTraits()


# The speaker inputs, of which the selected source shows its own.
SPEAKER_PANELS = ("voice_caption", "voice_caption_unsupported", "reference_panel", "ref_embed")


def speaker_panel_visibility(source: str, traits: CheckpointTraits) -> dict[str, bool]:
    """Which speaker inputs are shown for the selected source."""
    voice = source == SPEAKER_VOICE_CAPTION
    return {
        "voice_caption": voice and traits.supports_voice_caption,
        "voice_caption_unsupported": voice and not traits.supports_voice_caption,
        "reference_panel": source == SPEAKER_REFERENCE,
        "ref_embed": source == SPEAKER_EMBEDDING,
    }


def clamp_seconds(value: float | None, traits: CheckpointTraits) -> float | None:
    """A length in seconds within what the checkpoint generates in one pass; a blank
    (None) stays blank. The browser rejects a value above the maximum of its control, so a
    checkpoint with a shorter limit must lower the value too."""
    return None if value is None else min(float(value), traits.max_seconds)


def _max_seconds_text(value: Any, traits: CheckpointTraits) -> str:
    """The content of the "Max seconds" box for a checkpoint: lowered to its limit, blank
    kept blank. Text that is not a number is left for the request to report."""
    try:
        limit = clamp_seconds(_optional_float(value, "Max seconds"), traits)
    except ValueError:
        return str(value)
    return "" if limit is None else f"{limit:g}"


def duration_mode_for(traits: CheckpointTraits, current: str) -> str:
    """The length mode to show: manual is the only one without a Duration Predictor."""
    return current if traits.has_duration_predictor else DURATION_MANUAL


def describe_runtime(runtime: InferenceRuntime, *, loaded_now: bool) -> str:
    """The status text of a loaded runtime."""
    traits = CheckpointTraits.of(runtime)
    key = runtime.key
    lines = [
        "Loaded." if loaded_now else "Already loaded.",
        f"checkpoint: {key.checkpoint}",
        f"model: {traits.kind}, default steps {traits.default_steps}, "
        f"up to {traits.max_seconds:g} s per pass",
        f"devices: model {key.model_device} ({key.model_precision}), "
        f"codec {key.codec_device} ({key.codec_precision})",
        "length: "
        + (
            "Duration Predictor or manual"
            if traits.has_duration_predictor
            else "manual only (this checkpoint has no Duration Predictor)"
        ),
    ]
    if not traits.supports_voice_caption:
        lines.append("voice caption: not available (distilled without voice captions)")
    if key.split_rare_tokens:
        if runtime.tokenizer.rare_token_splitter is not None:
            lines.append("splitting of misread words: on")
        else:
            lines.append(
                "splitting of misread words: unavailable (the word list is for the "
                f"{SPLIT_TOKENIZER_REPO} tokenizer)"
            )
    if not runtime.watermarker.ready:
        lines.append(
            "warning: SilentCipher watermark is unavailable; generated audio will not be "
            "watermarked."
        )
    return "\n".join(lines)


def format_timings(result: SamplingResult) -> str:
    lines = [f"{name}: {seconds * 1000.0:.1f} ms" for name, seconds in result.stage_timings]
    return "\n".join([*lines, f"total_to_decode: {result.total_to_decode:.3f} s"])


# --------------------------------------------------------------------------------- actions


def load_runtime(values: Values) -> tuple[InferenceRuntime, bool]:
    """The runtime the model controls describe and whether this call loaded it."""
    checkpoint = resolve_checkpoint_path(values["checkpoint_source"])
    key = build_runtime_key(
        {**values, "codec_repo": resolve_codec_path(values["codec_repo"])},
        checkpoint_path=checkpoint,
    )
    return get_cached_runtime(key)


def generate(
    values: Values,
    *,
    output_dir: Path,
    step_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[str], SamplingResult]:
    """Synthesize the page's request; returns the saved WAV of each candidate and the result."""
    runtime, _ = load_runtime(values)
    request = build_request(values, is_meanflow=runtime.is_meanflow)
    result = runtime.synthesize(request, step_callback=step_callback)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    paths = [
        str(save_wav(output_dir / f"{stamp}_{i:03d}.wav", audio.float(), result.sample_rate))
        for i, audio in enumerate(result.audios, start=1)
    ]
    return paths, result


def _readable_errors(fn: Callable) -> Callable:
    """Show what an event handler raised as an error message on the page."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(str(exc) or type(exc).__name__) from exc

    return wrapper


# ------------------------------------------------------------------------------ tag helper

TAG_HELPER_CSS = """
.tag-helper { gap: 4px !important; flex-wrap: wrap; }
.tag-helper button { flex: 0 0 auto !important; min-width: 0 !important; }
.tag-suggestions {
  position: absolute; z-index: 1000; display: none; min-width: 220px; max-width: 480px;
  background: var(--background-fill-primary); color: var(--body-text-color);
  border: 1px solid var(--border-color-primary); border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2); font-size: 14px; overflow: hidden;
}
.tag-suggestion {
  padding: 4px 10px; cursor: pointer; white-space: nowrap;
  display: flex; justify-content: space-between; gap: 16px; align-items: baseline;
}
.tag-tier { font-size: 11px; padding: 0 6px; border-radius: 8px; border: 1px solid; }
.tag-tier-1 { color: #15803d; }
.tag-tier-2 { color: #1d4ed8; }
.tag-tier-3 { color: #6b7280; }
.dark .tag-tier-1 { color: #4ade80; }
.dark .tag-tier-2 { color: #60a5fa; }
.dark .tag-tier-3 { color: #9ca3af; }
.tag-suggestion.active, .tag-suggestion:hover { background: var(--color-accent-soft); }
"""

# Wraps the selection of the text box in a tag pair, or inserts an empty pair at the caret
# (at the end if the box has no caret). The new text is returned to the text component.
_INSERT_TAG_JS = """
(value) => {
  const [open, close] = %s;
  const box = document.querySelector("#%s textarea");
  const text = box ? box.value : (value ?? "");
  const start = box ? box.selectionStart : text.length;
  const end = box ? box.selectionEnd : text.length;
  const selected = text.slice(start, end);
  const caret = start + open.length + selected.length + (selected ? close.length : 0);
  if (box) {
    setTimeout(() => { box.focus(); box.setSelectionRange(caret, caret); }, 50);
  }
  return text.slice(0, start) + open + selected + close + text.slice(end);
}
"""


def insert_tag_js(open_tag: str, close_tag: str) -> str:
    return _INSERT_TAG_JS % (json.dumps([open_tag, close_tag]), TEXT_ELEM_ID)


# The frequent free-form tag descriptions with their frequency tier (1 is the most common).
TAG_LIST_PATH = Path(__file__).resolve().parent / "docs" / "tags.csv"
TAG_TIER_LABELS = {1: "very common", 2: "common", 3: "less common"}

# Offered right after "[" before anything is typed.
TAG_STARTERS = (
    "pause",
    "soft inhalation",
    "breathy sigh",
    "sharp gasp",
    "soft breathy giggle",
    "calm",
    "cheerful",
    "gentle",
    "serious",
    "playful",
    "flustered",
    "breathy",
)


def load_tag_suggestions(path: Path = TAG_LIST_PATH) -> dict[int, list[str]]:
    """The descriptions suggested inside ``[...]``, by frequency tier; none if the list is
    not there (the page then suggests the scoped tags only)."""
    tiers: dict[int, list[str]] = {tier: [] for tier in TAG_TIER_LABELS}
    if not path.is_file():
        return tiers
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            tiers[int(row["tier"])].append(row["tag"])
    return tiers


# Suggestions while typing a tag in the text box. "[" (and a comma inside brackets) suggests
# free-form descriptions, "<" the scoped tags. Up/Down select, Enter or Tab accept, Escape
# closes. The listeners sit on the document because Gradio creates the text box later.
_TAG_AUTOCOMPLETE_JS = r"""
(() => {
  // FREE: descriptions by frequency tier; TIER: the tier of each description.
  const FREE = %(free)s, LABELS = %(labels)s, STARTERS = %(starters)s, SCOPED = %(scoped)s;
  const TIER = new Map();
  for (const [tier, tags] of Object.entries(FREE)) for (const t of tags) TIER.set(t, Number(tier));
  const ALL = [...TIER.keys()];
  const SELECTOR = "#%(elem_id)s textarea", LIMIT = 12;
  let menu = null, shown = [], active = 0, context = null, box = null, accepting = false;

  // What is being typed at the caret: {kind, start, query} or null.
  function findContext(text, caret) {
    const before = text.slice(0, caret);
    const open = before.lastIndexOf("[");
    if (open > before.lastIndexOf("]")) {
      const inner = before.slice(open + 1);
      if (!inner.includes("\n")) {
        const piece = inner.slice(inner.lastIndexOf(",") + 1);
        const query = piece.replace(/^\s+/, "");
        return { kind: "free", start: caret - query.length, query: query.toLowerCase() };
      }
    }
    const tag = before.match(/<(\/?)([a-z]*)$/);
    if (tag) {
      return { kind: tag[1] ? "close" : "open", start: caret - tag[0].length, query: tag[2] };
    }
    return null;
  }

  function candidates(ctx) {
    if (ctx.kind !== "free") return SCOPED.filter((name) => name.startsWith(ctx.query));
    if (!ctx.query) return STARTERS;
    // More common descriptions first, then shorter ones.
    const order = (a, b) =>
      TIER.get(a) - TIER.get(b) || a.length - b.length || (a < b ? -1 : 1);
    const starts = ALL.filter((t) => t.startsWith(ctx.query)).sort(order);
    if (starts.length >= LIMIT) return starts.slice(0, LIMIT);
    const inside = ALL.filter((t) => !t.startsWith(ctx.query) && t.includes(" " + ctx.query));
    return starts.concat(inside.sort(order)).slice(0, LIMIT);
  }

  function label(ctx, item) {
    if (ctx.kind === "free") return item;
    return ctx.kind === "close" ? "</" + item + ">" : "<" + item + ">…</" + item + ">";
  }

  function hide() {
    if (menu) menu.style.display = "none";
    shown = []; context = null;
  }

  function render() {
    if (!menu) {
      menu = document.createElement("div");
      menu.className = "tag-suggestions";
      document.body.appendChild(menu);
    }
    menu.replaceChildren(...shown.map((item, index) => {
      const row = document.createElement("div");
      row.textContent = label(context, item);
      row.className = "tag-suggestion" + (index === active ? " active" : "");
      const tier = context.kind === "free" ? TIER.get(item) : undefined;
      if (tier) {
        const mark = document.createElement("span");
        mark.className = "tag-tier tag-tier-" + tier;
        mark.textContent = LABELS[tier];
        row.appendChild(mark);
      }
      // mousedown, not click: the text box must keep the focus.
      row.addEventListener("mousedown", (event) => { event.preventDefault(); accept(index); });
      return row;
    }));
    const rect = box.getBoundingClientRect();
    menu.style.left = rect.left + window.scrollX + "px";
    menu.style.top = rect.bottom + window.scrollY + 2 + "px";
    menu.style.display = "block";
  }

  function update(target) {
    box = target;
    const caret = box.selectionStart;
    const ctx = caret === box.selectionEnd ? findContext(box.value, caret) : null;
    const found = ctx ? candidates(ctx) : [];
    // Nothing to offer once the typed word is the only match.
    if (!found.length || (found.length === 1 && ctx.kind === "free" && found[0] === ctx.query)) {
      hide();
      return;
    }
    context = ctx; shown = found; active = 0;
    render();
  }

  function accept(index) {
    const item = shown[index], ctx = context, text = box.value, caret = box.selectionStart;
    let inserted, position;
    if (ctx.kind === "free") {
      const closed = /^[^\[\n]*\]/.test(text.slice(caret));
      inserted = item + (closed ? "" : "]");
      position = ctx.start + item.length;
    } else if (ctx.kind === "close") {
      inserted = "</" + item + ">";
      position = ctx.start + inserted.length;
    } else {
      inserted = "<" + item + "></" + item + ">";
      position = ctx.start + item.length + 2;
    }
    box.value = text.slice(0, ctx.start) + inserted + text.slice(caret);
    box.setSelectionRange(position, position);
    hide();
    // Gradio reads the value of the box on its input event; the menu stays closed for it.
    accepting = true;
    box.dispatchEvent(new Event("input", { bubbles: true }));
    accepting = false;
  }

  document.addEventListener("input", (event) => {
    if (accepting) return;
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
  document.addEventListener("keydown", (event) => {
    if (!shown.length || event.isComposing || event.target !== box) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const step = event.key === "ArrowDown" ? 1 : shown.length - 1;
      active = (active + step) %% shown.length;
      render();
    } else if (event.key === "Enter" || event.key === "Tab") {
      accept(active);
    } else if (event.key === "Escape") {
      hide();
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  }, true);
  document.addEventListener("focusout", (event) => { if (event.target === box) hide(); });
  document.addEventListener("click", (event) => {
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
})();
"""


def tag_autocomplete_head(tags: Mapping[int, list[str]]) -> str:
    """The ``<script>`` element for the page head that suggests tags in the text box."""
    script = _TAG_AUTOCOMPLETE_JS % {
        "free": json.dumps(tags, ensure_ascii=False),
        "labels": json.dumps(TAG_TIER_LABELS),
        "starters": json.dumps(list(TAG_STARTERS)),
        "scoped": json.dumps(list(SCOPED_TAGS)),
        "elem_id": TEXT_ELEM_ID,
    }
    # "</" would end the script element early if a tag ever contained it.
    return "<script>" + script.replace("</script", "<\\/script") + "</script>"


def _build_tag_helper(text: gr.Textbox) -> None:
    with gr.Row(elem_classes=["tag-helper"]):
        pairs = [(f"<{name}>", f"</{name}>") for name in SCOPED_TAGS] + [("[", "]")]
        for open_tag, close_tag in pairs:
            label = "[...]" if open_tag == "[" else open_tag
            button = gr.Button(label, size="sm", min_width=0)
            button.click(None, inputs=[text], outputs=[text], js=insert_tag_js(open_tag, close_tag))
    gr.Markdown(
        "The tag buttons wrap the selected text (or insert an empty pair at the cursor). "
        "Typing `[` or `<` in the text box suggests tags (Up/Down, then Enter or Tab); the "
        "label says how common a description was in the training data, and common ones "
        "work most reliably. "
        "`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>` and `<forceful>` "
        "apply up to their closing tag; `[...]` holds a free-form English annotation such as "
        "`[soft breathy giggle]`.",
        elem_classes=["tag-helper-note"],
    )


# -------------------------------------------------------------------------------- the page


def _optional_number(label: str, *, placeholder: str) -> gr.Textbox:
    """A box for a number that may stay blank; blank leaves the request field unset. It is
    a text box because a number box cannot be blank (it shows and sends 0)."""
    return gr.Textbox(label=label, value="", placeholder=placeholder, max_lines=1)


def _build_model_section(
    c: dict[str, Any],
    w: dict[str, Any],
    *,
    checkpoint: str,
    codec_repo: str,
    model_precision: str,
    codec_precision: str,
    attention_precision: str,
    model_fp16_accum: bool,
    model_deterministic: bool,
    decoder_fp16_accum: bool,
) -> None:
    devices = list_available_runtime_devices()
    device = default_runtime_device()
    with gr.Accordion("Model", open=True):
        with gr.Row():
            c["checkpoint_source"] = gr.Textbox(
                label="Checkpoint",
                info="Local .safetensors / .pt path, or a Hugging Face repo id "
                "(owner/repo or owner/repo/subfolder).",
                value=checkpoint,
                scale=3,
            )
            c["lora_adapter"] = gr.Textbox(
                label="LoRA adapter directory (optional)",
                info="Applied at generation time; blank runs the base model.",
                value="",
                scale=2,
            )
        c["codec_repo"] = gr.Textbox(
            label="Codec",
            info="Hugging Face repo id or local weights file.",
            value=codec_repo,
        )
        with gr.Row():
            c["model_device"] = gr.Dropdown(label="Model device", choices=devices, value=device)
            c["model_precision"] = gr.Dropdown(
                label="Model precision",
                **_precision_options(device, model_precision, checkpoint, initial=True),
            )
            c["codec_device"] = gr.Dropdown(label="Codec device", choices=devices, value=device)
            c["codec_precision"] = gr.Dropdown(
                label="Codec precision",
                **_precision_options(device, codec_precision, codec_repo, initial=True),
            )
        with gr.Accordion("Precision, codec and tokenizer options", open=False):
            with gr.Row():
                c["model_fp16_accum"] = gr.Checkbox(
                    label="FP16 accumulation for model",
                    info="Speeds up FP16 model on GeForce GPUs.",
                    value=model_fp16_accum,
                )
                c["decoder_fp16_accum"] = gr.Checkbox(
                    label="FP16 accumulation for decoder",
                    info="Speeds up FP16 decoder on GeForce GPUs. Can add slight high-frequency noise.",
                    value=decoder_fp16_accum,
                )
                c["attention_precision"] = gr.Dropdown(
                    label="MXFP8 model Q/K precision",
                    choices=QK_PRECISIONS,
                    value=attention_precision,
                )
            with gr.Row():
                c["model_deterministic"] = gr.Checkbox(
                    label="Deterministic model inference",
                    info="Avoid atomic split-K reductions that can vary between runs with the same seed.",
                    value=model_deterministic,
                )
                c["codec_deterministic_encode"] = gr.Checkbox(
                    label="Deterministic codec encode",
                    value=KEY_DEFAULTS["codec_deterministic_encode"],
                )
                c["codec_deterministic_decode"] = gr.Checkbox(
                    label="Deterministic codec decode",
                    value=KEY_DEFAULTS["codec_deterministic_decode"],
                )
            with gr.Row():
                c["low_vram"] = gr.Checkbox(
                    label="Low VRAM",
                    info="Keep idle CUDA model and codec weights in system RAM.",
                    value=KEY_DEFAULTS["low_vram"],
                )
                c["pin_memory"] = gr.Checkbox(
                    label="Pin weights in low-VRAM mode",
                    info="Uncheck to save host RAM at the cost of slower CUDA transfers.",
                    value=KEY_DEFAULTS["pin_memory"],
                )
                c["split_rare_tokens"] = gr.Checkbox(
                    label="Split misread words",
                    info="Replace the listed words that v5 misreads as one token with tokens "
                    "that it reads correctly (shorter pieces or another letter case).",
                    value=KEY_DEFAULTS["split_rare_tokens"],
                )
        with gr.Row():
            w["load_button"] = gr.Button("Load model")
            w["unload_button"] = gr.Button("Unload model")
        w["status"] = gr.Textbox(label="Model status", value="No model loaded.", interactive=False)

    for role, source in (("model", c["checkpoint_source"]), ("codec", c["codec_repo"])):
        device_control = c[f"{role}_device"]
        precision_control = c[f"{role}_precision"]
        w[f"{role}_resolved"] = gr.State()
        gr.on(
            triggers=[device_control.change, source.change],
            fn=_precision_choices,
            inputs=[device_control, precision_control, source, w[f"{role}_resolved"]],
            outputs=precision_control,
            api_visibility="private",
            queue=False,
        )


def _packed_precision(source: str) -> str | None:
    """Inspect local files without making Hub requests while the user edits a source."""
    path = Path(str(source or "").strip()).expanduser()
    if path.suffix.lower() == ".safetensors" and path.is_file():
        try:
            metadata = read_safetensors_metadata(path)
        except (OSError, SafetensorError):
            # Leave diagnostics for incomplete files to the checkpoint loader.
            return None
        mode = metadata.get("precision")
        if metadata.get("irodori_format") == FORMAT and mode in PACKED_PRECISIONS:
            return mode
    return None


def _precision_options(device: str, precision: str, source: str, *, initial: bool = False):
    repo = str(source or "").strip().removeprefix("hf://").rstrip("/")
    mode = "mxfp8" if repo == MXFP8_REPO else _packed_precision(source)
    if mode is not None:
        return {
            "choices": [mode],
            "value": mode,
            "interactive": False,
            "info": f"This packed checkpoint requires {mode.upper()} precision.",
        }
    choices = [p for p in list_available_runtime_precisions(device) if p in RUNTIME_DTYPES]
    if initial and precision not in choices and precision != "mxfp8":
        raise ValueError(f"Precision {precision!r} is unavailable for {source!r} on {device}")
    return {
        "choices": choices,
        "value": precision if precision in choices else choices[0],
        "interactive": True,
        "info": "",
    }


def _precision_choices(
    device: str, precision: str, source: str = "", resolved: tuple[str, str] | None = None
):
    # Keep a downloaded repo's precision locked across device changes in this session.
    if resolved is not None and source == resolved[0]:
        source = resolved[1]
    return gr.update(**_precision_options(device, precision, source))


def _build_text_section(c: dict[str, Any]) -> None:
    c["text"] = gr.Textbox(label="Text", lines=5, elem_id=TEXT_ELEM_ID)
    _build_tag_helper(c["text"])


def _build_condition_section(c: dict[str, Any], w: dict[str, Any]) -> None:
    shown = speaker_panel_visibility(SPEAKER_NONE, UNLOADED_TRAITS)
    with gr.Row():
        with gr.Column():
            c["speaker_source"] = gr.Radio(
                label="Speaker",
                info="The voice comes from one source. None lets the model pick a voice.",
                choices=SPEAKER_SOURCE_CHOICES,
                value=SPEAKER_NONE,
            )
            c["voice_caption"] = gr.Textbox(
                label="Voice caption",
                info="Describes who is speaking, e.g. age, gender and voice quality.",
                lines=2,
                visible=shown["voice_caption"],
            )
            w["voice_caption_unsupported"] = gr.Markdown(
                "This MeanFlow checkpoint was distilled without voice captions. "
                "Choose another speaker source.",
                visible=shown["voice_caption_unsupported"],
            )
            with gr.Group(visible=shown["reference_panel"]) as w["reference_panel"]:
                c["ref_wavs"] = gr.File(
                    label="Reference audio (one or several clips, concatenated in this order)",
                    type="filepath",
                    file_count="multiple",
                    file_types=["audio"],
                    allow_reordering=True,
                )
            c["ref_embed"] = gr.File(
                label="Speaker Inversion embedding (.speaker.safetensors)",
                type="filepath",
                file_count="single",
                file_types=[".safetensors"],
                visible=shown["ref_embed"],
            )
        with gr.Column():
            c["style_caption"] = gr.Textbox(
                label="Style caption (optional)",
                info="Describes how the text is spoken: emotion, tone, pace. "
                "Works with any speaker source.",
                lines=2,
            )
            c["continuation_enabled"] = gr.Checkbox(
                label="Continue from existing audio", value=False
            )
            with gr.Group(visible=False) as w["continuation_panel"]:
                gr.Markdown(
                    "Give the audio to continue and its transcript. **Text** above is only "
                    "what is spoken next, and the output is that new part only (the original "
                    "audio is not included)."
                )
                c["original_text"] = gr.Textbox(label="Transcript of the original audio", lines=2)
                c["continuation_wav"] = gr.Audio(label="Original audio", type="filepath")

    c["continuation_enabled"].change(
        lambda enabled: gr.update(visible=bool(enabled)),
        inputs=[c["continuation_enabled"]],
        outputs=[w["continuation_panel"]],
        api_visibility="private",
    )


def _build_length_section(c: dict[str, Any]) -> None:
    traits = UNLOADED_TRAITS
    with gr.Row():
        c["duration_mode"] = gr.Radio(
            label="Length", choices=DURATION_MODE_CHOICES, value=DURATION_AUTO
        )
        c["seconds"] = gr.Slider(
            label="Seconds",
            minimum=REQUEST_DEFAULTS["min_seconds"],
            maximum=traits.max_seconds,
            value=min(INITIAL_MANUAL_SECONDS, traits.max_seconds),
            step=0.1,
            visible=False,
        )
        c["duration_scale"] = gr.Slider(
            label="Duration scale",
            info="Stretches the predicted length (>1 longer, <1 shorter).",
            minimum=0.5,
            maximum=2.0,
            value=REQUEST_DEFAULTS["duration_scale"],
            step=0.01,
        )
    with gr.Row():
        c["num_candidates"] = gr.Slider(
            label="Candidates",
            minimum=1,
            maximum=MAX_CANDIDATES,
            value=REQUEST_DEFAULTS["num_candidates"],
            step=1,
        )
        c["seed"] = gr.Textbox(label="Seed", placeholder="random", value="")
        c["num_steps"] = _optional_number("Sampling steps", placeholder=_steps_placeholder(traits))

    c["duration_mode"].change(
        _length_controls,
        inputs=[c["duration_mode"]],
        outputs=[c["seconds"], c["duration_scale"]],
        api_visibility="private",
    )
    c["split_long_text"] = gr.Checkbox(
        label="Split long text automatically",
        value=REQUEST_DEFAULTS["split_long_text"],
        info="Use automatic length and leave Max seconds blank. Continuations stay in one pass.",
    )


def _steps_placeholder(traits: CheckpointTraits) -> str:
    return f"default: {traits.default_steps} ({traits.kind})"


def _max_seconds_placeholder(traits: CheckpointTraits) -> str:
    return f"checkpoint limit: {traits.max_seconds:g}"


def _length_controls(duration_mode: str):
    manual = duration_mode == DURATION_MANUAL
    return gr.update(visible=manual), gr.update(visible=not manual)


def _build_rf_section(c: dict[str, Any], w: dict[str, Any]) -> None:
    d = REQUEST_DEFAULTS

    def scale(name: str, label: str):
        return gr.Slider(label=label, minimum=0.0, maximum=10.0, value=d[name], step=0.1)

    def flow_time(name: str, label: str):
        return gr.Slider(label=label, minimum=0.0, maximum=1.0, value=d[name], step=0.01)

    with gr.Group(visible=False) as w["meanflow_note"]:
        gr.Markdown("This MeanFlow checkpoint has its guidance distilled into the weights.")
        c["mf_cuda_graph"] = gr.Checkbox(
            label="CUDA Graph replay",
            info="Reuse MeanFlow graphs on NVIDIA GPUs. Uses additional GPU memory.",
            value=d["mf_cuda_graph"],
        )
    with gr.Group(visible=True) as w["rf_panel"]:
        gr.Markdown("**Guidance and sampler (RF checkpoints)**")
        c["rf_cuda_graph"] = gr.Checkbox(
            label="CUDA Graph replay",
            info="Reuse RF graphs on NVIDIA GPUs. Uses additional GPU memory.",
            value=d["rf_cuda_graph"],
        )
        with gr.Row():
            c["cfg_guidance_mode"] = gr.Dropdown(
                label="Guidance mode",
                info="independent: one unconditional pass per condition; "
                "alternating: one condition per step.",
                choices=["independent", "alternating"],
                value=d["cfg_guidance_mode"],
            )
            c["cfg_scale_text"] = scale("cfg_scale_text", "Text guidance")
            c["cfg_scale_tag"] = scale("cfg_scale_tag", "Tag guidance")
        with gr.Row():
            c["cfg_scale_speaker"] = scale("cfg_scale_speaker", "Speaker guidance")
            c["cfg_scale_voice"] = scale("cfg_scale_voice", "Voice caption guidance")
            c["cfg_scale_style"] = scale("cfg_scale_style", "Style caption guidance")
        gr.Markdown("Guidance interval in flow time (t = 1 is noise).")
        with gr.Row():
            c["cfg_min_t"] = flow_time("cfg_min_t", "Guidance from t (text, speaker)")
            c["cfg_max_t"] = flow_time("cfg_max_t", "Guidance up to t")
        with gr.Row():
            c["cfg_min_t_voice"] = flow_time("cfg_min_t_voice", "Voice caption guidance from t")
            c["cfg_min_t_style"] = flow_time("cfg_min_t_style", "Style caption guidance from t")
            c["cfg_min_t_tag"] = flow_time("cfg_min_t_tag", "Tag guidance from t")
        with gr.Row():
            c["t_schedule_mode"] = gr.Dropdown(
                label="Time schedule",
                info="RF defaults to 40 uniform steps. Choose nonuniform for 24 steps.",
                choices=["linear", "nonuniform", "sway"],
                value=d["t_schedule_mode"],
            )
            c["sway_coeff"] = gr.Slider(
                label="Sway coefficient",
                info="Used by the sway schedule.",
                minimum=-1.0,
                maximum=1.5,
                value=d["sway_coeff"],
                step=0.1,
            )
            c["speaker_uncond_mode"] = gr.Dropdown(
                label="Unconditional speaker",
                info="mask: zero embedding; noise: Gaussian noise of the same scale.",
                choices=["mask", "noise"],
                value=d["speaker_uncond_mode"],
            )
        with gr.Row():
            c["truncation_factor"] = _optional_number(
                "Noise truncation factor", placeholder="off (e.g. 0.8 flat, 0.9 sharp)"
            )
            c["rescale_k"] = _optional_number(
                "Score rescaling k", placeholder="off (set with sigma)"
            )
            c["rescale_sigma"] = _optional_number(
                "Score rescaling sigma", placeholder="off (set with k)"
            )
        with gr.Row():
            c["speaker_kv_scale"] = _optional_number(
                "Speaker K/V scale", placeholder="off (>1 strengthens the speaker)"
            )
            c["speaker_kv_min_t"] = _optional_number(
                "Speaker K/V scaling down to t",
                placeholder=f"default: {DEFAULT_SPEAKER_KV_MIN_T:g}",
            )
            c["speaker_kv_max_layers"] = _optional_number(
                "Speaker K/V scaling layers", placeholder="all layers"
            )


def _build_advanced_section(c: dict[str, Any], w: dict[str, Any]) -> None:
    d = REQUEST_DEFAULTS
    with gr.Accordion("Advanced", open=False):
        _build_rf_section(c, w)
        with gr.Group():
            gr.Markdown("**Reference audio processing**")
            with gr.Row():
                c["ref_normalize_db"] = gr.Number(
                    label="Reference loudness target (dB)",
                    info="Blank leaves the level alone.",
                    value=d["ref_normalize_db"],
                    placeholder="off",
                )
                c["ref_ensure_max"] = gr.Checkbox(
                    label="Scale down references that peak above 1",
                    info="Applies when the loudness target is blank.",
                    value=d["ref_ensure_max"],
                )
                c["max_ref_seconds"] = _optional_number(
                    "Max reference seconds", placeholder="checkpoint limit (<= 0: no cap)"
                )
        with gr.Group():
            gr.Markdown("**Limits**")
            with gr.Row():
                c["max_seconds"] = _optional_number(
                    "Max seconds",
                    placeholder=_max_seconds_placeholder(UNLOADED_TRAITS),
                )
                c["max_text_len"] = _optional_number(
                    "Max text tokens", placeholder="checkpoint limit"
                )
                c["max_voice_len"] = _optional_number(
                    "Max voice caption tokens", placeholder="checkpoint limit"
                )
                c["max_style_len"] = _optional_number(
                    "Max style caption tokens", placeholder="checkpoint limit"
                )
        with gr.Group():
            gr.Markdown("**Decoding**")
            with gr.Row():
                c["context_kv_cache"] = gr.Checkbox(
                    label="Context K/V cache",
                    info="Precompute the text and speaker projections (faster).",
                    value=d["context_kv_cache"],
                )
                c["decode_mode"] = gr.Dropdown(
                    label="Decode mode",
                    info="sequential: one candidate at a time; batch: all at once.",
                    choices=["sequential", "batch"],
                    value=d["decode_mode"],
                )
                c["trim_tail"] = gr.Checkbox(
                    label="Trim flat tail",
                    info="Cut each candidate where its latent goes flat.",
                    value=d["trim_tail"],
                )
            with gr.Row():
                c["tail_window_size"] = gr.Number(
                    label="Tail window (frames)", value=d["tail_window_size"], precision=0
                )
                c["tail_std_threshold"] = gr.Number(
                    label="Tail std threshold", value=d["tail_std_threshold"]
                )
                c["tail_mean_threshold"] = gr.Number(
                    label="Tail mean threshold", value=d["tail_mean_threshold"]
                )


def _build_output_section(w: dict[str, Any]) -> list[gr.Audio]:
    w["generate_button"] = gr.Button("Generate", variant="primary")
    audios: list[gr.Audio] = []
    for first in range(0, MAX_CANDIDATES, AUDIO_COLUMNS):
        with gr.Row():
            for i in range(first, min(first + AUDIO_COLUMNS, MAX_CANDIDATES)):
                audios.append(
                    gr.Audio(
                        label=f"Candidate {i + 1}",
                        type="filepath",
                        interactive=False,
                        visible=i == 0,
                        min_width=200,
                    )
                )
    with gr.Row():
        w["used_seed"] = gr.Textbox(label="Seed used", interactive=False, scale=1)
        w["messages"] = gr.Textbox(label="Messages", lines=6, interactive=False, scale=3)
        w["timings"] = gr.Textbox(label="Stage timings", lines=6, interactive=False, scale=2)
    return audios


# Controls whose look depends on the loaded checkpoint, in the order of trait_updates().
TRAIT_OUTPUTS = (
    "voice_caption",
    "voice_caption_unsupported",
    "rf_panel",
    "meanflow_note",
    "num_steps",
    "duration_mode",
    "seconds",
    "duration_scale",
    "max_seconds",
)


def trait_updates(traits: CheckpointTraits, values: Values) -> dict[str, Any]:
    """How the controls named in TRAIT_OUTPUTS change for a checkpoint with ``traits``."""
    shown = speaker_panel_visibility(values["speaker_source"], traits)
    duration_mode = duration_mode_for(traits, values["duration_mode"])
    manual = duration_mode == DURATION_MANUAL
    return {
        **{
            name: gr.update(visible=shown[name])
            for name in ("voice_caption", "voice_caption_unsupported")
        },
        "rf_panel": gr.update(visible=not traits.is_meanflow),
        "meanflow_note": gr.update(visible=traits.is_meanflow),
        "num_steps": gr.update(placeholder=_steps_placeholder(traits)),
        "duration_mode": gr.update(
            value=duration_mode,
            interactive=traits.has_duration_predictor,
            info=""
            if traits.has_duration_predictor
            else "This checkpoint has no Duration Predictor.",
        ),
        "seconds": gr.update(
            maximum=traits.max_seconds,
            value=clamp_seconds(values["seconds"], traits),
            visible=manual,
        ),
        "duration_scale": gr.update(visible=not manual),
        "max_seconds": gr.update(
            value=_max_seconds_text(values["max_seconds"], traits),
            placeholder=_max_seconds_placeholder(traits),
        ),
    }


def candidate_updates(paths: list[str]) -> list[Any]:
    """One update per candidate player: the generated ones shown, the rest hidden."""
    return [
        gr.update(value=paths[i], visible=True)
        if i < len(paths)
        else gr.update(value=None, visible=i == 0)
        for i in range(MAX_CANDIDATES)
    ]


def build_ui(
    *,
    checkpoint: str = DEFAULT_HF_CHECKPOINT,
    output_dir: str | Path = "gradio_outputs",
    codec_repo: str = KEY_DEFAULTS["codec_repo"],
    model_precision: str = KEY_DEFAULTS["model_precision"],
    codec_precision: str = KEY_DEFAULTS["codec_precision"],
    attention_precision: str = KEY_DEFAULTS["attention_precision"],
    model_fp16_accum: bool = KEY_DEFAULTS["model_fp16_accum"],
    model_deterministic: bool = KEY_DEFAULTS["model_deterministic"],
    decoder_fp16_accum: bool = KEY_DEFAULTS["decoder_fp16_accum"],
) -> tuple[gr.Blocks, dict[str, Any]]:
    """The page and its named controls."""
    # c: the controls whose values the actions read, by name; w: the other widgets.
    c: dict[str, Any] = {}
    w: dict[str, Any] = {}
    with gr.Blocks(title="Irodori-TTS") as demo:
        gr.Markdown(
            "# Irodori-TTS v5\n"
            "Text to speech with a voice from a caption, reference audio or a speaker "
            "embedding, an optional style caption, inline tags and continuation of "
            "existing audio."
        )
        # Traits of the checkpoint this browser session last loaded.
        traits_state = gr.State(UNLOADED_TRAITS)
        _build_model_section(
            c,
            w,
            checkpoint=checkpoint,
            codec_repo=codec_repo,
            model_precision=model_precision,
            codec_precision=codec_precision,
            attention_precision=attention_precision,
            model_fp16_accum=model_fp16_accum,
            model_deterministic=model_deterministic,
            decoder_fp16_accum=decoder_fp16_accum,
        )
        _build_text_section(c)
        _build_condition_section(c, w)
        _build_length_section(c)
        _build_advanced_section(c, w)
        audios = _build_output_section(w)

        # Gradio passes a set of inputs as one {component: value} mapping.
        inputs = set(c.values())
        widgets = {**c, **w}

        def named(data: dict) -> dict[str, Any]:
            return {name: data[component] for name, component in c.items()}

        @_readable_errors
        def on_load(data: dict):
            values = named(data)
            runtime, loaded_now = load_runtime(values)
            traits = CheckpointTraits.of(runtime)
            updates = trait_updates(traits, values)
            status = describe_runtime(runtime, loaded_now=loaded_now)
            key = runtime.key
            return [
                status,
                traits,
                *(updates[name] for name in TRAIT_OUTPUTS),
                _precision_choices(key.model_device, key.model_precision, key.checkpoint),
                _precision_choices(key.codec_device, key.codec_precision, key.codec_repo),
                (values["checkpoint_source"], key.checkpoint),
                (values["codec_repo"], key.codec_repo),
            ]

        @_readable_errors
        def on_generate(data: dict, progress=gr.Progress()):  # noqa: B008
            paths, result = generate(
                named(data),
                output_dir=Path(output_dir),
                step_callback=lambda done, total: progress((done, total), desc="Sampling"),
            )
            return [
                *candidate_updates(paths),
                str(result.used_seed),
                "\n".join(result.messages),
                format_timings(result),
            ]

        @_readable_errors
        def on_unload():
            clear_cached_runtime()
            return "No model loaded."

        def on_speaker_source(source: str, traits: CheckpointTraits):
            shown = speaker_panel_visibility(source, traits)
            return [gr.update(visible=shown[name]) for name in SPEAKER_PANELS]

        load_outputs = [
            w["status"],
            traits_state,
            *(widgets[name] for name in TRAIT_OUTPUTS),
            c["model_precision"],
            c["codec_precision"],
            w["model_resolved"],
            w["codec_resolved"],
        ]
        # Every session shares the one cached runtime: loading, unloading and generating
        # run one at a time across all of them.
        exclusive = {"concurrency_id": RUNTIME_CONCURRENCY_ID, "concurrency_limit": 1}
        w["load_button"].click(
            on_load, inputs=inputs, outputs=load_outputs, api_name="load_model", **exclusive
        )
        w["unload_button"].click(
            on_unload, outputs=[w["status"]], api_name="unload_model", **exclusive
        )
        # Generating loads the model first if needed, so the page shows the controls of
        # the checkpoint before the request is read from it.
        w["generate_button"].click(
            on_load, inputs=inputs, outputs=load_outputs, api_visibility="private", **exclusive
        ).success(
            on_generate,
            inputs=inputs,
            outputs=[*audios, w["used_seed"], w["messages"], w["timings"]],
            api_name="generate",
            **exclusive,
        )
        c["speaker_source"].change(
            on_speaker_source,
            inputs=[c["speaker_source"], traits_state],
            outputs=[widgets[name] for name in SPEAKER_PANELS],
            api_visibility="private",
        )
    return demo, c


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gradio web UI for Irodori-TTS.", allow_abbrev=False
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_HF_CHECKPOINT,
        help="Checkpoint the page starts with: a local .safetensors / .pt path or a Hugging "
        "Face repo id (owner/repo or owner/repo/subfolder).",
    )
    parser.add_argument(
        "--output-dir", default="gradio_outputs", help="Directory the generated WAVs are saved to."
    )
    parser.add_argument("--codec-repo", default=KEY_DEFAULTS["codec_repo"])
    parser.add_argument(
        "--attention-precision", choices=QK_PRECISIONS, default=KEY_DEFAULTS["attention_precision"]
    )
    for name in ("model", "codec"):
        parser.add_argument(
            f"--{name}-precision",
            choices=RUNTIME_PRECISIONS,
            default=KEY_DEFAULTS[f"{name}_precision"],
        )
    for name in ("model", "decoder"):
        parser.add_argument(
            f"--{name}-fp16-accum",
            action=argparse.BooleanOptionalAction,
            default=KEY_DEFAULTS[f"{name}_fp16_accum"],
        )
    parser.add_argument(
        "--model-deterministic",
        action=argparse.BooleanOptionalAction,
        default=KEY_DEFAULTS["model_deterministic"],
        help="Start with deterministic model inference selected.",
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def launch_options(args: argparse.Namespace) -> dict[str, Any]:
    """The arguments of ``launch()``. The page plays the generated WAVs from the output
    directory, which the server may only serve when it is listed as allowed."""
    return {
        "server_name": args.server_name,
        "server_port": args.server_port,
        "share": bool(args.share),
        "debug": bool(args.debug),
        "css": TAG_HELPER_CSS,
        "head": tag_autocomplete_head(load_tag_suggestions()),
        "allowed_paths": [str(Path(args.output_dir).expanduser().resolve())],
    }


def main() -> None:
    args = build_parser().parse_args()
    demo, _ = build_ui(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        codec_repo=args.codec_repo,
        model_precision=args.model_precision,
        codec_precision=args.codec_precision,
        attention_precision=args.attention_precision,
        model_fp16_accum=args.model_fp16_accum,
        model_deterministic=args.model_deterministic,
        decoder_fp16_accum=args.decoder_fp16_accum,
    )
    demo.queue(default_concurrency_limit=1)
    demo.launch(**launch_options(args))


if __name__ == "__main__":
    main()
