"""Checkpoint files: reading them for inference, export and training.

Two formats hold a model:

- a training checkpoint (``.pt``): ``model`` (weights), ``model_config``, ``train_config``
  and, when the text backbone was saved with it, ``text_encoder_config``;
- an exported checkpoint (``.safetensors``): the weights, with the model config and the few
  training settings that inference needs (:data:`INFERENCE_CONFIG_KEYS`) flattened into one
  JSON object in the header, and the tokenizer in a ``tokenizer/`` directory beside it.

This module reads both (:func:`load_checkpoint`), builds the model for inference
(:func:`build_model`), finds the tokenizer (:func:`load_tokenizer`) and checks that a
checkpoint fits a configured model. Starting a training run from the weights of a checkpoint
is in :mod:`irodori_tts.initialization`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_file

from .config import (
    ModelConfig,
    SamplingConfig,
    TrainConfig,
    check_config_value_types,
    merge_dataclass_overrides,
)
from .lora import checkpoint_state_uses_lora
from .model import TextToLatentRFDiT
from .quantization.torchao import parse_quantization_metadata, unflatten_quantized_state_dict
from .tokenizer import PretrainedTextTokenizer

# Header fields of an exported checkpoint.
SAFETENSORS_CONFIG_KEY = "config_json"
SAFETENSORS_TEXT_ENCODER_CONFIG_KEY = "text_encoder_config_json"

# Training settings that inference reads. An exported checkpoint stores them next to the
# model config fields in its config header. The three limits are counted in tokens.
INFERENCE_INT_KEYS = ("max_text_len", "max_voice_len", "max_style_len")
INFERENCE_FLOAT_KEYS = ("ref_max_seconds",)
INFERENCE_CONFIG_KEYS = (*INFERENCE_INT_KEYS, *INFERENCE_FLOAT_KEYS, "sampling")

# Reference length cap, in seconds, for checkpoints trained without one.
DEFAULT_MAX_REF_SECONDS = 30.0


class LoadedCheckpoint(NamedTuple):
    """What a checkpoint file holds for inference and export.

    ``train_config`` is the whole training config of a training checkpoint, but only the
    :data:`INFERENCE_CONFIG_KEYS` of an exported one (None if it stores none of them).
    ``text_encoder_config`` is the Hugging Face config of the text backbone, which lets the
    model be built without downloading the backbone.
    """

    state: dict[str, torch.Tensor]
    model_config: dict[str, Any]
    train_config: dict[str, Any] | None
    text_encoder_config: dict[str, Any] | None


# --------------------------------------------------------------------------- reading files


def normalize_checkpoint_path(path: str | Path) -> Path:
    """Absolute path with ``~`` expanded, so that two spellings of a file compare equal."""
    return Path(os.path.abspath(str(Path(path).expanduser())))


def load_torch_payload(path: str | Path, *, mmap: bool = False) -> dict[str, Any]:
    """Unpickle a ``.pt`` file (tensors and plain containers only) onto the CPU."""
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint payload must be a dictionary, got {type(payload)!r}: {path}")
    return payload


def load_training_checkpoint(path: str | Path, *, mmap: bool = False) -> LoadedCheckpoint:
    """Read the model of a training checkpoint (``.pt``).

    The model config and the inference settings of the training config are type-checked
    like a YAML config (the returned dictionaries are as stored). LoRA runs save adapter
    directories; a ``.pt`` with LoRA weights in it is rejected.
    """
    payload = load_torch_payload(path, mmap=mmap)
    state = payload.get("model")
    model_config = payload.get("model_config")
    train_config = payload.get("train_config")
    text_encoder_config = payload.get("text_encoder_config")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint missing model weights dictionary: {path}")
    if not isinstance(model_config, dict):
        raise ValueError(f"Checkpoint missing model_config dictionary: {path}")
    if train_config is not None and not isinstance(train_config, dict):
        raise ValueError(f"Checkpoint train_config must be a dictionary when present: {path}")
    if text_encoder_config is not None and not isinstance(text_encoder_config, dict):
        raise ValueError(
            f"Checkpoint text_encoder_config must be a dictionary when present: {path}"
        )
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError(f"Model state key must be str, got {type(key)!r}: {path}")
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Model state '{key}' is not a tensor (got {type(value)!r}): {path}")
    if checkpoint_state_uses_lora(state):
        raise ValueError(
            f"This .pt file holds LoRA weights; pass the adapter directory instead: {path}"
        )
    with naming_checkpoint(path):
        read_v5_model_config(model_config)
        if train_config is not None:
            read_inference_config(train_config)
    return LoadedCheckpoint(state, model_config, train_config, text_encoder_config)


@contextmanager
def naming_checkpoint(path: str | Path):
    """Put the checkpoint path in front of the message of a ``ValueError`` raised inside."""
    try:
        yield
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_safetensors_metadata(path: str | Path) -> dict[str, str]:
    """The string-to-string header of a safetensors file."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return dict(handle.metadata() or {})


def _parse_json_object(raw: str | None, *, field: str, path: Path, required: bool) -> dict | None:
    if raw is None:
        if required:
            raise ValueError(f"Missing required metadata field '{field}' in checkpoint: {path}")
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{field}' metadata for checkpoint: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Metadata field '{field}' must decode to an object: {path}")
    return payload


def _positive_finite(value: object) -> float | None:
    """``value`` as a float if it is a finite number above zero, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0.0 else None


def split_export_config(flat_config: dict) -> tuple[dict, dict]:
    """Split the config header of an exported checkpoint into the model config and the
    inference settings as stored (see :func:`read_inference_config`)."""
    model_config = {k: v for k, v in flat_config.items() if k not in INFERENCE_CONFIG_KEYS}
    inference_config = {k: v for k, v in flat_config.items() if k in INFERENCE_CONFIG_KEYS}
    return model_config, inference_config


def read_inference_config(config: dict, *, section: str = "train_config") -> dict[str, Any]:
    """The :data:`INFERENCE_CONFIG_KEYS` that ``config`` holds, validated. ``config`` is the
    training config of a training checkpoint or the inference settings of an exported one;
    ``section`` is the name it has in error messages.

    Values are checked like those of a YAML config: the limits by their ``TrainConfig``
    field types, ``sampling`` as a ``SamplingConfig``. ``ref_max_seconds`` must be finite;
    a value ``<= 0`` means "trained without a cap" and is left out.
    """
    limits = {
        key: config[key] for key in (*INFERENCE_INT_KEYS, *INFERENCE_FLOAT_KEYS) if key in config
    }
    check_config_value_types(TrainConfig, limits, section)
    inference_config: dict[str, Any] = {
        key: int(limits[key]) for key in INFERENCE_INT_KEYS if key in limits
    }
    for key in INFERENCE_FLOAT_KEYS:
        if key not in limits:
            continue
        number = float(limits[key])
        if not math.isfinite(number):
            raise ValueError(f"Config key '{section}.{key}' must be finite, got {number!r}.")
        if number > 0.0:
            inference_config[key] = number
    if "sampling" in config:
        sampling = config["sampling"]
        if not isinstance(sampling, dict):
            raise ValueError(
                f"Config key '{section}.sampling' must be a mapping, got {sampling!r}."
            )
        inference_config["sampling"] = asdict(
            merge_dataclass_overrides(SamplingConfig(), sampling, section="sampling")
        )
    return inference_config


def read_export_header(path: str | Path) -> tuple[dict[str, str], dict, dict | None]:
    """The header of an exported checkpoint, without its weights: ``(metadata, flat config,
    text encoder config)``. The flat config holds the model config fields and the inference
    settings side by side (see :func:`split_export_config`)."""
    path = Path(path)
    metadata = read_safetensors_metadata(path)
    flat_config = _parse_json_object(
        metadata.get(SAFETENSORS_CONFIG_KEY), field=SAFETENSORS_CONFIG_KEY, path=path, required=True
    )
    text_encoder_config = _parse_json_object(
        metadata.get(SAFETENSORS_TEXT_ENCODER_CONFIG_KEY),
        field=SAFETENSORS_TEXT_ENCODER_CONFIG_KEY,
        path=path,
        required=False,
    )
    return metadata, flat_config, text_encoder_config


def load_safetensors_state(path: str | Path) -> dict[str, torch.Tensor]:
    """The tensors of a safetensors file, on the CPU."""
    state = load_safetensors_file(str(path), device="cpu")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Safetensors checkpoint has no model weights: {path}")
    return state


def load_exported_checkpoint(path: str | Path) -> LoadedCheckpoint:
    """Read an exported checkpoint (``.safetensors``), plain or quantized.

    The model config and the inference settings in its header are type-checked like a YAML
    config. A quantized file is returned with its torchao tensors restored, ready for
    ``load_state_dict(assign=True)``.
    """
    path = Path(path)
    # Close the header mapping before mapping the weights on Windows.
    metadata, flat_config, text_encoder_config = read_export_header(path)
    state = load_safetensors_state(path)
    if parse_quantization_metadata(metadata) is not None:
        state, _ = unflatten_quantized_state_dict(state, metadata=metadata)
    model_config, stored_inference_config = split_export_config(flat_config)
    with naming_checkpoint(path):
        read_v5_model_config(model_config, section=SAFETENSORS_CONFIG_KEY)
        inference_config = read_inference_config(
            stored_inference_config, section=SAFETENSORS_CONFIG_KEY
        )
    return LoadedCheckpoint(state, model_config, inference_config or None, text_encoder_config)


def load_checkpoint(path: str | Path) -> LoadedCheckpoint:
    """Read a model from either format, chosen by the file suffix."""
    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        return load_exported_checkpoint(path)
    return load_training_checkpoint(path)


def build_model(checkpoint: LoadedCheckpoint) -> TextToLatentRFDiT:
    """Construct the model of a checkpoint on the CPU with the stored tensors as its weights
    (their dtype is kept). The text backbone is built from the stored config alone, since
    the checkpoint holds its weights."""
    model = TextToLatentRFDiT(
        read_v5_model_config(checkpoint.model_config),
        pretrained_backbone_config=checkpoint.text_encoder_config,
        load_pretrained_backbone_weights=False,
    )
    model.load_state_dict(checkpoint.state, assign=True)
    return model


# ----------------------------------------------------------------- settings for inference


def build_export_config(model_cfg: ModelConfig, train_config: dict | None) -> dict[str, Any]:
    """The flat config an exported checkpoint stores: every model config field, followed by
    the inference settings of the training config (:func:`read_inference_config`)."""
    return {**asdict(model_cfg), **read_inference_config(train_config or {})}


def build_export_metadata(
    flat_config: dict[str, Any], text_encoder_config: dict[str, Any] | None
) -> dict[str, str]:
    """The safetensors header of an exported checkpoint."""
    metadata = {
        SAFETENSORS_CONFIG_KEY: json.dumps(flat_config, ensure_ascii=False, separators=(",", ":"))
    }
    if text_encoder_config is not None:
        metadata[SAFETENSORS_TEXT_ENCODER_CONFIG_KEY] = json.dumps(
            text_encoder_config, ensure_ascii=False, separators=(",", ":")
        )
    return metadata


@dataclass(frozen=True)
class InferenceDefaults:
    """Limits a checkpoint was trained with, used where a request does not set its own."""

    # Longest transcript and captions, in tokens.
    max_text_len: int
    max_voice_len: int
    max_style_len: int
    # Longest speaker reference, in seconds.
    max_ref_seconds: float
    # Clip geometry, in frames: the longest history a continuation is conditioned on, the
    # longest history + target of one pass, and the history kept free when both compete.
    max_prefix_frames: int
    max_clip_frames: int
    min_frames: int

    @classmethod
    def from_train_config(cls, train_config: dict | None) -> InferenceDefaults:
        """Read them from the ``train_config`` of a :class:`LoadedCheckpoint`; whatever it
        does not hold falls back to the training default."""
        config = train_config or {}
        max_text_len = config.get("max_text_len")
        if not (isinstance(max_text_len, int) and max_text_len > 0):
            max_text_len = TrainConfig.max_text_len
        sampling = config.get("sampling") or {}
        return cls(
            max_text_len=int(max_text_len),
            max_voice_len=config.get("max_voice_len", TrainConfig.max_voice_len),
            max_style_len=config.get("max_style_len", TrainConfig.max_style_len),
            max_ref_seconds=_positive_finite(config.get("ref_max_seconds"))
            or DEFAULT_MAX_REF_SECONDS,
            max_prefix_frames=sampling.get("max_prefix_frames", SamplingConfig.max_prefix_frames),
            max_clip_frames=sampling.get("max_clip_frames", SamplingConfig.max_clip_frames),
            min_frames=sampling.get("min_frames", SamplingConfig.min_frames),
        )


def meanflow_supports_voice_caption(model_cfg, train_cfg) -> bool:
    """False for a MeanFlow model whose distillation never used voice captions.

    v5 MeanFlow models are distilled with ``voice_condition_dropout: 1.0``; their voice
    path keeps the teacher's weights but was never trained, so a caption is rejected.
    A checkpoint without a train config is treated the same way.
    """
    if str(model_cfg.flow_parameterization).strip().lower() != "meanflow":
        return True
    dropout = (train_cfg or {}).get("voice_condition_dropout")
    return dropout is not None and float(dropout) < 1.0


# ------------------------------------------------------------------------------ tokenizer


def copy_bundled_tokenizer(input_path: Path, output_path: Path) -> Path | None:
    source = find_bundled_tokenizer(input_path, search_parent_dir=False)
    if source is None:
        return None
    destination = output_path.parent / "tokenizer"
    if source.resolve() != destination.resolve():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    return destination


def find_bundled_tokenizer(checkpoint_path: str | Path, *, search_parent_dir: bool) -> Path | None:
    """The ``tokenizer/`` directory exported with a checkpoint, if there is one.

    It sits beside the checkpoint. With ``search_parent_dir`` it may also sit one level
    up, which is where a checkpoint in a subfolder of a model repository, or in a
    subdirectory of a run, finds the tokenizer shared by its siblings. Readers that only
    use the tokenizer search both places (inference, training); writers that copy the
    tokenizer next to a new file take only the one that belongs to the source file itself
    (export, quantization).
    """
    checkpoint_path = Path(checkpoint_path)
    candidates = [checkpoint_path.parent / "tokenizer"]
    if search_parent_dir:
        candidates.append(checkpoint_path.parent.parent / "tokenizer")
    for candidate in candidates:
        if (candidate / "tokenizer_config.json").is_file():
            return candidate
    return None


def build_tokenizer(
    model_cfg: ModelConfig, *, tokenizer_dir: Path | None = None, local_files_only: bool = False
) -> PretrainedTextTokenizer:
    """The tokenizer of a model, with the model's control tokens registered.

    It is read from ``tokenizer_dir`` (a bundled tokenizer, see
    :func:`find_bundled_tokenizer`) or, without one, from the model's tokenizer repository
    at the configured revision. ``local_files_only`` forbids a download from the hub.
    """
    source = model_cfg.text_tokenizer_repo if tokenizer_dir is None else str(tokenizer_dir)
    tokenizer = PretrainedTextTokenizer.from_pretrained(
        repo_id=source,
        add_bos=bool(model_cfg.text_add_bos),
        local_files_only=local_files_only or tokenizer_dir is not None,
        revision=model_cfg.text_encoder_revision if tokenizer_dir is None else None,
        special_tokens=model_cfg.text_special_tokens_resolved,
        base_vocab_size=model_cfg.text_vocab_size,
    )
    if (
        model_cfg.text_special_tokens_resolved
        and tokenizer.vocab_size != model_cfg.text_vocab_size_resolved
    ):
        raise ValueError(
            f"Tokenizer vocab_size mismatch: the model config expects "
            f"{model_cfg.text_vocab_size_resolved} but tokenizer ({source}) has "
            f"vocab_size={tokenizer.vocab_size}."
        )
    return tokenizer


def load_tokenizer(checkpoint_path: str | Path, model_cfg: ModelConfig) -> PretrainedTextTokenizer:
    """The tokenizer of a checkpoint for inference: the bundled one, else the one of the
    model's tokenizer repository."""
    return build_tokenizer(
        model_cfg,
        tokenizer_dir=find_bundled_tokenizer(checkpoint_path, search_parent_dir=True),
    )


# --------------------------------------------------------------------- Hugging Face source


def _split_hf_checkpoint_source(source: str) -> tuple[str, str | None]:
    raw = str(source).strip().strip("/")
    if not raw:
        raise ValueError("Hugging Face checkpoint source must be non-empty.")
    parts = raw.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Invalid Hugging Face checkpoint source: {source!r}")
    if len(parts) <= 2:
        return raw, None
    if len(parts) != 3:
        raise ValueError(
            f"Hugging Face checkpoint subfolders must use owner/repo/subfolder format: {source!r}"
        )
    return "/".join(parts[:2]), "/".join(parts[2:])


def download_hf_packed_codec(source: str) -> str | None:
    """Resolve a packed codec if present. Ordinary DACVAE repos use weights.pth."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    repo_id, subfolder = _split_hf_checkpoint_source(source)
    try:
        return hf_hub_download(repo_id=repo_id, subfolder=subfolder, filename="codec.safetensors")
    except EntryNotFoundError:
        return None


def download_hf_checkpoint(source: str) -> str:
    """Download an exported checkpoint and its bundled tokenizer; returns the local path of
    ``model.safetensors``.

    ``source`` is a Hugging Face repo id (``owner/repo``) or ``owner/repo/subfolder``. A
    subfolder may hold its own tokenizer or share the one at the repository root.
    """
    from huggingface_hub import snapshot_download

    repo_id, subfolder = _split_hf_checkpoint_source(source)
    if subfolder is None:
        checkpoint_relative = Path("model.safetensors")
        allow_patterns = ["model.safetensors", "tokenizer/*"]
    else:
        checkpoint_relative = Path(subfolder) / "model.safetensors"
        allow_patterns = [
            checkpoint_relative.as_posix(),
            f"{subfolder}/tokenizer/*",
            "tokenizer/*",
        ]
    snapshot_dir = Path(snapshot_download(repo_id=repo_id, allow_patterns=allow_patterns))
    checkpoint_path = snapshot_dir / checkpoint_relative
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Hugging Face checkpoint source has no model.safetensors: {source}"
        )
    return str(checkpoint_path)


# -------------------------------------------------------- model config format and checks

# Sizes and sources that weights depend on; a checkpoint must match the configured model.
MODEL_COMPATIBILITY_FIELDS = (
    "text_special_tokens",
    "latent_dim",
    "model_dim",
    "num_layers",
    "num_heads",
    "mlp_ratio",
    "text_dim",
    "adaln_rank",
    "prefix_dim",
    "prefix_layers",
    "prefix_heads",
    "prefix_mlp_ratio",
    "prefix_patch_size",
    "text_vocab_size",
    "text_tokenizer_repo",
    "text_encoder_revision",
    "text_add_bos",
    "pretrained_projector_hidden_ratio",
    "pretrained_projector_dropout",
    "speaker_dim",
    "speaker_layers",
    "speaker_heads",
    "speaker_mlp_ratio",
    "speaker_patch_size",
    "caption_dim",
)
DURATION_COMPATIBILITY_FIELDS = ("duration_hidden_dim", "duration_layers")

_V5_FIELDS = {f.name for f in fields(ModelConfig)}


def check_model_config_compatibility(
    checkpoint_path, checkpoint_cfg: ModelConfig, current_model_cfg: ModelConfig
) -> None:
    """Raise unless the checkpoint's weights fit and mean the same in the configured model."""
    names = list(MODEL_COMPATIBILITY_FIELDS)
    if checkpoint_cfg.use_duration_predictor and current_model_cfg.use_duration_predictor:
        names.extend(DURATION_COMPATIBILITY_FIELDS)
    for name in names:
        checkpoint_value = getattr(checkpoint_cfg, name)
        current_value = getattr(current_model_cfg, name)
        if name == "text_special_tokens":
            checkpoint_value = checkpoint_cfg.text_special_tokens_resolved
            current_value = current_model_cfg.text_special_tokens_resolved
        if checkpoint_value != current_value:
            raise ValueError(
                f"Checkpoint/config mismatch for '{name}': checkpoint={checkpoint_value} "
                f"current={current_value} ({checkpoint_path})"
            )


def unsupported_model_config_error(expected: str, detail: str) -> ValueError:
    """The error for a model config that is not in the ``expected`` format."""
    return ValueError(
        f"Unsupported model config: expected {expected}. Checkpoints with any other model "
        f"config format cannot be loaded. {detail}"
    )


def is_v5_model_config(raw: dict) -> bool:
    """Whether ``raw`` has the key set of a v5 model config."""
    return "prefix_dim" in raw and set(raw) <= _V5_FIELDS


def non_v5_keys_note(raw: dict) -> str:
    """The detail of :func:`unsupported_model_config_error` that names the foreign keys."""
    return f"Keys that are not v5 model config fields: {sorted(set(raw) - _V5_FIELDS)}"


def read_v5_model_config(raw: dict, *, section: str = "model_config") -> ModelConfig:
    """Parse the model config of a v5 checkpoint; value types are checked like those of a
    YAML config. ``section`` is the name the config has in error messages."""
    if not is_v5_model_config(raw):
        raise unsupported_model_config_error("a v5 checkpoint", non_v5_keys_note(raw))
    check_config_value_types(ModelConfig, raw, section)
    return ModelConfig(**raw)
