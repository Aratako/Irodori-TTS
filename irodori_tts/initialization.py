"""Starting weights of a new model: the audited load of a v5 checkpoint or of the published
v4.1 weights into a v5 model (:func:`initialize`).

v4.1 weights have their own model config format and tensor names;
:func:`read_v41_model_config` describes them as the v5 model they can initialize, and
:func:`initialize` renames the tensors and reports what was copied, created and discarded.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import torch

from .checkpoint import (
    SAFETENSORS_CONFIG_KEY,
    LoadedCheckpoint,
    is_v5_model_config,
    load_safetensors_state,
    load_training_checkpoint,
    naming_checkpoint,
    non_v5_keys_note,
    read_export_header,
    read_v5_model_config,
    split_export_config,
    unsupported_model_config_error,
)
from .config import ModelConfig, check_config_value_types
from .quantization.torchao import parse_quantization_metadata


def load_base_checkpoint(path: str | Path) -> LoadedCheckpoint:
    """Read the weights a training run starts from, with the model config stored next to
    them: a v5 training checkpoint (``.pt``), an exported v5 checkpoint or the published
    v4.1 weights (``.safetensors``).

    The model config is type-checked and returned as stored (see
    :func:`read_source_model_config`). The inference settings of an exported file are not
    read (``train_config`` is None): a run takes its settings from its own config.
    Quantized checkpoints are rejected; they are for inference only.
    """
    path = Path(path)
    if path.is_dir():
        raise ValueError(
            f"A base checkpoint is a .pt or .safetensors file, but {path} is a directory. A "
            "LoRA adapter directory is continued with --resume; to start a run from its "
            "weights, merge it with convert_checkpoint_to_safetensors.py first."
        )
    if path.suffix.lower() != ".safetensors":
        return load_training_checkpoint(path)
    metadata, flat_config, text_encoder_config = read_export_header(path)
    if parse_quantization_metadata(metadata) is not None:
        raise ValueError(
            "Quantized checkpoints are inference-only and cannot be used with "
            "--init-checkpoint. Train LoRA against the matching full-precision base model, "
            "then merge and quantize it for inference."
        )
    model_config, _ = split_export_config(flat_config)
    with naming_checkpoint(path):
        read_source_model_config(model_config, section=SAFETENSORS_CONFIG_KEY)
    return LoadedCheckpoint(load_safetensors_state(path), model_config, None, text_encoder_config)


# What a v4.1 model config must say for its weights to fit the v5 layout.
_V41_REQUIRED_VALUES = {
    "latent_patch_size": 1,
    "text_encoder_type": "pretrained",
    "pretrained_projector_type": "residual_mlp",
    "use_caption_condition": True,
    "use_speaker_condition": True,
}
# v4.1 had one caption tokenizer setting per text tokenizer setting; v5 has only the latter.
_V41_SAME_AS_TEXT = {
    "caption_vocab_size": "text_vocab_size",
    "caption_tokenizer_repo": "text_tokenizer_repo",
    "caption_add_bos": "text_add_bos",
}
# v4.1 keys that say nothing about the v5 model: sizes of the from-scratch encoders, the
# v4.1 Duration Predictor (its weights are discarded) and the inference settings stored in
# exported weights.
_V41_UNUSED = {
    "text_mlp_ratio",
    "text_layers",
    "text_heads",
    "caption_layers",
    "caption_heads",
    "caption_mlp_ratio",
    "use_duration_predictor",
    "duration_aux_dim",
    "duration_hidden_dim",
    "duration_layers",
    "duration_dropout",
    "duration_attention_heads",
    "duration_architecture",
    "duration_token_init_frames",
    "duration_speaker_fusion",
    "duration_caption_fusion",
    "duration_caption_pooling",
    "max_text_len",
    "max_caption_len",
    "fixed_target_latent_steps",
    "ref_max_seconds",
}
# Keys a v4.1 config may omit: v4.1 is an RF model without text control tokens.
_V41_OPTIONAL = {"flow_parameterization", "text_special_tokens"}
# v5 fields that no v4.1 config has.
_V5_ONLY = {
    "prefix_dim",
    "prefix_layers",
    "prefix_heads",
    "prefix_mlp_ratio",
    "prefix_patch_size",
    "duration_bracket_init_frames",
}
# v5 fields that a v4.1 config holds with the same meaning.
_V41_SHARED = {f.name for f in fields(ModelConfig)} - _V5_ONLY - _V41_UNUSED - _V41_OPTIONAL
_V41_KEYS = (
    _V41_SHARED | set(_V41_REQUIRED_VALUES) | set(_V41_SAME_AS_TEXT) | _V41_UNUSED | _V41_OPTIONAL
)


def _is_v41_model_config(raw: dict) -> bool:
    return _V41_SHARED <= set(raw) <= _V41_KEYS


def read_v41_model_config(raw: dict, *, section: str = "model_config") -> ModelConfig:
    """Describe v4.1 weights as the v5 model they can initialize. ``section`` is the name
    the config has in error messages.

    The preceding-audio encoder starts as a copy of the reference encoder, so its sizes
    are those of the v4.1 reference encoder. v4.1 has no text control tokens, and its
    Duration Predictor is not carried over.
    """
    if not _is_v41_model_config(raw):
        raise unsupported_model_config_error(
            "the published v4.1 weights",
            f"Keys that are not v4.1 model config keys: {sorted(set(raw) - _V41_KEYS)}; "
            f"missing keys: {sorted(_V41_SHARED - set(raw))}",
        )
    for name, required in _V41_REQUIRED_VALUES.items():
        if raw.get(name) != required:
            raise ValueError(
                f"v4.1 weights cannot initialize a v5 model: {name}={raw.get(name)!r}, "
                f"expected {required!r}."
            )
    for name, text_name in _V41_SAME_AS_TEXT.items():
        if raw.get(name) is not None and raw[name] != raw.get(text_name):
            raise ValueError(
                f"v4.1 weights cannot initialize a v5 model: {name}={raw[name]!r} differs "
                f"from {text_name}={raw.get(text_name)!r}."
            )
    if raw.get("text_special_tokens"):
        raise ValueError("v4.1 weights cannot have text control tokens.")
    values = {name: raw[name] for name in _V41_SHARED}
    if values["caption_dim"] is None:
        values["caption_dim"] = values["text_dim"]
    if values["speaker_mlp_ratio"] is None:
        values["speaker_mlp_ratio"] = values["mlp_ratio"]
    check_config_value_types(ModelConfig, values, section)
    return ModelConfig(
        **values,
        prefix_dim=values["speaker_dim"],
        prefix_layers=values["speaker_layers"],
        prefix_heads=values["speaker_heads"],
        prefix_mlp_ratio=values["speaker_mlp_ratio"],
        prefix_patch_size=values["speaker_patch_size"],
        flow_parameterization=raw.get("flow_parameterization", "rf_velocity"),
        text_special_tokens=[],
        use_duration_predictor=False,
    )


def read_source_model_config(
    raw: dict, *, section: str = "model_config"
) -> tuple[ModelConfig, bool]:
    """Parse the model config of initialization weights; the flag tells v4.1 weights.

    A source is a v5 checkpoint or the published v4.1 weights, told apart by their key sets.
    ``section`` is the name the config has in error messages.
    """
    if is_v5_model_config(raw):
        return read_v5_model_config(raw, section=section), False
    if _is_v41_model_config(raw):
        return read_v41_model_config(raw, section=section), True
    raise unsupported_model_config_error(
        "a v5 checkpoint or the published v4.1 weights", non_v5_keys_note(raw)
    )


@torch.no_grad()
def initialize_control_token_rows(
    key: str, weight: torch.Tensor, existing: torch.Tensor, sources: list[list[int] | None]
) -> dict:
    """Initialize the appended rows from existing vocabulary rows and record their origin."""
    copied_rows = existing.shape[0]
    if weight.shape[0] != copied_rows + len(sources):
        raise ValueError("new_row_sources must list every appended text control token")
    existing = existing.float()
    mean = existing.mean(0) if None in sources else None
    rows = []
    for ids in sources:
        if ids is None:
            rows.append(mean)
        elif not ids or min(ids) < 0 or max(ids) >= copied_rows:
            raise ValueError(f"Control-token init ids outside copied vocabulary: {ids}")
        else:
            rows.append(existing[ids].mean(0))
    rows = torch.stack(rows)
    weight[copied_rows:].copy_(rows)
    return {
        "key": key,
        "copied_rows": copied_rows,
        "new_rows": len(sources),
        "new_row_init": ["mean" if ids is None else list(ids) for ids in sources],
        "copied_row_norm_mean": float(existing.norm(dim=1).mean()),
        "new_row_norm": rows.norm(dim=1).tolist(),
    }


def initialize(model, payload, *, reset_duration=True, new_row_sources=None):
    """Load ``payload`` into ``model``; returns the audit of copied/fresh/discarded keys.

    ``payload`` holds the weights (``model``) and their ``model_config``, of a v5 RF model or
    of a v4.1 model. v4.1 weights are renamed to the v5 layout: the caption backbone,
    style encoder and preceding-audio encoder start from the v4.1 text backbone, caption
    encoder and reference encoder; the v4.1 Duration Predictor is discarded.

    new_row_sources: for each text control token of the model (in config order), the
    vocabulary ids whose copied embedding rows are averaged to initialize it, or None
    for the mean of all copied rows. Only rows appended by this call are initialized.
    """
    source = payload["model"]
    source_cfg, from_v41 = read_source_model_config(payload["model_config"])
    if from_v41:
        reset_duration = True
        for name in (
            "prefix_dim",
            "prefix_layers",
            "prefix_heads",
            "prefix_mlp_ratio",
            "prefix_patch_size",
        ):
            if getattr(model.cfg, name) != getattr(source_cfg, name):
                raise ValueError(f"Prefix initialization config mismatch: {name}")
    if source_cfg.flow_parameterization != "rf_velocity":
        raise ValueError("Initialization requires RF weights; use resume for an MF checkpoint")
    old_tokens = source_cfg.text_special_tokens_resolved
    new_tokens = model.cfg.text_special_tokens_resolved
    if new_tokens[: len(old_tokens)] != old_tokens:
        raise ValueError("Initialization cannot remove or reorder existing special tokens")
    extra_rows = len(new_tokens) - len(old_tokens)
    embedding_keys = model.condition_token_embedding_keys()
    target = model.state_dict()
    converted, copied, fresh, discarded = {}, [], [], []
    expanded = []
    used = set()
    for key, tensor in target.items():
        source_key = key
        if reset_duration and key.startswith("duration_predictor."):
            fresh.append(key)
            continue
        if from_v41:
            if key.startswith("pretrained_caption_backbone."):
                source_key = key.replace(
                    "pretrained_caption_backbone.", "pretrained_text_backbone.", 1
                )
            elif key.startswith("style_encoder."):
                source_key = key.replace("style_encoder.", "caption_encoder.", 1)
            elif key.startswith("style_norm."):
                source_key = key.replace("style_norm.", "caption_norm.", 1)
            elif key.startswith("prefix_encoder."):
                source_key = key.replace("prefix_encoder.", "speaker_encoder.", 1)
            elif key.startswith("prefix_norm."):
                source_key = key.replace("prefix_norm.", "speaker_norm.", 1)
            elif key.endswith(
                (".wk_voice.weight", ".wv_voice.weight", ".wk_style.weight", ".wv_style.weight")
            ):
                source_key = key.replace("_voice.weight", "_caption.weight").replace(
                    "_style.weight", "_caption.weight"
                )
        if source_key not in source:
            allowed = from_v41 and (".wk_latent." in key or ".wv_latent." in key)
            allowed |= key.startswith("delta_cond_module.")
            allowed |= (
                key.startswith("duration_predictor.") and not source_cfg.use_duration_predictor
            )
            if not allowed:
                raise ValueError(f"Unexpected missing initialization weight: {key}")
            fresh.append(key)
            continue
        if source[source_key].shape != tensor.shape:
            value = source[source_key]
            if (
                extra_rows <= 0
                or key not in embedding_keys
                or value.ndim != 2
                or tensor.shape != (value.shape[0] + extra_rows, value.shape[1])
            ):
                raise ValueError(f"Initialization shape mismatch: {source_key} -> {key}")
            # Existing rows are copied exactly. Appended rows are derived from the
            # copied rows (the mean of chosen vocabulary rows, else of all rows):
            # the model is usually constructed with placeholder N(0, 1) backbone
            # weights here, so the rows made by resize_token_embeddings() would be
            # ~50x larger than trained rows and barely move under the backbone
            # learning rate.
            converted[key] = tensor.clone()
            converted[key][: value.shape[0]].copy_(value)
            sources = list(new_row_sources or [None] * len(new_tokens))[len(old_tokens) :]
            expanded.append(initialize_control_token_rows(key, converted[key], value, sources))
        else:
            converted[key] = source[source_key]
        used.add(source_key)
        copied.append((source_key, key))
    for key in source.keys() - used:
        if not key.startswith("duration_predictor."):
            raise ValueError(f"Unexpected unused initialization weight: {key}")
        discarded.append(key)
    result = model.load_state_dict(converted, strict=False)
    if set(result.missing_keys) != set(fresh) or result.unexpected_keys:
        raise RuntimeError("Migration audit differs from actual load")
    return {"copied": copied, "fresh": fresh, "discarded": discarded, "expanded": expanded}
