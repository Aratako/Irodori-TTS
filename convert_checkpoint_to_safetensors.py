#!/usr/bin/env python3
"""Export a training checkpoint, or a LoRA adapter merged into its base model, as the
safetensors file that inference loads (see ``irodori_tts/checkpoint.py`` for the format).

The tokenizer is written to a ``tokenizer/`` directory beside the output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors.torch import save_file

from irodori_tts.checkpoint import (
    build_export_config,
    build_export_metadata,
    check_model_config_compatibility,
    find_bundled_tokenizer,
    load_checkpoint,
    load_torch_payload,
    load_training_checkpoint,
    normalize_checkpoint_path,
    read_v5_model_config,
)
from irodori_tts.config import ModelConfig
from irodori_tts.lora import (
    LORA_ADAPTER_STATE_NAMES,
    LORA_METADATA_NAME,
    LORA_TRAINER_STATE_NAME,
    is_lora_adapter_dir,
    load_lora_adapter,
)
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.quantization.torchao import is_torchao_quantized_state_dict


class ExportSource(NamedTuple):
    """A model ready to be written: its weights (contiguous, on the CPU) and configs."""

    state: dict[str, torch.Tensor]
    model_cfg: ModelConfig
    train_config: dict[str, Any] | None
    text_encoder_config: dict[str, Any] | None
    # The checkpoint whose bundled tokenizer is exported again; None takes the tokenizer
    # from the model's tokenizer repository.
    tokenizer_checkpoint: Path | None
    merged_lora: bool


def _default_output_path(input_path: Path) -> Path:
    if input_path.is_dir():
        return input_path.parent / f"{input_path.name}.safetensors"
    return input_path.with_suffix(".safetensors")


def _exportable_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The state dict as safetensors stores it: detached, contiguous tensors on the CPU."""
    exportable: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        tensor = value.detach().cpu()
        exportable[key] = tensor if tensor.is_contiguous() else tensor.contiguous()
    if not exportable:
        raise ValueError("Model state is empty.")
    return exportable


def _load_training_source(path: Path) -> ExportSource:
    checkpoint = load_training_checkpoint(path, mmap=True)
    return ExportSource(
        state=_exportable_state(checkpoint.state),
        model_cfg=read_v5_model_config(checkpoint.model_config),
        train_config=checkpoint.train_config,
        text_encoder_config=checkpoint.text_encoder_config,
        tokenizer_checkpoint=None,
        merged_lora=False,
    )


# ------------------------------------------------------------------- LoRA adapter directories


def _load_saved_config(adapter_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """``(model config, train config)`` of the run that trained the adapter."""
    config_path = adapter_dir / "config.json"
    if config_path.is_file():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Adapter config root must be a mapping: {config_path}")
        model_cfg = payload.get("model")
        train_cfg = payload.get("train")
        if not isinstance(model_cfg, dict):
            raise ValueError(f"Adapter config is missing model section: {config_path}")
        if train_cfg is not None and not isinstance(train_cfg, dict):
            raise ValueError(f"Adapter config train section must be a mapping: {config_path}")
        if isinstance(train_cfg, dict) and isinstance(payload.get("sampling"), dict):
            # config.json keeps the sampling section beside `train`, as --config reads it.
            train_cfg = {**train_cfg, "sampling": payload["sampling"]}
        return model_cfg, train_cfg

    trainer_state = load_torch_payload(adapter_dir / LORA_TRAINER_STATE_NAME, mmap=True)
    model_cfg = trainer_state.get("model_config")
    train_cfg = trainer_state.get("train_config")
    if not isinstance(model_cfg, dict):
        raise ValueError(f"Adapter trainer state is missing model_config: {adapter_dir}")
    if train_cfg is not None and not isinstance(train_cfg, dict):
        raise ValueError(f"Adapter trainer state train_config must be a mapping: {adapter_dir}")
    return model_cfg, train_cfg


def _load_adapter_metadata(adapter_dir: Path) -> dict[str, Any] | None:
    """The record of the base model the adapter was trained on, if the adapter has one."""
    metadata_path = adapter_dir / LORA_METADATA_NAME
    if not metadata_path.is_file():
        trainer_state_path = adapter_dir / LORA_TRAINER_STATE_NAME
        if not trainer_state_path.is_file():
            return None
        trainer_state = load_torch_payload(trainer_state_path, mmap=True)
        raw = trainer_state.get("base_init")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError(
                f"Adapter trainer state base_init must be a mapping: {trainer_state_path}"
            )
        return raw

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Adapter metadata root must be a mapping: {metadata_path}")
    raw = payload.get("base_init")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"Adapter metadata base_init must be a mapping: {metadata_path}")
    return raw


def _resolve_base_checkpoint(adapter_dir: Path, override: str | None) -> Path:
    if override:
        return normalize_checkpoint_path(override)

    metadata = _load_adapter_metadata(adapter_dir)
    if metadata is None:
        raise ValueError(
            "Adapter checkpoint does not record a base checkpoint path. Pass --base-checkpoint."
        )

    checkpoint_path = metadata.get("checkpoint_path")
    if (
        metadata.get("mode") != "checkpoint"
        or not isinstance(checkpoint_path, str)
        or not checkpoint_path
    ):
        raise ValueError(
            "Adapter checkpoint cannot be merged without a base checkpoint path. Pass --base-checkpoint."
        )
    return normalize_checkpoint_path(checkpoint_path)


def _adapter_tensor_names(adapter_dir: Path) -> set[str]:
    safetensors_name, pickle_name = LORA_ADAPTER_STATE_NAMES
    if (adapter_dir / safetensors_name).is_file():
        from safetensors import safe_open

        with safe_open(str(adapter_dir / safetensors_name), framework="pt") as handle:
            return set(handle.keys())
    return set(load_torch_payload(adapter_dir / pickle_name, mmap=True))


def _load_merge_base(
    cfg: ModelConfig,
    base_state: dict[str, torch.Tensor],
    base_model_cfg: dict[str, Any],
    base_text_encoder_config: dict[str, Any] | None,
    base_path: Path,
    adapter_dir: Path,
) -> TextToLatentRFDiT:
    """Build the model of a LoRA adapter, in FP32, with the values of its base weights.

    The base must be the model the adapter was trained on, tensor for tensor, with the
    same flow parameterization (LoRA training starts from RF bases only). The one
    difference training allows is a Duration Predictor that the base lacks and the adapter
    carries in full (``modules_to_save``).

    ``base_state`` is emptied: each tensor is released once the model holds its value, so
    that the base is not kept in memory next to the model.
    """
    base_cfg = read_v5_model_config(base_model_cfg)
    check_model_config_compatibility(base_path, base_cfg, cfg)
    if base_cfg.flow_parameterization != cfg.flow_parameterization:
        raise ValueError(
            f"Base checkpoint is a {base_cfg.flow_parameterization} model but the adapter was "
            f"trained on a {cfg.flow_parameterization} model: {base_path}"
        )
    if base_cfg.use_duration_predictor and not cfg.use_duration_predictor:
        raise ValueError(
            "Base checkpoint has a Duration Predictor but the adapter was trained on a model "
            f"without one: {base_path}"
        )
    model = TextToLatentRFDiT(
        cfg,
        pretrained_backbone_config=base_text_encoder_config,
        load_pretrained_backbone_weights=False,
    )
    target = model.state_dict()
    missing = target.keys() - base_state.keys()
    unexpected = sorted(base_state.keys() - target.keys())
    mismatched = sorted(
        key
        for key in target.keys() & base_state.keys()
        if target[key].shape != base_state[key].shape
    )
    adapter_supplied: set[str] = set()
    if cfg.use_duration_predictor and not base_cfg.use_duration_predictor:
        carried = _adapter_tensor_names(adapter_dir)
        adapter_supplied = {
            key
            for key in missing
            if key.startswith("duration_predictor.") and "base_model.model." + key in carried
        }
    missing = sorted(missing - adapter_supplied)
    if missing or unexpected or mismatched:
        raise ValueError(
            f"Base checkpoint does not match the model the adapter was trained on: {base_path} "
            f"(tensors neither in the base nor in the adapter: {missing[:8]}, tensors the model "
            f"does not have: {unexpected[:8]}, shape mismatches: {mismatched[:8]})"
        )
    # A base stored in another dtype is widened to FP32 (exactly), so that the adapter is
    # merged at the precision it was trained at; _restore_base_dtypes narrows the result.
    with torch.no_grad():
        for key in list(base_state):
            target[key].copy_(base_state.pop(key))
    return model


def _restore_base_dtypes(
    merged: dict[str, torch.Tensor], base_dtypes: dict[str, torch.dtype]
) -> None:
    """Cast every merged tensor to the dtype it has in the base checkpoint, in place.

    A tensor that only the adapter supplies takes the floating dtype of the base, if the
    base has a single one. Tensors are replaced one at a time, so that ``merged`` is never
    held in both dtypes when nothing else refers to its tensors.
    """
    base_float_dtypes = {dtype for dtype in base_dtypes.values() if dtype.is_floating_point}
    supplied_dtype = base_float_dtypes.pop() if len(base_float_dtypes) == 1 else None
    for key in list(merged):
        value = merged[key]
        dtype = base_dtypes.get(key)
        if dtype is None:
            floating = supplied_dtype is not None and value.is_floating_point()
            dtype = supplied_dtype if floating else value.dtype
        merged[key] = value.to(dtype)


def _load_adapter_source(adapter_dir: Path, *, base_checkpoint: str | None) -> ExportSource:
    """Merge a LoRA adapter into its base model.

    The base is ``base_checkpoint`` or, without it, the checkpoint the adapter recorded
    when it was trained. Its text encoder config and bundled tokenizer are exported again.
    The merge is computed in FP32 and stored in the dtypes of the base checkpoint.
    """
    model_cfg_dict, train_cfg = _load_saved_config(adapter_dir)
    base_path = _resolve_base_checkpoint(adapter_dir, base_checkpoint)
    base = load_checkpoint(base_path)
    if is_torchao_quantized_state_dict(base.state):
        raise ValueError(
            "LoRA merge requires the matching full-precision base checkpoint. Merge the adapter "
            "first, then quantize the merged safetensors checkpoint."
        )
    model_cfg = read_v5_model_config(model_cfg_dict)

    base_dtypes = {key: value.dtype for key, value in base.state.items()}
    model = _load_merge_base(
        model_cfg, base.state, base.model_config, base.text_encoder_config, base_path, adapter_dir
    )
    peft_model = load_lora_adapter(model, adapter_dir, is_trainable=False)
    if not hasattr(peft_model, "merge_and_unload"):
        raise RuntimeError("Loaded PEFT adapter does not support merge_and_unload().")
    state = dict(peft_model.merge_and_unload().state_dict())
    # Only `state` may refer to the FP32 tensors while they are narrowed one by one.
    del model, peft_model
    _restore_base_dtypes(state, base_dtypes)
    return ExportSource(
        state=_exportable_state(state),
        model_cfg=model_cfg,
        train_config=train_cfg,
        text_encoder_config=base.text_encoder_config,
        tokenizer_checkpoint=base_path,
        merged_lora=True,
    )


# ------------------------------------------------------------------------------- writing


def _download_text_encoder_config(model_cfg: ModelConfig) -> dict[str, Any]:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        model_cfg.text_tokenizer_repo,
        trust_remote_code=False,
        revision=model_cfg.text_encoder_revision,
    )
    return config.to_dict()


def _export_tokenizer(
    model_cfg: ModelConfig, output_path: Path, *, source_checkpoint: Path | None = None
) -> Path:
    """Save the model's tokenizer, control tokens included, beside ``output_path``."""
    tokenizer_dir = output_path.parent / "tokenizer"
    tokenizer_source = model_cfg.text_tokenizer_repo
    tokenizer_revision = model_cfg.text_encoder_revision
    if source_checkpoint is not None:
        bundled = find_bundled_tokenizer(source_checkpoint, search_parent_dir=False)
        if bundled is not None:
            tokenizer_source = str(bundled)
            tokenizer_revision = None

    from transformers import AutoTokenizer

    from irodori_tts.tokenizer import register_special_tokens

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        use_fast=True,
        trust_remote_code=False,
        revision=tokenizer_revision,
    )
    register_special_tokens(
        tokenizer, model_cfg.text_special_tokens_resolved, base_vocab_size=model_cfg.text_vocab_size
    )
    tokenizer.save_pretrained(tokenizer_dir)
    return tokenizer_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert checkpoints (.pt or LoRA adapter dirs) to safetensors for inference. "
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "input_checkpoint",
        help="Path to source checkpoint (.pt or LoRA adapter directory).",
    )
    parser.add_argument(
        "--base-checkpoint",
        default=None,
        help="Base model checkpoint used to merge adapter-only LoRA checkpoints.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .safetensors path (default: input path with .safetensors suffix).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_checkpoint).expanduser()
    if not input_path.exists():
        raise FileNotFoundError(f"Input checkpoint not found: {input_path}")

    output_path = (
        Path(args.output).expanduser() if args.output else _default_output_path(input_path)
    )
    if output_path.suffix.lower() != ".safetensors":
        raise ValueError(f"Output must use .safetensors suffix: {output_path}")

    if output_path.exists() and not bool(args.force):
        raise FileExistsError(f"Output already exists: {output_path} (use --force to overwrite)")

    if is_lora_adapter_dir(input_path):
        source = _load_adapter_source(input_path, base_checkpoint=args.base_checkpoint)
    else:
        source = _load_training_source(input_path)

    text_encoder_config = source.text_encoder_config
    if text_encoder_config is None:
        text_encoder_config = _download_text_encoder_config(source.model_cfg)
    metadata = build_export_metadata(
        build_export_config(source.model_cfg, source.train_config), text_encoder_config
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(source.state, str(output_path), metadata=metadata)
    tokenizer_dir = _export_tokenizer(
        source.model_cfg, output_path, source_checkpoint=source.tokenizer_checkpoint
    )

    total_params = sum(int(t.numel()) for t in source.state.values())
    total_bytes = sum(int(t.numel()) * int(t.element_size()) for t in source.state.values())
    print(f"Input: {input_path}")
    print(f"Saved: {output_path}")
    print(f"Tensors: {len(source.state)}")
    print(f"Total params: {total_params:,}")
    print(f"Approx tensor bytes: {total_bytes / (1024**3):.2f} GiB")
    print(f"Tokenizer: {tokenizer_dir}")
    if source.merged_lora:
        print("Merged LoRA adapter weights into the base model before export.")


if __name__ == "__main__":
    main()
