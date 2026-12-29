"""Validate and write TorchAO model or MXFP8 model and codec checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file

from ..checkpoint import (
    build_model,
    copy_bundled_tokenizer,
    load_exported_checkpoint,
    read_safetensors_metadata,
)
from ..devices import resolve_runtime_dtype
from . import torchao


def _resolve_device(raw: str) -> torch.device:
    normalized = str(raw).strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            if torch.xpu.is_available():
                return torch.device("xpu")
        except AttributeError:
            pass
        return torch.device("cpu")
    device = torch.device(normalized)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is False.")
    if device.type not in {"cpu", "cuda", "xpu"}:
        raise ValueError("Quantization device must be one of: auto, cpu, cuda, xpu.")
    return device


def _destination(
    source: Path, component: str, quantization: str, output: Path | None, output_dir: Path | None
) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"Input checkpoint not found: {source}")
    if output_dir is not None:
        path = output_dir / quantization / f"{component}.safetensors"
    elif output is not None:
        path = output
    else:
        path = source.with_name(f"{source.stem}.{quantization}.safetensors")
    path = path.expanduser().resolve()
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"Output must use .safetensors suffix: {path}")
    return path


def _save(source, path, state, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path), metadata=metadata)
    tensor_bytes = sum(tensor.numel() * tensor.element_size() for tensor in state.values())
    print(f"Input: {source}")
    print(f"Saved: {path}")
    print(f"Stored tensor bytes: {tensor_bytes / (1024**3):.2f} GiB")


def _load_model(source: Path, device: torch.device, dtype: torch.dtype):
    if source.suffix.lower() != ".safetensors":
        raise ValueError(
            "Quantization requires an inference .safetensors checkpoint. Convert training or "
            "LoRA checkpoints with convert_checkpoint_to_safetensors.py first."
        )
    metadata = read_safetensors_metadata(source)
    if "irodori_format" in metadata or torchao.parse_quantization_metadata(metadata) is not None:
        raise ValueError(f"Input checkpoint is already packed or quantized: {source}")

    model = build_model(load_exported_checkpoint(source)).eval().to(device=device, dtype=dtype)
    return model, metadata


def export_checkpoint(
    input_checkpoint: Path | None,
    *,
    quantization: str = "int8-weight-only",
    device: str = "auto",
    output: Path | None = None,
    output_dir: Path | None = None,
    force: bool = False,
    profile: str | None = None,
    int4_group_size: int | None = None,
    codec_repo: Path | None = None,
    scales: Path | None = None,
    mxfp8_backbones: Path | None = None,
    mxfp8_text_checkpoint: Path | None = None,
    no_text_fit: bool = False,
    w8a8_codec: Path | None = None,
) -> None:
    """Check both destinations before starting either conversion."""
    mx = quantization == "mxfp8"
    if not mx:
        quantization = torchao.quantization_cli_name(quantization)
    if input_checkpoint is None and codec_repo is None:
        raise ValueError("Provide an input checkpoint or --codec-repo.")
    if input_checkpoint and codec_repo and output_dir is None:
        raise ValueError("Use --output-dir when exporting both model and codec.")
    if output and output_dir:
        raise ValueError("Choose either --output or --output-dir.")
    if mx and (profile is not None or int4_group_size is not None):
        raise ValueError("--profile and --int4-group-size apply only to TorchAO.")
    model_options = scales or mxfp8_backbones or mxfp8_text_checkpoint or no_text_fit
    if not mx and (model_options or codec_repo or w8a8_codec):
        raise ValueError("MXFP8 calibration and codec options require --quantization mxfp8.")
    if model_options and input_checkpoint is None:
        raise ValueError("Model calibration options require a model checkpoint.")
    if w8a8_codec and not codec_repo:
        raise ValueError("--w8a8-codec requires --codec-repo.")
    inputs = (
        input_checkpoint,
        codec_repo,
        scales,
        mxfp8_backbones,
        mxfp8_text_checkpoint,
        w8a8_codec,
    )
    protected = {path.expanduser().resolve() for path in inputs if path}
    destinations = {}
    for component, source in (("model", input_checkpoint), ("codec", codec_repo)):
        if source is None:
            continue
        # HF snapshots link to extensionless blobs. Keep the filename and sibling tokenizer.
        source = source.expanduser().absolute()
        path = _destination(source, component, quantization, output, output_dir)
        if path in protected or path in destinations:
            raise ValueError(f"Input and output paths must be different: {path}")
        if path.exists() and not force:
            raise FileExistsError(f"Output already exists: {path} (use --force to overwrite)")
        destinations[path] = (component, source)

    target = _resolve_device(device)
    dtype = resolve_runtime_dtype(precision="mxfp8", device=target) if mx else torch.bfloat16
    print(f"Quantization: {quantization}")
    for path, (component, source) in destinations.items():
        if component == "codec":
            from .mx.export import quantize_codec

            with torch.cuda.device(target), torch.no_grad():
                _save(source, path, *quantize_codec(source, target, w8a8_codec))
            continue

        model, metadata = _load_model(source, target, dtype)
        if mx:
            from .mx.export import quantize_model

            with torch.cuda.device(target), torch.no_grad():
                converted = quantize_model(
                    model,
                    metadata,
                    source,
                    scales,
                    backbones=mxfp8_backbones,
                    text_checkpoint=mxfp8_text_checkpoint,
                    text_fit=not no_text_fit,
                )
        else:
            converted = torchao.quantize_for_export(
                model,
                metadata,
                quantization=quantization,
                profile=profile or "core",
                int4_group_size=int4_group_size or torchao.DEFAULT_INT4_GROUP_SIZE,
            )
        _save(source, path, *converted)
        del model, converted
        tokenizer_dir = copy_bundled_tokenizer(source, path)
        if tokenizer_dir is not None:
            print(f"Tokenizer: {tokenizer_dir}")
