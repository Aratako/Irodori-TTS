"""Export ready-to-run model and codec weights for optimized CUDA inference."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from irodori_tts.checkpoint import (
    copy_bundled_tokenizer,
    read_export_header,
    read_safetensors_metadata,
    split_export_config,
)
from irodori_tts.devices import MX_PRECISIONS, resolve_runtime_dtype
from irodori_tts.mx_weights import (
    BACKBONES,
    backbone_layers,
    backbone_precision,
    decoder_layers,
)
from irodori_tts.packed_weights import FORMAT, PREFIX, PROJECTIONS, check_header
from irodori_tts.quantization import QUANTIZATION_METADATA_KEY

from .calibration import load, pack_projections, prepare_decoder, source_codec, source_model
from .packing import pack_embedding


def _store(state, key, value):
    if value is None:
        return
    if value.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        value = value.view(torch.uint8)
    state[key] = value.detach().to("cpu", copy=True).contiguous()


def _save(path, precision, component, state, metadata):
    metadata.update(irodori_format=FORMAT, component=component, precision=precision)
    save_file(state, str(path), metadata=metadata)
    print(f"Saved {path} ({path.stat().st_size / 2**20:.1f} MiB)")


def _fitted_text(source, path):
    metadata, config, encoder = read_export_header(path)
    _, original, source_encoder = read_export_header(source)
    check_header(metadata, "model", torch.half, mx_precision="mxfp8")
    if metadata.get("text_backbone_precision", "mxfp8") != "mxfp8":
        raise ValueError("Expected an MXFP8 text backbone")
    if (
        split_export_config(config)[0] != split_export_config(original)[0]
        or encoder != source_encoder
    ):
        raise ValueError("Incompatible MXFP8 text backbone configuration")
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys() if k.startswith("pretrained_text_backbone.")}


def _pack_backbones(
    model,
    source,
    precision,
    path,
    state,
    skip,
    text_mode,
    mx_path,
    text_checkpoint,
    *,
    text_fit=True,
):
    fitted = load("backbones", source, precision, path)
    prefix = "pretrained_text_backbone."
    use_fit = text_mode == "mxfp8" and text_fit
    if use_fit or text_mode != precision:
        fitted = {k: v for k, v in fitted.items() if not k.startswith(prefix)}
        if use_fit:
            text = (
                _fitted_text(source, text_checkpoint)
                if text_checkpoint is not None
                else load("text", source, "mxfp8")
            )
            fitted.update(text)
        else:
            mx = load("backbones", source, text_mode, mx_path)
            fitted.update({k: v for k, v in mx.items() if k.startswith(prefix)})
    for kind in BACKBONES:
        for name, layer in backbone_layers(model, kind):
            mode = backbone_precision(kind, name, text_mode if kind == "text" else precision)
            weight = layer.weight
            if isinstance(layer, torch.nn.Embedding) and not (kind == "text" and use_fit):
                codes, scales = pack_embedding(weight, mode)
                state[name + ".codes"] = codes
                state[name + ".scales"] = scales
            else:
                n, k = weight.shape
                shapes = {
                    "codes": (n, k // 2 if mode == "w4a8" else k),
                    "scales": (n * k // 32,),
                    "smooth": (k,),
                }
                if isinstance(layer, torch.nn.Embedding):
                    shapes = {"codes": (n, k), "scales": (n, k // 32)}
                for field, shape in shapes.items():
                    key = f"{name}.{field}"
                    value = fitted.pop(key, None)
                    dtype = torch.half if field == "smooth" else torch.uint8
                    if value is None or value.shape != shape or value.dtype != dtype:
                        raise ValueError(f"Invalid backbone calibration tensor {key}")
                    if field == "smooth" and not ((value >= 0.0625) & (value <= 16)).all():
                        raise ValueError(f"Invalid backbone smoothing scales {key}")
                    if field == "scales" and (value == 255).any():
                        raise ValueError(f"Invalid backbone E8M0 scales {key}")
                    state[key] = value
            skip.add(name + ".weight")
    if use_fit:
        for name, param in model.named_parameters():
            if name.startswith(prefix) and name not in skip:
                value = fitted.pop(name, None)
                if value is None or value.shape != param.shape or value.dtype != param.dtype:
                    raise ValueError(f"Invalid fitted parameter {name}")
                state[name] = value
                skip.add(name)
    if fitted:
        raise ValueError(f"Unexpected backbone calibration tensor {next(iter(fitted))}")


def export_model(
    source,
    output,
    precision,
    device,
    calibration=None,
    *,
    backbones=None,
    mx_backbones=None,
    text_checkpoint=None,
    w4a8_text="mxfp8",
    text_fit=True,
):
    metadata = read_safetensors_metadata(source)
    if "irodori_format" in metadata or QUANTIZATION_METADATA_KEY in metadata:
        raise ValueError("Export from an unquantized v5 Small safetensors checkpoint")
    model, _ = source_model(source, device)
    weights = pack_projections(model, source, precision, calibration)
    state = {}
    skip = {f"blocks.{i}.{name}.weight" for i in range(len(model.blocks)) for name in PROJECTIONS}
    text_mode = w4a8_text if precision == "w4a8" else precision
    metadata["text_backbone_precision"] = text_mode
    _pack_backbones(
        model,
        source,
        precision,
        backbones,
        state,
        skip,
        text_mode,
        mx_backbones,
        text_checkpoint,
        text_fit=text_fit,
    )
    for name, tensor in model.state_dict().items():
        if name not in skip:
            _store(state, name, tensor)
    for i, layer in enumerate(weights):
        for j, weight in enumerate(layer):
            key = f"{PREFIX}{i}.{j}."
            for field, tensor in zip(
                ("codes", "scales", "smooth", "perm", "rotation"), weight, strict=False
            ):
                _store(state, key + field, tensor)
    _save(output, precision, "model", state, metadata)
    copy_bundled_tokenizer(source, output)


def export_codec(source, output, precision, device, calibration=None):
    kwargs = torch.load(source, map_location="cpu", mmap=True, weights_only=True)["metadata"][
        "kwargs"
    ]
    codec = source_codec(source, device)
    prepare_decoder(codec.model.decoder, source, precision, calibration)
    state = {}
    layers = dict(decoder_layers(codec.model.decoder))
    skip = {id(layer.weight) for layer in layers.values()}
    for name, tensor in codec.model.state_dict(keep_vars=True).items():
        if id(tensor) not in skip:
            _store(state, name, tensor)
    for name, layer in layers.items():
        key = PREFIX + name + "."
        for field, attr in (
            ("codes", "mx_data"),
            ("scales", "mx_scale"),
            ("mean", "mean_weight"),
            ("smooth", "smooth"),
            ("perm", "mx_perm"),
            ("rotation", "mx_rotation"),
        ):
            _store(state, key + field, getattr(layer, attr, None))
    _save(output, precision, "codec", state, {"kwargs": json.dumps(kwargs)})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("../Irodori-TTS-v5-Small/model.safetensors")
    )
    parser.add_argument(
        "--codec-repo", type=Path, default=Path("../Semantic-DACVAE-Japanese-32dim/weights.pth")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=MX_PRECISIONS, nargs="+", default=MX_PRECISIONS)
    parser.add_argument("--component", choices=("model", "codec", "both"), default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scales", type=Path, help="MXFP8 model smoothing scales")
    parser.add_argument("--mxfp4-model", type=Path, help="W4A8 model calibration file")
    parser.add_argument("--mxfp8-backbones", type=Path, help="MXFP8 backbone calibration file")
    parser.add_argument("--w4a8-backbones", type=Path, help="W4A8 backbone calibration file")
    parser.add_argument(
        "--w4a8-text",
        choices=("mxfp8", "w4a8"),
        default="mxfp8",
        help="Text backbone precision for a W4A8 model",
    )
    text = parser.add_mutually_exclusive_group()
    text.add_argument(
        "--no-text-fit", action="store_true", help="Use projection calibration alone for MXFP8 text"
    )
    text.add_argument(
        "--mxfp8-text-checkpoint",
        type=Path,
        help="Reuse the reconstructed text backbone from a complete MXFP8 model",
    )
    parser.add_argument("--mxfp4-codec", type=Path, help="W4A8 decoder calibration file")
    parser.add_argument("--w8a8-codec", type=Path, help="MXFP8 decoder calibration file")
    args = parser.parse_args()
    calibration = {
        ("model", "mxfp8"): args.scales,
        ("model", "w4a8"): args.mxfp4_model,
        ("codec", "mxfp8"): args.w8a8_codec,
        ("codec", "w4a8"): args.mxfp4_codec,
    }
    device = torch.device(args.device)
    for precision in args.precision:
        resolve_runtime_dtype(precision=precision, device=device)
        folder = args.output_dir / precision
        folder.mkdir(parents=True, exist_ok=True)
        for component, source, export in (
            ("model", args.checkpoint, export_model),
            ("codec", args.codec_repo, export_codec),
        ):
            if args.component in (component, "both"):
                path = folder / f"{component}.safetensors"
                if path.resolve() == source.resolve():
                    raise ValueError(f"Refusing to overwrite source {source}")
                with torch.cuda.device(device):
                    options = {}
                    if component == "model":
                        options["backbones"] = getattr(args, f"{precision}_backbones")
                        options["mx_backbones"] = args.mxfp8_backbones
                        options["w4a8_text"] = args.w4a8_text
                        options["text_checkpoint"] = args.mxfp8_text_checkpoint
                        options["text_fit"] = not args.no_text_fit
                        if (
                            args.mxfp8_text_checkpoint
                            and path.resolve() == args.mxfp8_text_checkpoint.resolve()
                        ):
                            raise ValueError("Use a separate output directory for the text donor")
                    export(
                        source,
                        path,
                        precision,
                        device,
                        calibration.get((component, precision)),
                        **options,
                    )


if __name__ == "__main__":
    main()
