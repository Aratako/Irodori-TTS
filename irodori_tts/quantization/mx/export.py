"""Export ready-to-run model and codec weights for optimized CUDA inference."""

import json

import torch
from safetensors import safe_open

from irodori_tts.checkpoint import (
    read_export_header,
    split_export_config,
)
from irodori_tts.mx_weights import BACKBONES, backbone_layers, decoder_layers
from irodori_tts.packed_weights import FORMAT, PREFIX, PROJECTIONS, check_header
from irodori_tts.velocity_ops import supports_fused_f16

from .calibration import load, pack_projections, prepare_decoder, source_codec
from .packing import pack_embedding


def _store(state, key, value):
    if value is None:
        return
    if value.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        value = value.view(torch.uint8)
    state[key] = value.detach().to("cpu", copy=True).contiguous()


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
    path,
    state,
    skip,
    text_checkpoint,
    *,
    text_fit=True,
):
    fitted = load("backbones", source, "mxfp8", path)
    prefix = "pretrained_text_backbone."
    if text_fit:
        fitted = {k: v for k, v in fitted.items() if not k.startswith(prefix)}
        text = (
            _fitted_text(source, text_checkpoint)
            if text_checkpoint is not None
            else load("text", source, "mxfp8")
        )
        fitted.update(text)
    for kind in BACKBONES:
        for name, layer in backbone_layers(model, kind):
            weight = layer.weight
            if isinstance(layer, torch.nn.Embedding) and not (kind == "text" and text_fit):
                codes, scales = pack_embedding(weight)
                state[name + ".codes"] = codes
                state[name + ".scales"] = scales
            else:
                n, k = weight.shape
                shapes = {
                    "codes": (n, k),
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
    if text_fit:
        for name, param in model.named_parameters():
            if name.startswith(prefix) and name not in skip:
                value = fitted.pop(name, None)
                if value is None or value.shape != param.shape or value.dtype != param.dtype:
                    raise ValueError(f"Invalid fitted parameter {name}")
                state[name] = value
                skip.add(name)
    if fitted:
        raise ValueError(f"Unexpected backbone calibration tensor {next(iter(fitted))}")


def quantize_model(
    model,
    metadata,
    source,
    calibration=None,
    *,
    backbones=None,
    text_checkpoint=None,
    text_fit=True,
):
    if not supports_fused_f16(model):
        raise ValueError("MXFP8 export requires Irodori v5 Small on SM12x")
    weights = pack_projections(model, source, calibration)
    state = {}
    skip = {f"blocks.{i}.{name}.weight" for i in range(len(model.blocks)) for name in PROJECTIONS}
    metadata["text_backbone_precision"] = "mxfp8"
    _pack_backbones(
        model,
        source,
        backbones,
        state,
        skip,
        text_checkpoint,
        text_fit=text_fit,
    )
    for name, tensor in model.state_dict().items():
        if name not in skip:
            _store(state, name, tensor)
    for i, layer in enumerate(weights):
        for j, weight in enumerate(layer):
            key = f"{PREFIX}{i}.{j}."
            for field, tensor in zip(("codes", "scales", "smooth"), weight, strict=True):
                _store(state, key + field, tensor)
    metadata.update(irodori_format=FORMAT, component="model", precision="mxfp8")
    return state, metadata


def quantize_codec(source, device, calibration=None):
    kwargs = torch.load(source, map_location="cpu", mmap=True, weights_only=True)["metadata"][
        "kwargs"
    ]
    codec = source_codec(source, device)
    prepare_decoder(codec.model.decoder, source, calibration)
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
        ):
            _store(state, key + field, getattr(layer, attr))
    return state, {
        "irodori_format": FORMAT,
        "component": "codec",
        "precision": "mxfp8",
        "kwargs": json.dumps(kwargs),
    }
