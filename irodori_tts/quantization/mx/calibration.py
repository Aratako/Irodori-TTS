"""Load calibration artifacts and pack model and codec weights for export."""

from pathlib import Path

import torch
from safetensors import safe_open

from irodori_tts.checkpoint import build_model, load_checkpoint, load_tokenizer
from irodori_tts.codec import DACVAECodec
from irodori_tts.dacvae_f16 import SnakeResidual
from irodori_tts.devices import move_module
from irodori_tts.mx_weights import decoder_layers
from irodori_tts.velocity_ops import supports_fused_f16


def source_model(source, device):
    checkpoint = load_checkpoint(source)
    model = move_module(build_model(checkpoint), device=device, dtype=torch.half).eval()
    if not supports_fused_f16(model):
        raise ValueError("Calibration requires Irodori v5 Small on SM12x")
    return model, checkpoint.train_config


def source_codec(source, device):
    codec = DACVAECodec.load(repo_id=str(source), device=str(device), dtype=torch.half)
    if next(decoder_layers(codec.model.decoder), None) is None:
        raise ValueError("Export requires the full DACVAE decoder")
    return codec


@torch.no_grad()
def calibration_runtime(checkpoint, codec_repo):
    """Run calibration prompts on FP16 weights with accessible convolution inputs."""
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

    device = torch.device("cuda")
    model, train_cfg = source_model(checkpoint, device)
    codec = source_codec(codec_repo, device)
    for layer in codec.model.decoder.modules():
        if isinstance(layer, SnakeResidual):
            # Hooks on individual convolutions need the unfused residual block.
            layer.fused_decoder = False
    return InferenceRuntime(
        key=RuntimeKey(str(checkpoint), "cuda", str(codec_repo), "fp16", "cuda", "fp16"),
        model_cfg=model.cfg,
        train_cfg=train_cfg,
        model=model,
        tokenizer=load_tokenizer(str(checkpoint), model.cfg),
        codec=codec,
    )


def load_scales(path, checkpoint):
    with safe_open(path, framework="pt") as file:
        if (file.metadata() or {}).get("checkpoint") != fingerprint(checkpoint):
            raise ValueError(f"SM120 scales {path} do not match checkpoint {checkpoint}")
        return {key: file.get_tensor(key) for key in file.keys()}


def fingerprint(checkpoint):
    import hashlib

    with open(checkpoint, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


CALIBRATION_DIR = Path("../calibration")


def artifact(component, mode):
    if (component, mode) == ("model", "mxfp8"):
        return CALIBRATION_DIR / "sm120_scales.safetensors"
    return CALIBRATION_DIR / f"sm120_{mode}_{component}.safetensors"


def calibration_output(component, mode, output=None):
    path = Path(output) if output is not None else artifact(component, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load(component, checkpoint, mode, path=None):
    path = Path(path) if path is not None else artifact(component, mode)
    if not path.is_file():
        if component == "text":
            raise FileNotFoundError(
                f"Missing {path}. Build the initial model with --no-text-fit, then run "
                "irodori_tts.quantization.mx.calibrate_text."
            )
        command = "calibrate_backbones" if component == "backbones" else f"calibrate_{mode}"
        raise FileNotFoundError(
            f"Missing {path}. Run python -m irodori_tts.quantization.mx.{command} before exporting {mode.upper()} weights."
        )
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != f"{mode}-{component}-v1" or meta.get("checkpoint") != fingerprint(
            checkpoint
        ):
            raise ValueError(f"Calibration {path} does not match {checkpoint}")
        return {k: f.get_tensor(k) for k in f.keys()}


@torch.no_grad()
def prepare_decoder(decoder, checkpoint, path=None):
    state = load("codec", checkpoint, "w8a8", path)
    layers = list(decoder_layers(decoder))
    if not layers or len(layers) * 2 != len(state):
        raise ValueError("Decoder layout does not match MXFP8 calibration")
    for key, layer in layers:
        matrix = layer.weight.permute(0, 2, 3, 1).view(-1, layer.weight.size(1))
        weight, smooth = state.get(key + ".weight"), state.get(key + ".smooth")
        if (
            weight is None
            or weight.dtype != torch.half
            or weight.shape != matrix.shape
            or smooth is None
            or smooth.shape != (matrix.size(1),)
            or smooth.dtype != torch.half
            or not ((smooth >= 0.0625) & (smooth <= 16)).all()
        ):
            raise ValueError(f"Invalid decoder calibration for {key}")
        layer.smooth = smooth.to(matrix.device)
        matrix.copy_(weight)
        pack_conv(layer)


def pack_conv(layer):
    """Pack one residual convolution and retain its FP16 window mean projection."""
    from irodori_tts.kernels.triton.sm12x.mx_decoder import WINDOW

    c, _, _, taps = layer.weight.shape
    if c not in WINDOW or taps not in (1, 7) or layer.weight.shape[1:3] != (c, 1):
        raise ValueError("Unsupported MXFP8 decoder weight shape")
    w = layer.weight.permute(0, 2, 3, 1).reshape(c, taps * c // 32, 32)
    # The FP16 branch projects each window mean once per tap.
    mean_w = w.view(c, taps, c).transpose(0, 1).reshape(taps * c, c)
    layer.register_buffer("mean_weight", mean_w, persistent=False)
    peak = w.abs().amax(-1)
    # Choose the smallest power of two that holds the entire calibrated block.
    exp = (peak.clamp_min(2**-24).log2().floor() - 8).half()
    exp += (peak > (exp + 8).exp2() * 1.75).half()
    scale = exp.clamp_min(-24).exp2()
    data = (w / scale[..., None]).to(torch.float8_e4m3fn)
    if not torch.equal(data.half() * scale[..., None], w):
        raise ValueError("Decoder weights do not round-trip through MXFP8")
    layer.register_buffer("mx_data", data.contiguous(), persistent=False)
    layer.register_buffer(
        "mx_scale", (exp.clamp_min(-24) + 127).byte().T.contiguous(), persistent=False
    )


@torch.no_grad()
def pack_projections(model, checkpoint, path=None):
    result = []
    from irodori_tts.kernels.triton.sm12x.mxfp8 import pack

    scales = load_scales(path or artifact("model", "mxfp8"), checkpoint)
    for i, block in enumerate(model.blocks):
        a, m = block.attention, block.mlp
        qkv = torch.cat([layer.weight for layer in (a.wq, a.wk, a.wv, a.gate)])
        up = torch.cat((m.w1.weight, m.w3.weight))
        weights = (qkv, a.wo.weight, up, m.w2.weight)
        packed = []
        for j, w in enumerate(weights):
            key = f"{i}.{j}"
            s = scales.get(key)
            if (
                s is None
                or s.shape != (w.size(1),)
                or s.dtype != torch.half
                or not ((s >= 1) & (s <= 2)).all()
            ):
                raise ValueError(f"Invalid SM120 channel scales for {key} in {path}")
            s = s.to(w.device)
            packed.append((*pack(w * s, for_export=True), s))
        result.append(tuple(packed))

    return result
