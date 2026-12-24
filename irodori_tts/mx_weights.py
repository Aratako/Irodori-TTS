"""Load pre-calibrated SM12x weights directly into inference modules."""

from math import ceil

import torch

from .checkpoint import read_v5_model_config
from .packed_weights import PREFIX, PROJECTIONS

BACKBONES = ("text", "caption")


def _take(state, key, shape, dtype, device, optional=False):
    value = state.pop(key, None)
    if value is None and optional:
        return None
    storage = torch.uint8 if dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu) else dtype
    if value is None or value.shape != shape or value.dtype != storage or not value.is_contiguous():
        raise ValueError(f"Invalid or missing packed tensor {key}, expected {shape} {storage}")
    return value.view(dtype).to(device)


def _mlp_weights(up, down):
    """Pair gate and up rows for the 128-column epilogue without requantizing."""
    from .devices import has_b12x

    codes, scales = up[:2]
    if not has_b12x() or codes.shape != (7360, 1280) or len(down) != 3:
        return up, down
    smooth = down[2]
    # Swizzled scale rows are split into four runs of 32. Unswizzle
    # before pairing so the unused rows of the final tile stay at the end.
    rows = codes.view(torch.uint8).view(2, 115, 32, -1)
    codes = rows.transpose(0, 1).contiguous().view(codes.shape).view(codes.dtype)
    linear = scales.view(torch.uint8).view(-1, 10, 32, 4, 4).transpose(1, 3).reshape(-1, 40)
    linear[:7360] = linear[:7360].view(2, 115, 32, 40).transpose(0, 1).reshape(7360, 40)
    scales = linear.view(-1, 4, 32, 10, 4).transpose(1, 3).contiguous().flatten().view(scales.dtype)
    return (codes, scales, *up[2:]), down, smooth


def load_projections(model, state):
    device = model.device
    weights = []
    for i, block in enumerate(model.blocks):
        dim, hidden = block.attention.wq.in_features, block.mlp.w1.out_features
        layer = []
        for j, (n, k) in enumerate(((4 * dim, dim), (dim, dim), (2 * hidden, dim), (dim, hidden))):
            key = f"{PREFIX}{i}.{j}."
            scales = _take(
                state,
                key + "scales",
                (ceil(n / 128) * ceil(k / 128) * 512,),
                torch.float8_e8m0fnu,
                device,
            )
            codes = _take(state, key + "codes", (n, k), torch.float8_e4m3fn, device)
            smooth = _take(state, key + "smooth", (k,), torch.half, device, True)
            layer.append((codes, scales) if smooth is None else (codes, scales, smooth))
        weights.append(((layer[0], layer[1]), _mlp_weights(layer[2], layer[3])))
    if state:
        raise ValueError(f"Unexpected projection {next(iter(state))}")
    return weights


def backbone_layers(model, kind):
    prefix = f"pretrained_{kind}_backbone.backbone"
    for name, layer in model.get_submodule(prefix).named_modules():
        if isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)):
            yield f"{prefix}.{name}", layer


def _load_backbones(model, state, device):
    from .mx_layers import PackedEmbedding

    for kind in BACKBONES:
        for name, layer in list(backbone_layers(model, kind)):
            n, k = layer.weight.shape
            if isinstance(layer, torch.nn.Embedding):
                codes = _take(state, name + ".codes", (n, k), torch.float8_e4m3fn, device)
                scales = _take(state, name + ".scales", (n, k // 32), torch.uint8, device)
                packed = PackedEmbedding(codes, scales)
            else:
                packed = _packed_linear(state, name, n, k, device)
            model.set_submodule(name, packed)


def _packed_linear(state, key, n, k, device):
    from .mx_layers import PackedLinear

    codes = _take(state, key + ".codes", (n, k), torch.float8_e4m3fn, device)
    scales = _take(
        state, key + ".scales", (ceil(n / 128) * ceil(k / 128) * 512,), torch.float8_e8m0fnu, device
    )
    smooth = _take(state, key + ".smooth", (k,), torch.half, device)
    return PackedLinear(codes, scales, smooth)


def _load_conditioning(model, state, device):
    from .conditions import CONDITION_NAMES

    if "context_kv.text.codes" in state:
        model.context_kv = torch.nn.ModuleDict()
        for name in (*CONDITION_NAMES, "latent"):
            layer = getattr(model.blocks[0].attention, "wk_" + name)
            n, k = layer.weight.shape
            model.context_kv[name] = _packed_linear(
                state, "context_kv." + name, 2 * len(model.blocks) * n, k, device
            )
            for block in model.blocks:
                for op in ("wk_", "wv_"):
                    getattr(block.attention, op + name).register_parameter("weight", None)

    for name in ("speaker_encoder", "prefix_encoder"):
        for i, block in enumerate(getattr(model, name).blocks):
            if f"{name}.blocks.{i}.qkv.codes" not in state:
                continue

            d, hidden = block.mlp.w2.weight.shape
            padded = ceil(hidden / 128) * 128
            shapes = {"qkv": (4 * d, d), "out": (d, d), "up": (2 * padded, d), "down": (d, padded)}
            block.packed = torch.nn.ModuleDict(
                {
                    op: _packed_linear(state, f"{name}.blocks.{i}.{op}", n, k, device)
                    for op, (n, k) in shapes.items()
                }
            )
            for op in PROJECTIONS:
                block.get_submodule(op).register_parameter("weight", None)


def load_model(checkpoint, device, attention_precision):
    from .devices import move_module
    from .model import TextToLatentRFDiT
    from .velocity_ops import supports_fused_f16

    packed = {k: v for k, v in checkpoint.state.items() if k.startswith(PREFIX)}
    state = {k: v for k, v in checkpoint.state.items() if k not in packed}
    model = TextToLatentRFDiT(
        read_v5_model_config(checkpoint.model_config),
        pretrained_backbone_config=checkpoint.text_encoder_config,
        load_pretrained_backbone_weights=False,
    )
    for block in model.blocks:
        for name in PROJECTIONS:
            block.get_submodule(name).register_parameter("weight", None)
    _load_backbones(model, state, device)
    _load_conditioning(model, state, device)
    model.load_state_dict(state, assign=True)
    model = move_module(model, device=device, dtype=torch.half).eval()
    if not supports_fused_f16(model):
        raise ValueError("MX inference requires the v5 Small head layout")
    model.mx_attention_precision = attention_precision
    return model, load_projections(model, packed)


def decoder_layers(decoder):
    from .dacvae_f16 import SnakeResidual

    for name, layer in decoder.named_modules():
        if isinstance(layer, SnakeResidual):
            for idx in (1, 3):
                yield f"{name}.{idx}", layer.block[idx]


def _load_synthesis(model, state):
    for i in range(3):
        key = f"decoder.model.{i}" + (".block.1" if i else "")
        if key + ".codes" not in state:
            continue
        layer = model.get_submodule(key)
        n = layer.channels * layer.taps
        k = layer.weight.shape[0 if i else 1]
        if (i and not layer.fast_upsample) or (not i and (n, k) != (10752, 1024)):
            raise ValueError(f"Unsupported packed decoder filter {key}")
        packed = _packed_linear(state, key, n, k, "cpu")
        layer.register_parameter("weight", None)
        layer.register_buffer("mx_data", packed.packed[0], persistent=False)
        layer.register_buffer("mx_scale", packed.packed[1], persistent=False)
        layer.smooth = packed.packed[2]
        layer.b12x = packed.b12x
        for name, size in (("center", k), ("restore", n)):
            tensor = _take(state, key + "." + name, (size,), torch.half, "cpu")
            layer.register_buffer(name, tensor, persistent=False)


def load_decoder(model, state):
    _load_synthesis(model, state)
    for name, layer in decoder_layers(model.decoder):
        c, taps = layer.channels, layer.taps
        key = PREFIX + name + "."
        layer.register_parameter("weight", None)
        layer.smooth = _take(state, key + "smooth", (c,), torch.half, "cpu")
        codes = _take(state, key + "codes", (c, c * taps // 32, 32), torch.float8_e4m3fn, "cpu")
        scales = _take(state, key + "scales", (c * taps // 32, c), torch.uint8, "cpu")
        layer.register_buffer("mx_data", codes, persistent=False)
        layer.register_buffer("mx_scale", scales, persistent=False)
        layer.register_buffer(
            "mean_weight",
            _take(state, key + "mean", (taps * c, c), torch.half, "cpu"),
            persistent=False,
        )
