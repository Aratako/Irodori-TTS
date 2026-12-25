"""Direct loading of complete, versioned model and codec safetensors."""

import json

import torch
from safetensors import safe_open

from .checkpoint import read_v5_model_config
from .devices import MX_PRECISIONS, RUNTIME_DTYPES

FORMAT = "irodori-optimized-v2"
PACKED_DTYPES = {name: RUNTIME_DTYPES[name] for name in ("fp16", "bf16")}
PREFIX = "_packed."
PROJECTIONS = (
    "attention.wq",
    "attention.wk",
    "attention.wv",
    "attention.gate",
    "attention.wo",
    "mlp.w1",
    "mlp.w3",
    "mlp.w2",
)


def check_header(metadata, component, dtype, *, mx_precision=None):
    if metadata.get("irodori_format") != FORMAT or metadata.get("component") != component:
        raise ValueError(f"Invalid optimized {component} checkpoint")
    precision = metadata.get("precision")
    if mx_precision is not None or precision in MX_PRECISIONS:
        if mx_precision != precision or dtype != torch.float16:
            raise ValueError(f"Packed {component} requires --{component}-precision {precision}")
        return
    if precision not in PACKED_DTYPES:
        raise ValueError(f"Unsupported packed {component} precision {precision!r}")
    if PACKED_DTYPES[precision] != dtype:
        raise ValueError(f"Packed {component} requires --{component}-precision {precision}")


@torch.no_grad()
def join_projections(blocks):
    """Join resident weights once and keep each named parameter as an adapter target."""

    def join(*layers):
        weight = torch.cat([layer.weight for layer in layers])
        for layer, view in zip(layers, weight.chunk(len(layers)), strict=True):
            layer.weight.set_(view)
        return weight

    result = []
    for block in blocks:
        a, mlp = block.attention, block.mlp
        result.append((join(a.wq, a.wk, a.wv, a.gate), join(mlp.w1, mlp.w3)))
    return result


def projection_views(checkpoint, device, dtype):
    """Expose ordinary linear weights as views of the exported GEMM operands.

    Eager inference and in-place adapter updates use the original parameter names.
    The graph reads the same storage directly, without a second packed copy.
    """
    cfg = read_v5_model_config(checkpoint.model_config)
    dim, hidden = cfg.model_dim, int(cfg.model_dim * cfg.mlp_ratio)
    state = checkpoint.state.copy()
    projections = []
    for i in range(cfg.num_layers):

        def take(j, n, k, i=i):
            key = f"{PREFIX}{i}.{j}.weight"
            value = state.pop(key, None)
            if (
                value is None
                or value.shape != (n, k)
                or value.dtype != dtype
                or not value.is_contiguous()
            ):
                raise ValueError(f"Invalid projection {key}, expected {dtype} with shape {(n, k)}")
            return value.to(device)

        qkvg = take(0, 4 * dim, dim)
        out = take(1, dim, dim)
        up = take(2, 2 * hidden, dim)
        down = take(3, dim, hidden)
        weights = (*qkvg.chunk(4), out, *up.chunk(2), down)
        for name, tensor in zip(PROJECTIONS, weights, strict=True):
            key = f"blocks.{i}.{name}.weight"
            if key in state:
                raise ValueError(f"Duplicate projection {key}")
            state[key] = tensor
        projections.append((qkvg, up))
    return checkpoint._replace(state=state), projections


def load_codec(cls, path, dtype, device, *, decoder_fp16_accum=False, mx_precision=None):
    from .dacvae_f16 import prepare_codec

    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
        check_header(metadata, "codec", dtype, mx_precision=mx_precision)
        model = cls(**json.loads(metadata["kwargs"])).eval()
        prepare_codec(model, decoder_fp16_accum=decoder_fp16_accum)
        model.to(dtype=dtype)
        state = {key: f.get_tensor(key) for key in f.keys()}
    if metadata.get("decoder_output") == "mono":
        # DACVAE's forward_no_conv uses pre[:-1] for the Irodori output head.
        wm = model.decoder.wm_model
        wm.encoder_block.pre[-1] = torch.nn.Identity()
        wm.encoder_block.post = torch.nn.Identity()
        wm.msg_processor = None
        wm.decoder_block = torch.nn.Identity()
    if mx_precision is not None:
        from .mx_weights import load_decoder

        if metadata.get("decoder_mean_phases", "1") != "1":
            raise ValueError(
                "This MXFP8 codec requires a different mean layout. Use a single-mean export."
            )
        load_decoder(model, state, mx_precision)
    # Copy into the channels-last layouts installed by prepare_codec.
    model.load_state_dict(state)
    return model.to(device)
