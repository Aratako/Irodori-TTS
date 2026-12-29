"""Device-bound ModernBERT projections and token tables for optimized inference."""

import torch

from .devices import has_b12x
from .kernels.f16_dispatcher import qk
from .kernels.triton.sm12x.embedding import lookup
from .kernels.triton.sm12x.fused import gated_attention, norm
from .kernels.triton.sm12x.mx_attention import attention, prepare_context
from .kernels.triton.sm12x.mxfp8 import gate_up, project
from .velocity_ops import FusedOps


def latent_block(block, x, residual, factors, key_mask):
    from .kernels.triton.attention import latent_qkv

    layers = block.packed
    ln = block.attention_norm
    h = norm(x, ln.weight, ln.eps, residual=residual, mx_weight=layers["qkv"].packed)
    if residual is None:
        residual = x
    a = block.attention

    def linear(inputs, name, *, glu=False):
        layer = layers[name]
        return project(inputs, layer.packed, b12x=layer.b12x, glu=glu)

    combined = linear(h, "qkv")
    q, k, v = latent_qkv(combined, a, factors)
    y = gated_attention(
        q,
        combined[..., -a.heads * a.head_dim :],
        mx_weight=layers["out"].packed,
        encoder=(k, v, key_mask),
    )
    ln = block.mlp_norm
    h = norm(linear(y, "out"), ln.weight, ln.eps, residual=residual, mx_weight=layers["up"].packed)
    return linear(linear(h, "up"), "down", glu=True), residual


class PackedLinear(torch.nn.Module):
    def __init__(self, codes, scales, smooth):
        super().__init__()
        # The execution plan owns packed GPU tensors outside Module.to(dtype),
        # which would cast both the floating-point codes and their E8M0 scales.
        self.packed = codes, scales, smooth
        self.b12x = has_b12x()

    def forward(self, x):
        return project(x.contiguous(), self.packed, b12x=self.b12x)


class PackedEmbedding(torch.nn.Module):
    def __init__(self, codes, scales):
        super().__init__()
        self.codes = codes
        self.scales = scales

    def forward(self, ids):
        return lookup(ids, self.codes, self.scales)


class MXOps(FusedOps):
    """Use the shared CFG context layout with block-scaled projection operands."""

    def __init__(self, layout, positions, valid, rows, tags, *, precision, layers, **kwargs):
        super().__init__(layout, positions, **kwargs)
        self.kv = layout.keys, layout.values
        self.valid = valid
        self.rows = rows
        self.layers = layers
        self.tag_start = len(valid) - tags
        self.precision = precision
        # The last two layers keep dense Q/K and P/V for output accuracy.
        self.scaled_layers = layers - 2 if precision != "fp16" else 0
        self.b12x = has_b12x()
        self.context_cache = prepare_context(
            self.kv,
            self.valid,
            [self.context(0)],
            layout.restore.size(1),
            self.scaled_layers,
            precision == "int8",
            context_stride=layers,
        )

    def context(self, layer):
        return self.valid.size(1), self.layout.take.numel() + layer, self.rows, self.tag_start

    @staticmethod
    def normalize(residual, modulation, eps, update, gate, projection):
        return norm(
            residual if update is None else update,
            modulation,
            eps,
            mod=True,
            residual=None if update is None else residual,
            gate=gate,
            mx_weight=projection[0],
        )

    def attention(self, i, attn, h, qkvg):
        packed, out = qkvg
        combined = project(h, packed, b12x=self.b12x)
        if i < self.scaled_layers:
            y = attention(
                combined,
                attn,
                self.positions,
                self.valid,
                self.kv,
                out,
                context=self.context(i),
                context_stride=self.layers,
                restore=self.layout.restore,
                qk_precision=self.precision,
                cache=self.context_cache,
                layer=i,
            )
        else:
            q, _ = qk(combined, attn, self.positions, self.kv)
            y = gated_attention(
                q, combined[..., 3840:], out, layout=self.layout, layer=i, half=self.fp16_accum
            )
        return project(y, out, b12x=self.b12x)

    def mlp(self, mlp, h, up):
        if len(up) == 3:
            return project(gate_up(h, *up), up[1], b12x=True)
        combined = project(h, up[0], b12x=self.b12x)
        return project(combined, up[1], glu=True, b12x=self.b12x)
