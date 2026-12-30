"""Device-bound ModernBERT projections and token tables for optimized inference."""

import torch

from .devices import has_mx_cute
from .kernels.f16_dispatcher import paged_attention, qk, sm10x_cute
from .kernels.mx_dispatcher import gate_up, project
from .kernels.triton.blackwell.embedding import lookup
from .kernels.triton.blackwell.fused import gated_attention, norm
from .kernels.triton.blackwell.mx_attention import attention, prepare_context
from .velocity_ops import FusedOps


def latent_block(block, x, residual, factors, key_mask):
    from .kernels.triton.shared.attention import latent_qkv

    layers = block.packed
    ln = block.attention_norm
    h = norm(x, ln.weight, ln.eps, residual=residual, mx_weight=layers["qkv"].packed)
    if residual is None:
        residual = x
    a = block.attention

    def linear(inputs, name, *, glu=False):
        layer = layers[name]
        return project(inputs, layer.packed, glu=glu)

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

    def forward(self, x):
        return project(x.contiguous(), self.packed)


class PackedEmbedding(torch.nn.Module):
    def __init__(self, codes, scales):
        super().__init__()
        self.codes = codes
        self.scales = scales

    def forward(self, ids):
        return lookup(ids, self.codes, self.scales)


class MXOps(FusedOps):
    """Use the shared CFG context layout with block-scaled projection operands."""

    def __init__(
        self, layout, positions, valid, rows, tags, *, precision, layers, use_paged=False, **kwargs
    ):
        super().__init__(layout, positions, **kwargs)
        self.kv = layout.keys, layout.values
        self.valid = valid
        self.rows = rows
        self.layers = layers
        self.tag_start = len(valid) - tags
        self.sm10x = has_mx_cute() and sm10x_cute(layout.keys.device)
        self.use_paged = use_paged
        no_int8 = self.sm10x and use_paged and layout.native
        # SM103 does not support tcgen05.mma.kind::i8. Keeping Q/K in FP16
        # also avoids a separate quantization pass over the projected rows.
        if precision == "auto":
            precision = "fp16" if no_int8 else "int8"
        self.precision = precision
        self.joint = (
            no_int8
            and layout.max_q <= 256
            and valid.size(1) - layout.restore.size(1) <= 128
            and len(valid) * ((layout.max_q + 127) // 128) <= 14
            and layout.keys.numel() < 2**31
        )
        if self.joint:
            inv = 10000.0 ** (-torch.arange(0, 64, 2, device=positions.device).float() / 64)
            angle = positions.float().unsqueeze(-1) * inv
            self.cos, self.sin = angle.cos(), angle.sin()
        # The last two layers keep dense Q/K and P/V for output accuracy.
        self.scaled_layers = layers - 2 if precision != "fp16" else 0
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

    def normalize(self, residual, modulation, eps, update, gate, projection):
        if self.sm10x and len(projection[0]) == 3 and residual.size(-1) == 1280:
            from .kernels.cutedsl.sm10x.mx_norm import norm as pack_norm

            return pack_norm(residual, modulation, eps, update, gate, projection[0][2])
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
        if self.joint and i >= self.scaled_layers and isinstance(h, tuple) and len(out) == 3:
            from .kernels.cutedsl.sm10x.mx_joint import projected_attention

            y = projected_attention(h, packed, attn, self.cos, self.sin, self.layout, i, out)
            return project(y, out)
        combined = project(h, packed)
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
            gate = combined[..., 3840:]
            if self.use_paged:
                # Fuse gating into the output projection's MXFP8 activation pack.
                y = paged_attention(q[0], self.layout, i)
                return project(y.view_as(gate), out, gate=gate)
            y = gated_attention(q, gate, out, layout=self.layout, layer=i, half=self.fp16_accum)
        return project(y, out)

    def mlp(self, mlp, h, up):
        if len(up) == 3:
            return project(gate_up(h, *up), up[1])
        combined = project(h, up[0])
        return project(combined, up[1], glu=True)
