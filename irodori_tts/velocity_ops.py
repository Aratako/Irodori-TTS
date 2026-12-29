"""Diffusion forward for CUDA graph capture. Packed backends share the frame and K/V layout."""

import torch
import torch.nn.functional as F

from .kernels.flash import prefer_flash_attention


def velocity(model, x, mask, modulation, projections, ops):
    """Apply one RF or MeanFlow evaluation with a shared per-step modulation table."""
    if ops.packed:
        x = x.flatten(0, 1)[ops.layout.take][None]
    residual = model.in_proj(x)
    update = gate = None
    for i, block in enumerate(model.blocks):
        attn_mod, mlp_mod = modulation[i].chunk(2)
        qkvg, up = projections[i]
        # Each norm commits the pending gated update to the residual in place.
        h = ops.normalize(residual, attn_mod, block.attention_adaln.eps, update, gate, qkvg)
        y = ops.attention(i, block.attention, h, qkvg)
        h = ops.normalize(residual, mlp_mod, block.mlp_adaln.eps, y, attn_mod[2], up)
        update = ops.mlp(block.mlp, h, up)
        gate = mlp_mod[2]
    out = model.out_proj(ops.final_norm(model.out_norm, residual, update, gate))
    if ops.packed:
        out = out[0][ops.layout.restore]
    return out * mask[:, :, None]


class TorchOps:
    """SDPA and variable-length FlashAttention share the same projection layout."""

    def __init__(self, pairs, layout, cos, sin, *, packed, paged):
        self.pairs = pairs
        self.layout = layout
        self.cos = cos
        self.sin = sin
        self.packed = packed
        self.paged = paged

    @staticmethod
    def normalize(residual, modulation, eps, update, gate, projection):
        from .kernels.f16_dispatcher import modulated_rms

        return modulated_rms(residual, modulation[0], modulation[1], eps, update, gate)

    @staticmethod
    def final_norm(norm, residual, update, gate):
        from .kernels.f16_dispatcher import final_norm

        return final_norm(norm, residual, update, gate)

    def attention(self, i, attn, h, qkvg):
        from .kernels.triton.norm import gated_product, norm_rope

        shape = (*h.shape[:2], attn.heads, attn.head_dim)
        if self.paged:
            from .kernels.f16_dispatcher import packed_qkvg, paged_attention

            q, gating = packed_qkvg(
                h, qkvg, attn, self.cos, self.sin, self.layout.keys, self.layout.values
            )
            y = paged_attention(q.view(shape)[0], self.layout, i, gating)
            return attn.wo(y.reshape_as(h))
        if qkvg is not None:
            q, k, v, gating = F.linear(h, qkvg).chunk(4, dim=-1)
        else:
            q, k, v, gating = attn.wq(h), attn.wk(h), attn.wv(h), attn.gate(h)
        norm_rope(q, k, attn, self.cos, self.sin)
        key, value = self.pairs[i]
        q, k, v = q.view(shape), k.view(shape), v.view(shape)
        if self.packed:
            y = self.layout.attend(q, k, v, key, value)
        else:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                torch.cat((k, key), 1).transpose(1, 2),
                torch.cat((v, value), 1).transpose(1, 2),
                attn_mask=self.layout,
            ).transpose(1, 2)
        y = y.reshape_as(h)
        return attn.wo(gated_product(gating, y) if qkvg is not None else y * torch.sigmoid(gating))

    def mlp(self, mlp, h, up):
        if up is None:
            return mlp(h)
        from .kernels.f16_dispatcher import packed_swiglu

        return mlp.w2(packed_swiglu(h, up))


def supports_fused_f16(model):
    """The fused RoPE and attention kernels specialize the v5 Small head layout."""
    return (
        model.dtype in (torch.float16, torch.bfloat16)
        and model.cfg.model_dim == 1280
        and model.cfg.num_heads == 20
        and all(block.attention.head_dim == 64 for block in model.blocks)
        and not prefer_flash_attention(model.device)
    )


class FusedOps:
    """v5 Small projections and gated attention with per-token rotary positions."""

    packed = True

    def __init__(self, layout, positions, *, fp16_accum, deterministic):
        self.layout = layout
        self.positions = positions
        self.fp16_accum = fp16_accum
        self.deterministic = deterministic

    @staticmethod
    def normalize(residual, modulation, eps, update, gate, projection):
        from .kernels.triton.norm import norm

        if update is None:
            return norm(residual, modulation, eps, mod=True)
        return norm(update, modulation, eps, mod=True, residual=residual, gate=gate)

    @staticmethod
    def final_norm(layer, residual, update, gate):
        from .kernels.triton.norm import norm

        return norm(update, layer.weight, layer.eps, residual=residual, gate=gate)

    def attention(self, i, attn, h, qkvg):
        from .kernels import f16_dispatcher as f16

        q, _, combined = f16.qkvg(
            h,
            qkvg,
            attn,
            self.positions,
            (self.layout.keys, self.layout.values),
            fp16_accum=self.fp16_accum,
            deterministic=self.deterministic,
        )
        y = f16.warp_paged_attention(q[0], self.layout, i, combined, self.fp16_accum)
        return f16.half_linear(
            y, attn.wo.weight, fp16_accum=self.fp16_accum, deterministic=self.deterministic
        )

    def mlp(self, mlp, h, up):
        from .kernels import f16_dispatcher as f16

        y = f16.swiglu(h, up, fp16_accum=self.fp16_accum, deterministic=self.deterministic)
        return f16.half_linear(
            y, mlp.w2.weight, fp16_accum=self.fp16_accum, deterministic=self.deterministic
        )
