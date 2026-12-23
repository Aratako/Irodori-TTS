"""Diffusion forward for CUDA graph capture. Each backend owns its activation layout."""

import torch
import torch.nn.functional as F

from .kernels.flash import prefer_flash_attention
from .kernels.workspace import empty_workspace


def velocity(model, x, mask, modulation, projections, ops):
    """Apply one RF or MeanFlow evaluation with a shared per-step modulation table."""
    residual = model.in_proj(ops.inputs(x))
    update = gate = None
    for i, block in enumerate(model.blocks):
        attn_mod, mlp_mod = modulation[i].chunk(2)
        qkvg, up = projections[i]
        # Each norm commits the pending gated update to the residual in place.
        h = ops.normalize(residual, attn_mod, block.attention_adaln.eps, update, gate)
        y = ops.attention(i, block.attention, h, qkvg)
        h = ops.normalize(residual, mlp_mod, block.mlp_adaln.eps, y, attn_mod[2])
        update = ops.mlp(block.mlp, h, up)
        gate = mlp_mod[2]
    out = model.out_proj(ops.final_norm(model.out_norm, residual, update, gate))
    return ops.outputs(out) * mask[:, :, None]


class TorchOps:
    """SDPA and variable-length FlashAttention share the same projection layout."""

    def __init__(self, pairs, layout, cos, sin, *, packed, paged):
        self.pairs = pairs
        self.layout = layout
        self.cos = cos
        self.sin = sin
        self.packed = packed
        self.paged = paged

    def inputs(self, x):
        return x.flatten(0, 1)[self.layout.take][None] if self.packed else x

    def outputs(self, out):
        return out[0][self.layout.restore] if self.packed else out

    @staticmethod
    def normalize(residual, modulation, eps, update, gate):
        from .kernels.triton.norm import modulated_rms

        return modulated_rms(residual, modulation[0], modulation[1], eps, update, gate)

    @staticmethod
    def final_norm(norm, residual, update, gate):
        return norm(residual + gate * update)

    def attention(self, i, attn, h, qkvg):
        from .kernels.triton.norm import gated_product, norm_rope

        shape = (*h.shape[:2], attn.heads, attn.head_dim)
        if qkvg is not None:
            q, k, v, gating = F.linear(h, qkvg).chunk(4, dim=-1)
        else:
            q, k, v, gating = attn.wq(h), attn.wk(h), attn.wv(h), attn.gate(h)
        if self.paged:
            norm_rope(q, k, attn, self.cos, self.sin, v, self.layout.keys, self.layout.values)
            y = self.layout.paged_attention(q.view(shape), i)
        else:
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
        from .kernels.triton.norm import gated_product

        if up is None:
            return mlp(h)
        left, right = F.linear(h, up).chunk(2, dim=-1)
        return mlp.w2(gated_product(left, right, silu=True))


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
    """Contiguous target and context K/V with fused gating and tuned projections."""

    def __init__(self, start, mask, valid, keys, values, rows, tags, *, fp16_accum, deterministic):
        from .kernels.f16_dispatcher import prepare_key_mask

        b, t = mask.shape
        self.fp16_accum = fp16_accum
        self.deterministic = deterministic
        self.start = start
        self.valid = F.pad(valid, (0, -valid.size(1) % 32))
        self.packed_mask = prepare_key_mask(self.valid, keys.dtype)
        length = self.valid.size(1)
        layers, heads, dim = keys.shape[2:]
        # The graph pool recycles these buffers across phases and length buckets.
        # Large batches concatenate one layer at a time to limit target storage.
        self.buffered = 2 * layers * b * t * heads * dim * keys.element_size() <= 384 * 2**20
        offset = t if self.buffered else 0
        shape = (2, layers, b, length - t + offset, heads, dim)
        max_elements = 512 * 2**20 // keys.element_size()
        self.kv = empty_workspace(keys, shape, max_elements=max_elements).zero_()
        for dst, src in zip(self.kv, (keys, values), strict=True):
            context = dst[:, :, offset : offset + src.size(1)]
            src = src.movedim(2, 0)
            for first in range(0, b - tags, rows):
                context[:, first : first + rows].copy_(src[:, :rows])
            if tags:
                context[:, -tags:].copy_(src[:, -tags:])

    @staticmethod
    def inputs(x):
        return x

    @staticmethod
    def outputs(out):
        return out

    @staticmethod
    def normalize(residual, modulation, eps, update, gate):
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

        kv = self.kv[:, i].unbind()
        q, k, combined = f16.qkvg(
            h,
            qkvg,
            attn,
            self.start,
            kv if self.buffered else None,
            fp16_accum=self.fp16_accum,
            deterministic=self.deterministic,
        )
        if self.buffered:
            v = kv[1]
        else:
            k = torch.cat((k, kv[0]), 1)
            v = torch.cat((combined[..., 2560:3840].view_as(q), kv[1]), 1)
        y = f16.attention(
            q, k, v, self.valid, combined, packed_mask=self.packed_mask, fp16_accum=self.fp16_accum
        )
        return f16.half_linear(
            y, attn.wo.weight, fp16_accum=self.fp16_accum, deterministic=self.deterministic
        )

    def mlp(self, mlp, h, up):
        from .kernels import f16_dispatcher as f16

        y = f16.swiglu(h, up, fp16_accum=self.fp16_accum, deterministic=self.deterministic)
        return f16.half_linear(
            y, mlp.w2.weight, fp16_accum=self.fp16_accum, deterministic=self.deterministic
        )
