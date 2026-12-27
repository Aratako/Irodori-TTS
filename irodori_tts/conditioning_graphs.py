"""FP16 and BF16 latent and duration operations for the v5 Small conditioning graph."""

import torch
import torch.nn.functional as F

from .encoders import LatentEncoder
from .kernels.f16_dispatcher import (
    duration_modulations,
    duration_readout,
    latent_attention,
    project,
)
from .kernels.triton.shared import duration
from .kernels.triton.shared.attention import pack_key_mask, phase
from .kernels.triton.shared.norm import gated_product, norm
from .packed_weights import join_projections


class FusedLatentEncoder(LatentEncoder):
    """Preserve parameter names so adapter loading can use the standard encoder."""

    def __init__(self, source):
        torch.nn.Module.__init__(self)
        self.in_proj = source.in_proj
        self.blocks = source.blocks
        self.head_dim = source.head_dim
        self.register_buffer("_freqs_cis_cache", source._freqs_cis_cache, persistent=False)
        dense = iter(join_projections(b for b in self.blocks if not hasattr(b, "packed")))
        self.projections = [None if hasattr(b, "packed") else next(dense) for b in self.blocks]

    def forward(self, latent, mask):
        if not self.blocks or any(hasattr(module, "base_layer") for module in self.modules()):
            return super().forward(latent, mask)
        mask = mask.contiguous()
        factors = phase(torch.arange(latent.size(1), device=latent.device), dtype=latent.dtype)
        x = self.in_proj(latent.masked_fill(~mask[..., None], 0)) / 6.0
        # Amortize mask packing over the encoder blocks on longer inputs.
        key_mask = pack_key_mask(mask) if mask.size(1) >= 96 else mask
        residual = None
        for block, weights in zip(self.blocks, self.projections, strict=True):
            if weights is None:
                from .mx_layers import latent_block

                x, residual = latent_block(block, x, residual, factors, key_mask)
                continue
            qkv, up = weights
            ln = block.attention_norm
            h = norm(x, ln.weight, ln.eps, residual=residual)
            if residual is None:
                residual = x
            y = latent_attention(project(h, qkv), block.attention, factors, key_mask)
            ln = block.mlp_norm
            h = norm(project(y, block.attention.wo.weight), ln.weight, ln.eps, residual=residual)
            x = project(project(h, up), block.mlp.w2.weight, glu=True)
        # Only attention mixes positions and it excludes masked keys at every layer.
        return (residual + x).masked_fill(~mask[..., None], 0)


class DurationPlan:
    """Joined projections shared across the encoder graph's length buckets."""

    @staticmethod
    def supports(predictor, batch):
        return (
            predictor is not None
            and len(predictor.token_blocks) == 3
            and predictor.speaker_dim == 768
            and predictor.token_blocks[0].voice_modulation.in_features == 512
            and predictor.token_input_proj.out_features == 1024
            and 0 < predictor.scope_open_ids.numel() <= 16
            and all(
                0 < batch[name].size(1) <= 1024 for name in ("text_ids", "voice_ids", "style_ids")
            )
            and batch["ref_mask"].size(1) <= 4096
        )

    def __init__(self, predictor):
        self.mods = (None, None, None)
        self.bias = None
        self.up = [None] * len(predictor.token_blocks)
        self.refresh(predictor)

    @torch.inference_mode()
    def refresh(self, predictor):
        """Keep the addresses recorded by encoder graphs across adapter changes."""
        blocks = predictor.token_blocks
        names = ("modulation", "voice_modulation", "style_modulation")
        self.mods = tuple(
            torch.cat([getattr(block, name).weight for block in blocks], out=target)
            for name, target in zip(names, self.mods, strict=True)
        )
        self.bias = torch.cat([block.modulation.bias for block in blocks], out=self.bias)
        for i, block in enumerate(blocks):
            self.up[i] = torch.cat((block.mlp.w1.weight, block.mlp.w3.weight), out=self.up[i])

    def run(self, predictor, text, mask, ids, speaker, voice, style):
        # Empty rows contribute one zero-state token, including when the
        # transcript was dropped independently of its captions.
        empty = ~mask.any(1)
        text = text.masked_fill(empty[:, None, None], 0)
        mask = mask.clone()
        mask[:, 0] |= empty
        units, sources = duration.layout(predictor, ids, mask)
        mods = duration_modulations(speaker, voice, style, self.mods, self.bias)
        residual = x = predictor.token_input_proj(text)
        gate = None
        for i, block in enumerate(predictor.token_blocks):
            h, gate = duration.modulate(x, residual, gate, block.norm, mods, i)
            x = block.mlp.w2(gated_product(*F.linear(h, self.up[i]).chunk(2, -1), silu=True))
        return duration_readout(predictor, x, residual, gate, mask, units, sources)

    def __call__(self, predictor, conditions, ids):
        text, mask = conditions.text, conditions.text_mask
        speaker = duration.pool(conditions.speaker, conditions.speaker_mask, predictor.null_speaker)
        voice = duration.pool(conditions.voice, conditions.voice_mask)
        style = duration.pool(conditions.style, conditions.style_mask)
        return self.run(predictor, text, mask.contiguous(), ids, speaker, voice, style)
