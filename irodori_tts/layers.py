"""Building blocks shared by the encoders, the Duration Predictor and the DiT.

Normalization, the SwiGLU MLP, timestep embeddings, the two rotary position embeddings and
the tensor helpers for patching and pooling masked sequences.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square normalization over the last axis with a learned scale.

    ``dim`` is the shape of the scale; a tuple normalizes over its last entry and learns
    one scale per position of the leading entries (per attention head, for example).
    The computation runs in float32 and the result is cast back to the input dtype.
    """

    def __init__(self, dim: int | tuple[int, ...], eps: float = 1e-6):
        super().__init__()
        if isinstance(dim, int):
            dim = (dim,)
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight).to(x_dtype)


class LowRankAdaLN(nn.Module):
    """Echo-style adaptive normalization with low-rank refinement of the condition.

    ``cond_embed`` (B, 1, 3 * model_dim) holds shift, scale and gate. Each part gets a
    zero-initialized low-rank residual, so the layer starts as plain AdaLN. Returns the
    modulated activations and the residual gate (tanh) for the sub-layer output.
    """

    def __init__(self, model_dim: int, rank: int, eps: float):
        super().__init__()
        rank = max(1, min(int(rank), int(model_dim)))
        self.eps = eps
        self.shift_down = nn.Linear(model_dim, rank, bias=False)
        self.scale_down = nn.Linear(model_dim, rank, bias=False)
        self.gate_down = nn.Linear(model_dim, rank, bias=False)
        self.shift_up = nn.Linear(rank, model_dim, bias=True)
        self.scale_up = nn.Linear(rank, model_dim, bias=True)
        self.gate_up = nn.Linear(rank, model_dim, bias=True)
        # Match Echo/JAX AdaLN behavior: zero-init output projections.
        nn.init.zeros_(self.shift_up.weight)
        nn.init.zeros_(self.scale_up.weight)
        nn.init.zeros_(self.gate_up.weight)
        if self.shift_up.bias is not None:
            nn.init.zeros_(self.shift_up.bias)
        if self.scale_up.bias is not None:
            nn.init.zeros_(self.scale_up.bias)
        if self.gate_up.bias is not None:
            nn.init.zeros_(self.gate_up.bias)

    def modulation(self, cond_embed: torch.Tensor) -> tuple[torch.Tensor, ...]:
        shift, scale, gate = cond_embed.chunk(3, dim=-1)
        shift = self.shift_up(self.shift_down(F.silu(shift))) + shift
        scale = self.scale_up(self.scale_down(F.silu(scale))) + scale
        gate = self.gate_up(self.gate_down(F.silu(gate))) + gate
        return shift, scale, torch.tanh(gate)

    def forward(
        self, x: torch.Tensor, cond_embed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = self.modulation(cond_embed)
        x_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        x = x * (1.0 + scale) + shift
        return x.to(x_dtype), gate


class SwiGLU(nn.Module):
    """Gated MLP: ``w2(silu(w1(x)) * w3(x))``."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def get_timestep_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding (B, dim) of flow times ``timestep`` (B,) in [0, 1]."""
    assert dim % 2 == 0
    half = dim // 2
    freqs = 1000.0 * torch.exp(
        -torch.log(timestep.new_full((), 10000.0, dtype=torch.float32))
        * torch.arange(half, device=timestep.device, dtype=torch.float32)
        / half
    )
    args = timestep[:, None].float() * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(timestep.dtype)


# Two rotary embeddings. The encoders rotate every row by the same positions 0..S-1 and
# cache the complex factors; the DiT rotates each row by its own frame positions, which
# differ between rows that continue audio of different lengths.


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    """Complex rotation factors (end, dim / 2) for positions 0..end-1."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(end, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.complex(torch.cos(freqs), torch.sin(freqs))


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` (B, S, H, Dh), Dh even, by ``freqs_cis`` (S, Dh / 2)."""
    x_ = torch.view_as_complex(x.float().reshape(*x.shape[:3], -1, 2))
    x_ = x_ * freqs_cis[None, :, None, :]
    x_ = torch.view_as_real(x_).reshape_as(x)
    return x_.type_as(x)


def rotary(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` (B, S, H, Dh) by per-row ``positions`` (B, S)."""
    dim = x.shape[-1]
    inv = 10000.0 ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    angle = positions.float()[:, :, None] * inv
    cos, sin = angle.cos()[:, :, None], angle.sin()[:, :, None]
    a, b = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


def half_rotary(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply :func:`rotary` to the first half of the heads; the other half carries no position."""
    a, b = x.chunk(2, dim=-2)
    return torch.cat((rotary(a, positions), b), dim=-2)


def patch_sequence_with_mask(
    seq: torch.Tensor,
    mask: torch.Tensor,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Patch along the sequence axis:
      seq: (B, S, D) -> (B, ceil(S / patch), D * patch)
      mask: (B, S) -> (B, ceil(S / patch)) with any() over the patch window.

    Invalid frames are zeroed and the last patch is padded, so every real frame stays
    available, including sequences shorter than one patch.
    """
    if seq.ndim != 3 or mask.ndim != 2:
        raise ValueError(
            f"Expected seq=(B,S,D), mask=(B,S), got seq={tuple(seq.shape)} mask={tuple(mask.shape)}"
        )
    if seq.shape[0] != mask.shape[0] or seq.shape[1] != mask.shape[1]:
        raise ValueError(
            f"Sequence/mask shape mismatch: seq={tuple(seq.shape)}, mask={tuple(mask.shape)}. "
            "Expected matching (B,S)."
        )
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    bsz, seq_len, dim = seq.shape
    # Invalid frames must not enter an otherwise valid patch.
    seq = seq.masked_fill(~mask.unsqueeze(-1), 0)
    padding = (-seq_len) % patch_size if seq_len else patch_size
    seq = F.pad(seq, (0, 0, 0, padding))
    mask = F.pad(mask, (0, padding))
    return (
        seq.reshape(bsz, -1, dim * patch_size),
        mask.reshape(bsz, -1, patch_size).any(dim=-1),
    )


def masked_mean(state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``state`` (B, S, D) over the valid positions of ``mask`` (B, S); zero for
    a row without valid positions."""
    mask_f = mask.unsqueeze(-1).to(dtype=state.dtype)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (state * mask_f).sum(dim=1) / denom
