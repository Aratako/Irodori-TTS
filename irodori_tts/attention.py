"""Masked self-attention dispatch for the reference and preceding-audio encoders.

Boolean key-padding masks make ``F.scaled_dot_product_attention`` ineligible for
the FlashAttention backend, so masked attention silently falls back to slower
kernels. Hopper inference prefers PyTorch varlen over the FA3 fallback.
BF16 diffusion graphs also use these checks before building page tables.

All helpers take tensors in (B, S, H, D) layout.

Invariant: key-padding masks passed here are prefix-contiguous (right padding).
The FA3 ``seqused`` path relies on that invariant; callers must not pass masks
with holes.

Set ``IRODORI_ATTENTION_BACKEND=sdpa`` to disable external FlashAttention kernels.
Set ``IRODORI_SDPA_CUDNN=0`` to drop cuDNN from the SDPA priority.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .kernels import fa2, fa3, fa4
from .kernels.flash import FLASH_DTYPES, disabled, is_blackwell, is_hopper

# cuDNN handles bool-masked SDPA well on Ampere+; keep the standard fallbacks
# behind it for shapes/dtypes it rejects.
_SDPA_PRIORITY = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


def _sdpa_priority() -> list[SDPBackend]:
    # cuDNN builds an execution plan per new shape, which dominates variable-length inference.
    if os.environ.get("IRODORI_SDPA_CUDNN", "").strip() == "0":
        return _SDPA_PRIORITY[1:]
    return _SDPA_PRIORITY


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=False,
    )
    return y.transpose(1, 2)


def masked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    """SDPA in (B, S, H, D) layout with the masked-attention backend priority."""
    if attn_mask is None or not q.is_cuda:
        return _sdpa(q, k, v, attn_mask)
    with sdpa_kernel(_sdpa_priority(), set_priority=True):
        return _sdpa(q, k, v, attn_mask)


def prefix_key_mask_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor | None,
) -> torch.Tensor:
    """
    Self-attention with a shared prefix-contiguous key/query padding mask.

    q, k, v: (B, S, H, D); key_mask: (B, S) bool or None.

    Output matches SDPA-with-bool-mask semantics on valid rows. Padding rows
    are zeroed during inference, including entirely masked sequences.
    """
    if key_mask is None:
        # No mask: the default dispatch already picks FlashAttention.
        return _sdpa(q, k, v, None)
    if (
        not torch.is_grad_enabled()
        and q.shape[-1] == 64
        and q.dtype == k.dtype == v.dtype
        and q.dtype in FLASH_DTYPES
        and (is_blackwell(q.device) or is_hopper(q.device))
        and not disabled()
    ):
        lengths = key_mask.sum(dim=1, dtype=torch.int32)
        padding = ~key_mask[:, :, None, None]
        if is_blackwell(q.device) and fa4.load() is not None:
            used = lengths.clamp_min(1)
            return fa4.varlen(q, k, v, seqused_q=used, seqused_k=used).masked_fill(padding, 0)
        if (
            torch.backends.cuda.is_flash_attention_available()
            and torch.backends.cuda.flash_sdp_enabled()
        ):
            return fa2.prefix(q, k, v, lengths, padding)
    if (
        q.shape[-1] % 8 == 0
        and q.shape[-1] <= 256
        and fa3.usable(q.device, q.dtype)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
    ):
        return fa3.prefix(q, k, v, key_mask)
    # SDPA fallback: guarantee >=1 valid key per row (sync-free). The efficient
    # backend returns zeros for fully masked rows but cuDNN does not promise
    # that; redirecting empty rows to position 0 keeps them finite, and callers
    # only ever produce such rows with zeroed inputs, so the result stays zero.
    safe_mask = key_mask.clone()
    safe_mask[:, 0] |= ~key_mask.any(dim=1)
    out = masked_sdpa(q, k, v, safe_mask[:, None, None, :])
    if not torch.is_grad_enabled():
        out = out.masked_fill(~key_mask[:, :, None, None], 0)
    return out
