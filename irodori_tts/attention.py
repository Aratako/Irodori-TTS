"""Masked self-attention dispatch for the reference and preceding-audio encoders.

Boolean key-padding masks make ``F.scaled_dot_product_attention`` ineligible for
the FlashAttention backend, so masked attention silently falls back to slower
kernels. Use FA3 on Ampere through Hopper and optional FA4 on Blackwell.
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
from functools import cache

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:  # optional dependency: flash_attn_3 prebuilt wheel installs this module
    from flash_attn_interface import flash_attn_varlen_func as _fa3_varlen_func
except Exception:  # pragma: no cover - flash_attn_3 not installed
    _fa3_varlen_func = None

# cuDNN handles bool-masked SDPA well on Ampere+; keep the standard fallbacks
# behind it for shapes/dtypes it rejects.
_SDPA_PRIORITY = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

_FLASH_DTYPES = (torch.float16, torch.bfloat16)

_fa3_device_ok_cache: dict[int, bool] = {}


def _flash_disabled() -> bool:
    return os.environ.get("IRODORI_ATTENTION_BACKEND", "").strip().lower() == "sdpa"


def _sdpa_priority() -> list[SDPBackend]:
    # cuDNN builds an execution plan per new shape, which dominates variable-length inference.
    if os.environ.get("IRODORI_SDPA_CUDNN", "").strip() == "0":
        return _SDPA_PRIORITY[1:]
    return _SDPA_PRIORITY


def _fa3_probe(device: torch.device) -> bool:
    """Run a minimal FA3 call once to confirm the installed kernels actually
    support this GPU (a capability check alone would wrongly admit
    architectures the wheel was not built for, e.g. Blackwell with an
    SM90-only build)."""
    try:
        with torch.no_grad():
            q = torch.zeros(2, 1, 64, device=device, dtype=torch.bfloat16)
            cu = torch.tensor([0, 2], device=device, dtype=torch.int32)
            _fa3(q, q, q, cu, cu, 2, 2)
        return True
    except Exception:
        return False


def _fa3_device_ok(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    ok = _fa3_device_ok_cache.get(index)
    if ok is None:
        major, _ = torch.cuda.get_device_capability(index)
        ok = major in (8, 9) and _fa3_probe(torch.device("cuda", index))
        _fa3_device_ok_cache[index] = ok
    return ok


def fa3_usable(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether the FlashAttention-3 varlen kernel can run for this device and dtype."""
    return (
        _fa3_varlen_func is not None
        and not _flash_disabled()
        and dtype in _FLASH_DTYPES
        and _fa3_device_ok(device)
    )


@cache
def _load_fa4():
    try:
        from flash_attn.cute import flash_attn_varlen_func
    except (ImportError, OSError, RuntimeError):
        return None
    return flash_attn_varlen_func


def is_blackwell(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] in (10, 11, 12)
    )


def fa2(*args, **kwargs):
    from torch.nn.attention.varlen import varlen_attn

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return varlen_attn(*args, **kwargs)


def fa4_usable(device: torch.device, dtype: torch.dtype) -> bool:
    return (
        dtype in _FLASH_DTYPES
        and is_blackwell(device)
        and not _flash_disabled()
        and _load_fa4() is not None
    )


def fa4(q, k, v, cu_q=None, cu_k=None, max_q=None, max_k=None, **kwargs):
    out, _ = _load_fa4()(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        num_splits=1,
        **kwargs,
    )
    return out


def _fa3(q, k, v, cu_q, cu_k, max_q, max_k, *, seqused_q=None, seqused_k=None):
    out = _fa3_varlen_func(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_q,
        max_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out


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


def _fixed_stride_cu_seqlens(batch: int, seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.arange(
        0,
        (batch + 1) * seq_len,
        seq_len,
        device=device,
        dtype=torch.int32,
    )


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
    are zeroed on the FlashAttention paths (SDPA leaves finite garbage there). Rows whose
    mask is entirely False yield zeros on both paths, provided their inputs are
    zero, which the callers guarantee.
    """
    if key_mask is None:
        # No mask: the default dispatch already picks FlashAttention.
        return _sdpa(q, k, v, None)
    if (
        not torch.is_grad_enabled()
        and q.shape[-1] == 64
        and q.dtype == k.dtype == v.dtype
        and q.dtype in _FLASH_DTYPES
        and is_blackwell(q.device)
        and not _flash_disabled()
    ):
        lengths = key_mask.sum(dim=1, dtype=torch.int32)
        padding = ~key_mask[:, :, None, None]
        if _load_fa4() is not None:
            used = lengths.clamp_min(1)
            return fa4(q, k, v, seqused_q=used, seqused_k=used).masked_fill(padding, 0)
        if (
            torch.backends.cuda.is_flash_attention_available()
            and torch.backends.cuda.flash_sdp_enabled()
        ):
            # Split each row into two sequences in place so padding cannot affect valid keys.
            width = q.shape[1]
            parts = torch.stack((lengths, width - lengths), dim=1)
            cu = F.pad(parts.flatten().cumsum(0, dtype=torch.int32), (1, 0))
            out = fa2(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), cu, cu, width, width)
            return out.view_as(q).masked_fill_(padding, 0)
    if (
        q.shape[-1] % 8 == 0
        and q.shape[-1] <= 256
        and fa3_usable(q.device, q.dtype)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
    ):
        bsz, seq_len, heads, head_dim = q.shape
        # Fully masked rows attend to position 0 instead; combined with the
        # input masking below their keys/values are zero, so the result stays
        # zero.
        seqused = key_mask.sum(dim=1, dtype=torch.int32).clamp_(min=1)
        cu = _fixed_stride_cu_seqlens(bsz, seq_len, q.device)
        # The kernel leaves rows beyond ``seqused`` uninitialized (possibly
        # NaN), both in the forward output and in the backward dq/dk/dv.
        # masked_fill cleans them NaN-safely: its backward fills the padding
        # rows of the incoming gradient with exact zeros (a plain multiply
        # would keep NaN * 0 = NaN).
        pad_rows = ~key_mask[:, :, None, None]
        q = q.masked_fill(pad_rows, 0)
        k = k.masked_fill(pad_rows, 0)
        v = v.masked_fill(pad_rows, 0)
        out = _fa3(
            q.reshape(bsz * seq_len, heads, head_dim),
            k.reshape(bsz * seq_len, heads, head_dim),
            v.reshape(bsz * seq_len, heads, head_dim),
            cu,
            cu,
            seq_len,
            seq_len,
            seqused_q=seqused,
            seqused_k=seqused,
        )
        out = out.view(bsz, seq_len, heads, head_dim)
        return out.masked_fill(pad_rows, 0)
    # SDPA fallback: guarantee >=1 valid key per row (sync-free). The efficient
    # backend returns zeros for fully masked rows but cuDNN does not promise
    # that; redirecting empty rows to position 0 keeps them finite, and callers
    # only ever produce such rows with zeroed inputs, so the result stays zero.
    safe_mask = key_mask.clone()
    safe_mask[:, 0] |= ~key_mask.any(dim=1)
    return masked_sdpa(q, k, v, safe_mask[:, None, None, :])
