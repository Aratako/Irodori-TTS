"""FlashAttention-3 capability probe and packed and paged entry points."""

import torch

from ..flash import FLASH_DTYPES, disabled

try:  # optional dependency: flash_attn_3 prebuilt wheel installs this module
    from flash_attn_interface import flash_attn_varlen_func as _varlen_func
except Exception:  # pragma: no cover - flash_attn_3 not installed
    _varlen_func = None

_device_ok_cache: dict[int, bool] = {}


def _probe(device: torch.device) -> bool:
    """Run a minimal FA3 call once to confirm the installed kernels actually
    support this GPU (a capability check alone would wrongly admit
    architectures the wheel was not built for, e.g. Blackwell with an
    SM90-only build)."""
    try:
        with torch.no_grad():
            q = torch.zeros(2, 1, 64, device=device, dtype=torch.bfloat16)
            cu = torch.tensor([0, 2], device=device, dtype=torch.int32)
            varlen(q, q, q, cu, cu, 2, 2)
        return True
    except Exception:
        return False


def _device_ok(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    ok = _device_ok_cache.get(index)
    if ok is None:
        major, _ = torch.cuda.get_device_capability(index)
        ok = major in (8, 9) and _probe(torch.device("cuda", index))
        _device_ok_cache[index] = ok
    return ok


def usable(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether the FlashAttention-3 varlen kernel can run for this device and dtype."""
    return (
        _varlen_func is not None and not disabled() and dtype in FLASH_DTYPES and _device_ok(device)
    )


def varlen(q, k, v, cu_q, cu_k, max_q, max_k, *, seqused_q=None, seqused_k=None, **kwargs):
    out = _varlen_func(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_q,
        max_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        **kwargs,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out


def _fixed_stride_cu_seqlens(batch: int, seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.arange(
        0,
        (batch + 1) * seq_len,
        seq_len,
        device=device,
        dtype=torch.int32,
    )


def prefix(q, k, v, key_mask):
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
    out = varlen(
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


def scheduler(layout, heads, dim):
    from flash_attn_interface import get_scheduler_metadata

    return get_scheduler_metadata(
        len(layout.counts),
        layout.max_q,
        layout.pages.shape[-1],
        heads,
        heads,
        dim,
        layout.counts,
        cu_seqlens_q=layout.cu_q,
        page_size=1,
        num_splits=1,
    )


def paged(q, layout, layer):
    from flash_attn_interface import flash_attn_with_kvcache

    return flash_attn_with_kvcache(
        q,
        layout.keys,
        layout.values,
        cache_seqlens=layout.counts,
        page_table=layout.pages[layer],
        cu_seqlens_q=layout.cu_q,
        max_seqlen_q=layout.max_q,
        scheduler_metadata=layout.metadata,
        num_splits=1,
    )
