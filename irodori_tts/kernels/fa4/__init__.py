"""CuTe FlashAttention-4 variable-length and paged entry points."""

import sys
import warnings
from functools import cache

import torch

from ..flash import FLASH_DTYPES, disabled, is_blackwell


@cache
def load():
    try:
        import cutlass

        # CuTe enables these by default at import. FA4 and QuACK use retired
        # names both on import and during lazy JIT. Leave our kernels and
        # explicit -W / PYTHONWARNINGS policies alone.
        if not sys.warnoptions and hasattr(cutlass, "DSLDeprecationWarning"):
            warnings.filterwarnings(
                "ignore",
                category=cutlass.DSLDeprecationWarning,
                module=r"^(?:flash_attn\.cute|quack)(?:\.|$)",
            )
        if sys.platform == "win32":
            from ._windows import load_varlen

            return load_varlen()
        from flash_attn.cute import flash_attn_varlen_func
    except (ImportError, OSError, RuntimeError):
        return None
    return flash_attn_varlen_func


def usable(device: torch.device, dtype: torch.dtype) -> bool:
    return dtype in FLASH_DTYPES and is_blackwell(device) and not disabled() and load() is not None


def varlen(q, k, v, cu_q=None, cu_k=None, max_q=None, max_k=None, **kwargs):
    out, _ = load()(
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


def paged(q, layout, layer):
    return varlen(
        q,
        layout.keys,
        layout.values,
        cu_q=layout.cu_q,
        seqused_k=layout.counts,
        page_table=layout.pages[layer],
        max_q=layout.max_q,
        max_k=layout.pages.shape[-1],
    )
