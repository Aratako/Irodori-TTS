"""Device and environment checks for the FlashAttention backends."""

import os

import torch

FLASH_DTYPES = (torch.float16, torch.bfloat16)


def disabled() -> bool:
    return os.environ.get("IRODORI_ATTENTION_BACKEND", "").strip().lower() == "sdpa"


def prefer_flash_attention(device: torch.device) -> bool:
    """Use pre-compiled Flash-Attention on Hopper and datacenter Blackwell."""
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] in (9, 10)
    )


def is_hopper(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def is_blackwell(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] in (10, 11, 12)
    )
