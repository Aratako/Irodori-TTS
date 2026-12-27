"""CUDA kernels and backend selection for inference."""


def require_sm12x(device):
    """Check the operand device, not the current device or installed CUDA version."""
    import torch

    if torch.cuda.get_device_capability(device)[0] != 12:
        raise ValueError(f"SM12x kernel requires an SM12x GPU, got {device}")
