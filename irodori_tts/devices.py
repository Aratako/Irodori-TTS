"""Devices and precisions for inference: which are available, moving a module onto one,
and timing work that a device may still have queued."""

from __future__ import annotations

import gc
import time
from functools import cache
from importlib.util import find_spec

import torch

RUNTIME_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
QK_PRECISIONS = ("auto", "int8", "mxfp8", "fp16")
RUNTIME_PRECISIONS = (*RUNTIME_DTYPES, "mxfp8")


def has_scaled_mm() -> bool:
    return all(
        hasattr(torch.nn.functional, name) for name in ("scaled_mm", "ScalingType", "SwizzleType")
    )


@cache
def has_mx_cute() -> bool:
    """Check the software stack, independent of the selected Blackwell GPU."""
    return (
        bool(torch.version.cuda)
        and int(torch.version.cuda.split(".")[0]) >= 13
        and find_spec("cutlass") is not None
        and find_spec("tvm_ffi") is not None
    )


def _is_mps_available() -> bool:
    backends = getattr(torch, "backends", None)
    if backends is None or not hasattr(backends, "mps"):
        return False
    return bool(torch.backends.mps.is_available())


def _is_xpu_available() -> bool:
    try:
        return bool(torch.xpu.is_available())
    except AttributeError:
        return False


def resolve_runtime_device(device: str | torch.device) -> torch.device:
    """Parse a device name and check that this machine has it.

    CPU, CUDA (with an optional index), MPS and XPU are supported.
    """
    resolved = torch.device(device)
    if resolved.type == "cpu":
        return resolved
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA device requested but torch.cuda.is_available() is False.")
        # Bind an unindexed device before entering a different model or codec context.
        if resolved.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return resolved
    if resolved.type == "mps":
        if resolved.index is not None:
            raise ValueError("MPS device index is not supported. Use 'mps'.")
        if not _is_mps_available():
            raise ValueError("MPS device requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if resolved.type == "xpu":
        if resolved.index is not None:
            raise ValueError("XPU device index is not supported. Use 'xpu'.")
        if not _is_xpu_available():
            raise ValueError("XPU device requested but torch.xpu.is_available() is False.")
        return torch.device("xpu")
    raise ValueError(
        f"Unsupported inference device={resolved!s}. Expected one of: cpu, cuda, mps, xpu."
    )


def list_available_runtime_devices() -> list[str]:
    """Device names usable on this machine, the preferred one first."""
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if _is_mps_available():
        devices.append("mps")
    if _is_xpu_available():
        devices.append("xpu")
    devices.append("cpu")
    return devices


def default_runtime_device() -> str:
    """The preferred device of this machine: an accelerator if there is one, else the CPU."""
    return list_available_runtime_devices()[0]


def _precision_requirement(mode: str, device: torch.device) -> str | None:
    if mode == "mxfp8":
        if not supports_triton_kernels(device) or torch.cuda.get_device_capability(device)[
            0
        ] not in (10, 12):
            return "an SM10x or SM12x CUDA GPU with Triton"
        if not has_mx_cute() and not has_scaled_mm():
            return "CUDA 13 with CuTe DSL and apache-tvm-ffi"
    if mode == "bf16" and device.type not in ("cuda", "xpu"):
        return "a CUDA or XPU device"
    if mode == "fp16" and (device.type != "cuda" or torch.version.cuda is None):
        return "a CUDA device"
    return None


def supports_triton_kernels(device: torch.device) -> bool:
    """Check whether the fused CUDA kernels can run on this device."""
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] >= 8
        and find_spec("triton") is not None
    )


def list_available_runtime_precisions(device: str | torch.device) -> list[str]:
    """Precision names usable on ``device``."""
    resolved = resolve_runtime_device(device)
    return [mode for mode in RUNTIME_PRECISIONS if _precision_requirement(mode, resolved) is None]


def resolve_runtime_dtype(*, precision: str, device: torch.device) -> torch.dtype:
    """The floating-point dtype of a precision name on ``device``."""
    mode = str(precision).strip().lower()
    if mode not in RUNTIME_PRECISIONS:
        choices = ", ".join(RUNTIME_PRECISIONS)
        raise ValueError(f"Unsupported precision={precision!r}. Expected one of {choices}.")
    requirement = _precision_requirement(mode, device)
    if requirement:
        raise ValueError(f"precision={mode!r} requires {requirement}.")
    return torch.float16 if mode == "mxfp8" else RUNTIME_DTYPES[mode]


def move_module(
    module: torch.nn.Module, *, device: torch.device, dtype: torch.dtype
) -> torch.nn.Module:
    """Move ``module`` to ``device`` and cast its floating-point parameters and buffers to
    ``dtype``. Tensors of other dtypes (token ids, masks, packed integer weights of a
    quantized model) keep theirs, and the ``Parameter`` objects stay the same."""
    module.to(device=device)
    with torch.no_grad():
        for param in module.parameters():
            if param.is_floating_point() and param.dtype != dtype:
                param.data = param.data.to(device=device, dtype=dtype)
                if param.grad is not None:
                    param.grad.data = param.grad.data.to(device=device, dtype=dtype)
        for child in module.modules():
            for name, buffer in child._buffers.items():
                if buffer is None:
                    continue
                if buffer.is_floating_point() and buffer.dtype != dtype:
                    child._buffers[name] = buffer.to(device=device, dtype=dtype)
                elif buffer.device != device:
                    child._buffers[name] = buffer.to(device=device)
    return module


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "synchronize"):
            mps.synchronize()
    elif device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and hasattr(xpu, "synchronize"):
            xpu.synchronize()


def _synchronize_each(devices: tuple[torch.device, ...]) -> None:
    seen: set[tuple[str, int | None]] = set()
    for device in devices:
        key = (device.type, device.index)
        if key not in seen:
            _synchronize(device)
            seen.add(key)


def start_timer(*devices: torch.device) -> float:
    """Start timing a stage. The devices finish their queued work first, so the stage is
    not charged for what was launched before it."""
    _synchronize_each(devices)
    return time.perf_counter()


def elapsed_seconds(start: float, *devices: torch.device) -> float:
    """Seconds since ``start_timer`` returned ``start``, once the devices have finished the
    work of the stage."""
    _synchronize_each(devices)
    return time.perf_counter() - start


def release_device_memory(*devices: torch.device) -> None:
    """Collect garbage and return the cached memory of the devices to the system."""
    gc.collect()
    for device in devices:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                mps.empty_cache()
        elif device.type == "xpu":
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and hasattr(xpu, "empty_cache"):
                xpu.empty_cache()
