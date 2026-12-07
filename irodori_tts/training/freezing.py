"""Which parameters each train mode updates.

- ``rf``: everything (LoRA restricts this itself when it wraps the model);
- ``rf`` with Speaker Inversion: the learned speaker embedding only;
- ``duration_only``: the Duration Predictor only;
- ``meanflow_distill``: the DiT only; the condition encoders stay those of the teacher.

:func:`apply_train_mode_freeze` is the one place that applies this to a model.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from irodori_tts.config import TrainConfig

# Top-level modules of the DiT: what MeanFlow distillation trains.
MEANFLOW_TRAINABLE_PREFIXES = (
    "cond_module.",
    "delta_cond_module.",
    "in_proj.",
    "blocks.",
    "out_norm.",
    "out_proj.",
)


class FreezeCounts(NamedTuple):
    """Number of parameters (elements) left trainable and frozen."""

    trainable: int
    frozen: int


def _canonical_parameter_key(key: str) -> str:
    """Parameter name without the prefix PEFT adds when it wraps the model."""
    prefix = "base_model.model."
    if key.startswith(prefix):
        return key[len(prefix) :]
    return key


def _train_only(model: torch.nn.Module, prefixes: tuple[str, ...]) -> FreezeCounts:
    trainable = 0
    frozen = 0
    for name, parameter in model.named_parameters():
        should_train = _canonical_parameter_key(name).startswith(prefixes)
        parameter.requires_grad_(should_train)
        if should_train:
            trainable += parameter.numel()
        else:
            frozen += parameter.numel()
    return FreezeCounts(trainable, frozen)


def freeze_for_meanflow(model: torch.nn.Module) -> FreezeCounts:
    """Freeze non-DiT modules; MeanFlow updates the complete student DiT only."""
    return _train_only(model, MEANFLOW_TRAINABLE_PREFIXES)


def freeze_for_duration_only(model: torch.nn.Module) -> FreezeCounts:
    """Leave only the Duration Predictor trainable."""
    return _train_only(model, ("duration_predictor.",))


def freeze_for_speaker_inversion(model: torch.nn.Module) -> FreezeCounts:
    """Leave only the learned Speaker Inversion embedding trainable."""
    return _train_only(model, ("speaker_inversion.",))


def apply_train_mode_freeze(model: torch.nn.Module, train_cfg: TrainConfig) -> FreezeCounts | None:
    """Freeze what the train mode does not update and tell the model which mode it is in.

    Outside plain RF training, ``TextToLatentRFDiT.train()`` keeps every top-level module
    without trainable parameters in eval mode, so that dropout does not perturb frozen
    parts. The mode is passed on here and nowhere else, and the model acts on it at the next
    ``model.train()``. A Speaker Inversion run stays in the ``rf`` mode: its frozen modules
    keep their training-mode dropout.

    Returns the parameter counts, or None when the mode freezes nothing.
    """
    # A PEFT wrapper forwards the call to the model it wraps.
    model.set_train_mode(train_cfg.train_mode)
    if train_cfg.train_mode == "meanflow_distill":
        counts = freeze_for_meanflow(model)
        if counts.trainable == 0:
            raise RuntimeError("No student DiT parameters were found for MeanFlow training.")
        return counts
    if train_cfg.train_mode == "duration_only":
        counts = freeze_for_duration_only(model)
        if counts.trainable == 0:
            raise RuntimeError(
                "No duration predictor parameters were found for duration_only mode."
            )
        return counts
    if train_cfg.speaker_inversion_enabled:
        counts = freeze_for_speaker_inversion(model)
        if counts.trainable == 0:
            raise RuntimeError("No Speaker Inversion parameters were found.")
        return counts
    return None
