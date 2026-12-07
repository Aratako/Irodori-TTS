"""Checkpoint files of a training run: what is saved, under which name, and what is kept.

A run saves one of three forms, chosen by the config:

- full training: one ``.pt`` file with model, optimizer and scheduler state;
- LoRA: an adapter directory (PEFT files, config, trainer state);
- Speaker Inversion: the learned embedding alone, as ``.speaker.safetensors``.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from irodori_tts.config import ModelConfig, TrainConfig, dump_configs
from irodori_tts.lora import (
    LORA_METADATA_NAME,
    LORA_TRAINER_STATE_NAME,
    train_config_uses_lora,
)
from irodori_tts.speaker_inversion import (
    SPEAKER_INVERSION_SAFETENSORS_SUFFIX,
    save_speaker_inversion_checkpoint,
)

CHECKPOINT_STEP_RE = re.compile(
    rf"^checkpoint_(\d+)(?:\.pt|{re.escape(SPEAKER_INVERSION_SAFETENSORS_SUFFIX)})?$"
)
CHECKPOINT_BEST_VAL_LOSS_RE = re.compile(
    rf"^checkpoint_best_val_loss_(\d+)_(-?\d+(?:\.\d+)?)"
    rf"(?:\.pt|{re.escape(SPEAKER_INVERSION_SAFETENSORS_SUFFIX)})?$"
)
DATALOADER_STATE_KEY = "dataloader_state"
RUNTIME_STATE_KEY = "runtime_state"


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    *,
    base_init: dict | None = None,
    dataloader_state: dict | None = None,
    runtime_state: dict | None = None,
) -> None:
    """Write a checkpoint in the form the config asks for (see the module docstring).

    ``base_init`` records the base checkpoint of a LoRA run, ``dataloader_state`` and
    ``runtime_state`` the position in the data for ``--resume``. A Speaker Inversion
    checkpoint holds the embedding only and cannot be resumed.
    """
    path = Path(path)
    if train_cfg.speaker_inversion_enabled:
        save_speaker_inversion_checkpoint(path, model=model)
        return

    if train_config_uses_lora(train_cfg):
        if path.exists():
            _safe_unlink(path)
        path.mkdir(parents=True, exist_ok=True)
        if not hasattr(model, "save_pretrained"):
            raise RuntimeError(
                "LoRA checkpoint saving requires a PEFT model with save_pretrained()."
            )
        model.save_pretrained(path)
        dump_configs(path / "config.json", model_cfg, train_cfg)
        (path / LORA_METADATA_NAME).write_text(
            json.dumps({"base_init": base_init}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        torch.save(
            {
                "step": step,
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "model_config": asdict(model_cfg),
                "train_config": asdict(train_cfg),
                "base_init": base_init,
                DATALOADER_STATE_KEY: dataloader_state,
                RUNTIME_STATE_KEY: runtime_state,
            },
            path / LORA_TRAINER_STATE_NAME,
        )
        return

    text_encoder_config = None
    pretrained_backbone = getattr(model, "pretrained_text_backbone", None)
    if pretrained_backbone is not None:
        raw_config = getattr(pretrained_backbone, "config_dict", None)
        if isinstance(raw_config, dict):
            text_encoder_config = dict(raw_config)

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "model_config": asdict(model_cfg),
            "train_config": asdict(train_cfg),
            "text_encoder_config": text_encoder_config,
            DATALOADER_STATE_KEY: dataloader_state,
            RUNTIME_STATE_KEY: runtime_state,
        },
        path,
    )


def runtime_state_for_checkpoint(
    *, epoch: int, sampler_epoch: int, epoch_step: int, cumulative_target_frames=None
) -> dict[str, int]:
    """Loop counters stored next to the dataloader state: the number of epochs the loop
    has started (``epoch``), the sampler epoch to restore (``sampler_epoch``: the one in
    progress) and the batches of it already trained (``epoch_step``).
    ``cumulative_target_frames`` is this rank's count; the stored value is the sum over
    ranks."""
    result = {
        "epoch": int(epoch),
        "sampler_epoch": int(sampler_epoch),
        "epoch_step": int(epoch_step),
    }
    if cumulative_target_frames is not None:
        total = cumulative_target_frames.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(total)
        result["cumulative_target_frames"] = int(total.item())
    return result


def _safe_unlink(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    except FileNotFoundError:
        return


def list_periodic_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """``(step, path)`` of the periodic checkpoints in ``output_dir``, newest first."""
    checkpoints: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint_*"):
        match = CHECKPOINT_STEP_RE.match(path.name)
        if match is None:
            continue
        checkpoints.append((int(match.group(1)), path))
    checkpoints.sort(key=lambda item: item[0], reverse=True)
    return checkpoints


def enforce_periodic_checkpoint_limit(output_dir: Path, keep_count: int) -> None:
    """Delete all but the newest ``keep_count`` periodic checkpoints (0: keep all)."""
    if keep_count <= 0:
        return
    checkpoints = list_periodic_checkpoints(output_dir)
    for _, stale_path in checkpoints[keep_count:]:
        _safe_unlink(stale_path)


def list_best_val_loss_checkpoints(output_dir: Path) -> list[tuple[float, int, Path]]:
    """``(validation loss, step, path)`` of the best checkpoints in ``output_dir``, best
    first, read from the file names."""
    checkpoints: list[tuple[float, int, Path]] = []
    for path in output_dir.glob("checkpoint_best_val_loss_*"):
        match = CHECKPOINT_BEST_VAL_LOSS_RE.match(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        score = float(match.group(2))
        checkpoints.append((score, step, path))
    checkpoints.sort(key=lambda item: (item[0], item[1]))
    return checkpoints


def prune_best_val_loss_checkpoints(
    checkpoints: list[tuple[float, int, Path]],
    keep_best_n: int,
) -> list[tuple[float, int, Path]]:
    """Delete the worst checkpoints beyond ``keep_best_n`` and return the kept ones."""
    if keep_best_n <= 0:
        return checkpoints
    checkpoints = sorted(checkpoints, key=lambda item: (item[0], item[1]))
    while len(checkpoints) > keep_best_n:
        _, _, stale_path = checkpoints.pop()
        _safe_unlink(stale_path)
    return checkpoints


def checkpoint_path(output_dir: Path, name: str, train_cfg: TrainConfig) -> Path:
    """``output_dir/checkpoint_<name>`` in the form the run saves: a Speaker Inversion
    embedding file, a LoRA adapter directory, or a ``.pt`` training checkpoint."""
    if train_cfg.speaker_inversion_enabled:
        suffix = SPEAKER_INVERSION_SAFETENSORS_SUFFIX
    elif train_config_uses_lora(train_cfg):
        suffix = ""
    else:
        suffix = ".pt"
    return output_dir / f"checkpoint_{name}{suffix}"


def periodic_checkpoint_path(output_dir: Path, step: int, train_cfg: TrainConfig) -> Path:
    """Path of the checkpoint saved every ``save_every`` steps."""
    return checkpoint_path(output_dir, f"{step:07d}", train_cfg)


def best_checkpoint_path(
    output_dir: Path, *, step: int, val_loss: float, train_cfg: TrainConfig
) -> Path:
    """Path of a best-validation-loss checkpoint; the name carries step and loss."""
    return checkpoint_path(output_dir, f"best_val_loss_{step:07d}_{val_loss:.6f}", train_cfg)


def final_checkpoint_path(output_dir: Path, train_cfg: TrainConfig) -> Path:
    """Path of the checkpoint saved when training ends."""
    return checkpoint_path(output_dir, "final", train_cfg)


class CheckpointRetention:
    """Which checkpoints of a run are kept (``checkpoint_best_n``).

    With validation: the latest periodic checkpoint plus the N with the lowest validation
    loss. Without: the latest N+1 periodic checkpoints. ``checkpoint_best_n=0`` keeps every
    periodic checkpoint and saves no best checkpoint. The final checkpoint is never pruned.
    """

    def __init__(
        self,
        output_dir: Path,
        train_cfg: TrainConfig,
        *,
        has_validation: bool,
        is_main_process: bool,
    ) -> None:
        self.output_dir = output_dir
        self.train_cfg = train_cfg
        self.best_n = int(train_cfg.checkpoint_best_n)
        self.enabled = self.best_n > 0
        self.periodic_keep = 0
        if self.enabled:
            self.periodic_keep = 1 if has_validation else self.best_n + 1
        # (validation loss, step, path) of the best checkpoints on disk, best first.
        self.best: list[tuple[float, int, Path]] = []
        if not is_main_process:
            return
        if self.enabled and has_validation:
            # Best checkpoints of an earlier run in the same directory keep competing.
            self.best = prune_best_val_loss_checkpoints(
                list_best_val_loss_checkpoints(output_dir), self.best_n
            )
            print(f"Checkpoint retention: latest=1 + best_val_loss={self.best_n}.")
        elif self.enabled:
            print(
                f"Checkpoint retention: validation disabled, keep latest {self.periodic_keep} periodic checkpoints."
            )

    def prune_periodic(self) -> None:
        """Delete the periodic checkpoints beyond the newest ``periodic_keep``."""
        enforce_periodic_checkpoint_limit(self.output_dir, self.periodic_keep)

    def save_if_best(
        self, *, val_loss: float, step: int, save: Callable[[Path], None]
    ) -> Path | None:
        """Save a checkpoint through ``save(path)`` if ``val_loss`` ranks among the best N,
        and delete the one it displaces. Returns the saved path, or None."""
        if not self.enabled:
            return None

        checkpoints = sorted(self.best, key=lambda item: (item[0], item[1]))
        if len(checkpoints) >= self.best_n:
            worst_score = checkpoints[-1][0]
            if val_loss >= worst_score:
                self.best = checkpoints
                return None

        # A checkpoint already saved for this step is replaced, not ranked against itself.
        kept: list[tuple[float, int, Path]] = []
        for score, saved_step, path in checkpoints:
            if saved_step == step:
                _safe_unlink(path)
                continue
            kept.append((score, saved_step, path))

        path = best_checkpoint_path(
            self.output_dir, step=step, val_loss=val_loss, train_cfg=self.train_cfg
        )
        save(path)
        kept.append((float(val_loss), int(step), path))
        self.best = prune_best_val_loss_checkpoints(kept, self.best_n)
        return path
