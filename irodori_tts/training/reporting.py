"""What a run reports: progress-bar values, log lines and Weights & Biases metrics of a
training step and of a validation pass, and the statistics of the sampled windows.

The Duration Predictor columns appear when the step evaluates the predictor
(``StepContext.predicts_duration``), the per-condition groups in ``duration_only`` mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from irodori_tts.codec import FRAMES_PER_SECOND
from irodori_tts.training.duration_metrics import (
    duration_condition_group_log_suffix,
    duration_condition_group_wandb_metrics,
    duration_length_bucket_wandb_metrics,
)
from irodori_tts.training.step import StepContext

# Entries of :func:`window_sampling_totals`.
WINDOW_SAMPLING_TOTAL_SIZE = 6


@dataclass
class StepReport:
    """Values of one logged optimizer step, already averaged over the accumulated
    micro-batches and over the ranks."""

    step: int
    loss: float
    rf_loss: float
    duration_loss: float
    duration_mae_frames: float
    lr: float
    # Learning rate of the pretrained text backbones when they have their own group.
    pretrained_lr: float | None
    # Empty unless the Duration Predictor is evaluated / the mode is ``duration_only``.
    duration_length_metrics: dict[str, float] = field(default_factory=dict)
    duration_group_metrics: dict[str, float] = field(default_factory=dict)


def progress_bar_metrics(report: StepReport, ctx: StepContext) -> dict[str, float]:
    """The values shown next to the progress bar."""
    metrics: dict[str, float] = {
        "loss": report.loss,
        "rf": report.rf_loss,
        "lr": report.lr,
    }
    if report.pretrained_lr is not None:
        metrics["text_lr"] = report.pretrained_lr
    if ctx.predicts_duration:
        metrics["dur"] = report.duration_loss
        metrics["dur_mae"] = report.duration_mae_frames
        metrics["dur_bias"] = report.duration_length_metrics["duration_bias_frames"]
        if ctx.duration_only:
            metrics["dur_sp"] = report.duration_group_metrics["duration_loss_speaker"]
            metrics["dur_no_sp"] = report.duration_group_metrics["duration_loss_no_speaker"]
    return metrics


def train_log_line(report: StepReport, ctx: StepContext) -> str:
    """The ``step=...`` line of a training step."""
    if not ctx.predicts_duration:
        return (
            f"step={report.step} loss={report.loss:.6f} rf={report.rf_loss:.6f} lr={report.lr:.3e}"
        )
    message = (
        f"step={report.step} loss={report.loss:.6f} rf={report.rf_loss:.6f} "
        f"dur={report.duration_loss:.6f} "
        f"dur_mae={report.duration_mae_frames:.2f} "
        f"dur_bias={report.duration_length_metrics['duration_bias_frames']:.2f}"
    )
    if ctx.duration_only:
        group_suffix = duration_condition_group_log_suffix(report.duration_group_metrics)
        if group_suffix:
            message += f" {group_suffix}"
    return f"{message} lr={report.lr:.3e}"


def train_wandb_metrics(
    report: StepReport, sampling_metrics: dict[str, float], ctx: StepContext
) -> dict[str, float]:
    """The ``train/*`` metrics of a step, with the conditioning and window statistics."""
    metrics = {
        **sampling_metrics,
        "train/loss": report.loss,
        "train/rf_loss": report.rf_loss,
        "train/lr": report.lr,
    }
    if report.pretrained_lr is not None:
        metrics["train/pretrained_text_encoder_lr"] = report.pretrained_lr
    if ctx.predicts_duration:
        metrics["train/duration_loss"] = report.duration_loss
        metrics["train/duration_mae_frames"] = report.duration_mae_frames
        metrics.update(
            duration_length_bucket_wandb_metrics("train", report.duration_length_metrics)
        )
        if ctx.duration_only:
            metrics.update(
                duration_condition_group_wandb_metrics("train", report.duration_group_metrics)
            )
    return metrics


def validation_log_line(label: str, step: int, metrics: dict[str, float], ctx: StepContext) -> str:
    """The line of a validation pass; ``label`` is ``valid step`` or ``valid final step``.
    ``metrics`` is the result of ``run_validation``."""
    if not ctx.predicts_duration:
        return ("{}={} loss={:.6f} rf={:.6f} (samples={:.0f})").format(
            label,
            step,
            metrics["loss"],
            metrics["rf_loss"],
            metrics["num_samples"],
        )
    message = ("{}={} loss={:.6f} rf={:.6f} dur={:.6f} dur_mae={:.2f} dur_bias={:.2f}").format(
        label,
        step,
        metrics["loss"],
        metrics["rf_loss"],
        metrics["duration_loss"],
        metrics["duration_mae_frames"],
        metrics["duration_bias_frames"],
    )
    if ctx.duration_only:
        group_suffix = duration_condition_group_log_suffix(metrics)
        if group_suffix:
            message += f" {group_suffix}"
    return "{} (samples={:.0f})".format(message, metrics["num_samples"])


def validation_wandb_metrics(metrics: dict[str, float], ctx: StepContext) -> dict[str, float]:
    """The ``valid/*`` metrics of a validation pass."""
    out = {
        "valid/loss": metrics["loss"],
        "valid/rf_loss": metrics["rf_loss"],
    }
    if ctx.predicts_duration:
        out["valid/duration_loss"] = metrics["duration_loss"]
        out["valid/duration_mae_frames"] = metrics["duration_mae_frames"]
        out.update(duration_length_bucket_wandb_metrics("valid", metrics))
        if ctx.duration_only:
            out.update(duration_condition_group_wandb_metrics("valid", metrics))
    return out


def window_sampling_totals(batch: dict) -> torch.Tensor:
    """Sums over the rows of one batch that describe the sampled training windows: clip
    frames, target frames, history (prefix) frames, rows with history, rows that generate
    the whole clip, rows."""
    target_lengths = batch["latent_mask"].sum(1)
    prefix_lengths = batch["prefix_mask"].sum(1)
    return torch.stack(
        (
            batch["num_frames"].sum(),
            target_lengths.sum(),
            prefix_lengths.sum(),
            (prefix_lengths > 0).sum(),
            ((batch["target_start"] == 0) & (target_lengths == batch["num_frames"])).sum(),
            target_lengths.new_tensor(target_lengths.numel()),
        )
    ).to(torch.float64)


def window_sampling_metrics(
    totals: torch.Tensor, cumulative_target_frames: torch.Tensor
) -> dict[str, float]:
    """``sampling/*`` metrics from summed :func:`window_sampling_totals` and the target
    frames trained on since the start of the run."""
    samples = max(1, float(totals[5]))
    return {
        "sampling/clip_seconds": float(totals[0]) / samples / FRAMES_PER_SECOND,
        "sampling/target_seconds": float(totals[1]) / samples / FRAMES_PER_SECOND,
        "sampling/prefix_seconds": float(totals[2]) / samples / FRAMES_PER_SECOND,
        "sampling/with_history": float(totals[3]) / samples,
        "sampling/full_generation": float(totals[4]) / samples,
        "sampling/cumulative_target_seconds": float(cumulative_target_frames) / FRAMES_PER_SECOND,
    }
