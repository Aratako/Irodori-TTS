"""Duration Predictor metrics: error by clip length and loss by available conditions.

Each ``*_totals`` function returns a flat float64 tensor of per-group sums that can be
added across micro-batches and ranks; the matching ``*_metrics`` function turns the summed
tensor into named values.
"""

from __future__ import annotations

import torch

# Every combination of the three conditions a row can have; a row counts in each group it
# belongs to. Three sums per group: loss, absolute frame error, rows.

DURATION_CONDITION_GROUPS = (
    "speaker",
    "no_speaker",
    "voice",
    "no_voice",
    "style",
    "no_style",
    "voice_style",
    "voice_no_style",
    "no_voice_style",
    "no_voice_no_style",
    "speaker_voice_style",
    "speaker_voice_no_style",
    "speaker_no_voice_style",
    "speaker_no_voice_no_style",
    "no_speaker_voice_style",
    "no_speaker_voice_no_style",
    "no_speaker_no_voice_style",
    "no_speaker_no_voice_no_style",
)
DURATION_CONDITION_GROUP_TOTAL_SIZE = len(DURATION_CONDITION_GROUPS) * 3
# (name, first frame count, last frame count) by target length. Three sums per bucket:
# absolute error, signed error, rows.
DURATION_LENGTH_BUCKETS = (
    ("frames_1_100", 1, 100),
    ("frames_101_200", 101, 200),
    ("frames_201_400", 201, 400),
    ("frames_401_750", 401, 750),
    ("frames_751_1500", 751, 1500),
    ("frames_1501_3000", 1501, 3000),
    ("frames_3001_plus", 3001, float("inf")),
)
DURATION_LENGTH_BUCKET_TOTAL_SIZE = len(DURATION_LENGTH_BUCKETS) * 3


def duration_condition_group_totals(
    *,
    duration_loss_per_sample: torch.Tensor,
    pred_frames: torch.Tensor,
    target_frames: torch.Tensor,
    has_speaker: torch.Tensor,
    has_voice: torch.Tensor,
    has_style: torch.Tensor,
) -> torch.Tensor:
    """Loss, absolute frame error and row count of one batch per condition group."""
    totals = torch.zeros(
        DURATION_CONDITION_GROUP_TOTAL_SIZE,
        device=duration_loss_per_sample.device,
        dtype=torch.float64,
    )
    device = duration_loss_per_sample.device
    mae_per_sample = (pred_frames.float() - target_frames.float()).abs()

    group_masks: dict[str, torch.Tensor] = {}
    for name, mask in (("speaker", has_speaker), ("voice", has_voice), ("style", has_style)):
        mask = mask.to(device=device, dtype=torch.bool)
        group_masks[name] = mask
        group_masks["no_" + name] = ~mask
    for voice in ("voice", "no_voice"):
        for style in ("style", "no_style"):
            name = voice + "_" + style
            group_masks[name] = group_masks[voice] & group_masks[style]
            for speaker in ("speaker", "no_speaker"):
                group_masks[speaker + "_" + name] = group_masks[speaker] & group_masks[name]

    for group_index, group_name in enumerate(DURATION_CONDITION_GROUPS):
        mask = group_masks[group_name]
        if not mask.any():
            continue
        offset = group_index * 3
        totals[offset] = duration_loss_per_sample[mask].detach().double().sum()
        totals[offset + 1] = mae_per_sample[mask].detach().double().sum()
        totals[offset + 2] = mask.sum().double()
    return totals


def duration_condition_group_metrics(totals: torch.Tensor) -> dict[str, float]:
    """``duration_loss_<group>``, ``duration_mae_frames_<group>`` and
    ``duration_samples_<group>`` from summed :func:`duration_condition_group_totals`."""
    metrics: dict[str, float] = {}
    for group_index, group_name in enumerate(DURATION_CONDITION_GROUPS):
        offset = group_index * 3
        count = max(float(totals[offset + 2].item()), 0.0)
        metrics[f"duration_loss_{group_name}"] = (
            float(totals[offset].item() / count) if count > 0.0 else 0.0
        )
        metrics[f"duration_mae_frames_{group_name}"] = (
            float(totals[offset + 1].item() / count) if count > 0.0 else 0.0
        )
        metrics[f"duration_samples_{group_name}"] = count
    return metrics


def duration_length_bucket_totals(
    *,
    pred_frames: torch.Tensor,
    target_frames: torch.Tensor,
) -> torch.Tensor:
    """Absolute error, signed error and row count of one batch per target-length bucket."""
    totals = torch.zeros(
        DURATION_LENGTH_BUCKET_TOTAL_SIZE,
        device=pred_frames.device,
        dtype=torch.float64,
    )
    target = target_frames.float()
    error = pred_frames.float() - target
    for bucket_index, (_, lower, upper) in enumerate(DURATION_LENGTH_BUCKETS):
        mask = (target >= float(lower)) & (target <= float(upper))
        if not mask.any():
            continue
        offset = bucket_index * 3
        totals[offset] = error[mask].abs().detach().double().sum()
        totals[offset + 1] = error[mask].detach().double().sum()
        totals[offset + 2] = mask.sum().double()
    return totals


def duration_length_bucket_metrics(totals: torch.Tensor) -> dict[str, float]:
    """Mean absolute error, bias and row count per bucket, and over all rows
    (``duration_mae_frames``, ``duration_bias_frames``), from summed
    :func:`duration_length_bucket_totals`."""
    metrics: dict[str, float] = {}
    total_absolute_error = 0.0
    total_error = 0.0
    total_count = 0.0
    for bucket_index, (bucket_name, _, _) in enumerate(DURATION_LENGTH_BUCKETS):
        offset = bucket_index * 3
        count = max(float(totals[offset + 2].item()), 0.0)
        error_sum = float(totals[offset + 1].item())
        metrics[f"duration_mae_{bucket_name}"] = (
            float(totals[offset].item() / count) if count > 0.0 else 0.0
        )
        metrics[f"duration_bias_{bucket_name}"] = error_sum / count if count > 0.0 else 0.0
        metrics[f"duration_samples_{bucket_name}"] = count
        total_absolute_error += float(totals[offset].item())
        total_error += error_sum
        total_count += count
    metrics["duration_mae_frames"] = (
        total_absolute_error / total_count if total_count > 0.0 else 0.0
    )
    metrics["duration_bias_frames"] = total_error / total_count if total_count > 0.0 else 0.0
    return metrics


def duration_length_bucket_wandb_metrics(
    prefix: str,
    metrics: dict[str, float],
) -> dict[str, float]:
    """The length-bucket metrics under ``<prefix>/`` for Weights & Biases."""
    out = {f"{prefix}/duration_bias_frames": metrics["duration_bias_frames"]}
    for bucket_name, _, _ in DURATION_LENGTH_BUCKETS:
        for metric_name in (
            f"duration_mae_{bucket_name}",
            f"duration_bias_{bucket_name}",
            f"duration_samples_{bucket_name}",
        ):
            out[f"{prefix}/{metric_name}"] = metrics[metric_name]
    return out


def duration_condition_group_log_suffix(metrics: dict[str, float]) -> str:
    """The log-line part with loss, error and rows of every group that has rows."""
    groups = [("sp", "speaker"), ("no_sp", "no_speaker")]
    groups.extend((name, name) for name in DURATION_CONDITION_GROUPS[2:])
    chunks: list[str] = []
    for label, group in groups:
        count = metrics.get(f"duration_samples_{group}", 0.0)
        if count <= 0.0:
            continue
        chunks.append(
            "{}={:.6f} mae_{}={:.2f} n_{}={:.0f}".format(
                f"dur_{label}",
                metrics[f"duration_loss_{group}"],
                label,
                metrics[f"duration_mae_frames_{group}"],
                label,
                count,
            )
        )
    return " ".join(chunks)


def duration_condition_group_wandb_metrics(
    prefix: str,
    metrics: dict[str, float],
) -> dict[str, float]:
    """The condition-group metrics under ``<prefix>/`` for Weights & Biases."""
    out: dict[str, float] = {}
    for group_name in DURATION_CONDITION_GROUPS:
        for metric_name in (
            f"duration_loss_{group_name}",
            f"duration_mae_frames_{group_name}",
            f"duration_samples_{group_name}",
        ):
            out[f"{prefix}/{metric_name}"] = metrics[metric_name]
    return out
