"""The validation pass: the training objective on the held-out split, without gradients."""

from __future__ import annotations

import torch
import torch.distributed as dist

from irodori_tts.training.duration_metrics import (
    DURATION_CONDITION_GROUP_TOTAL_SIZE,
    DURATION_LENGTH_BUCKET_TOTAL_SIZE,
    duration_condition_group_metrics,
    duration_length_bucket_metrics,
)
from irodori_tts.training.step import StepContext, training_step


def run_validation(
    model: torch.nn.Module,
    loader,
    ctx: StepContext,
    *,
    distributed: bool,
) -> dict[str, float]:
    """Average the losses of :func:`training_step` over ``loader`` (and over the ranks).

    Returns ``loss``, ``rf_loss``, ``duration_loss``, ``duration_mae_frames``,
    ``target_frames_mean`` and ``num_samples``, plus the length-bucket metrics when the
    Duration Predictor is evaluated and the condition-group metrics in ``duration_only``
    mode. Batch means are weighted by batch size.

    The pass draws timesteps, noise and condition dropout from the same global generator
    as training, so it advances the random stream of the run. The model is returned to
    training mode if it was in it.
    """
    was_training = model.training
    model.eval()
    if ctx.teacher is not None:
        ctx.teacher.eval()
    condition_offset = 6
    length_bucket_offset = condition_offset + DURATION_CONDITION_GROUP_TOTAL_SIZE
    # Scalar sums, then the condition-group sums, then the length-bucket sums: one tensor,
    # so that a single all_reduce sums everything over the ranks.
    totals = torch.zeros(
        length_bucket_offset + DURATION_LENGTH_BUCKET_TOTAL_SIZE,
        device=ctx.device,
        dtype=torch.float64,
    )

    with torch.no_grad():
        for batch in loader:
            out = training_step(model, batch, ctx, validation=True)
            weight = float(out.batch["num_frames"].shape[0])
            totals[0] += out.loss.detach().double() * weight
            totals[1] += out.rf_loss.detach().double() * weight
            totals[2] += out.duration_loss.detach().double() * weight
            totals[3] += out.duration_mae_frames.detach().double() * weight
            # Frames the batch asks for: whole clips for the Duration Predictor, the
            # generated window otherwise.
            totals[4] += (
                out.batch["num_frames"].sum()
                if ctx.duration_only
                else out.batch["latent_mask"].sum()
            )
            totals[5] += weight
            totals[condition_offset:length_bucket_offset] += out.duration_group_totals
            totals[length_bucket_offset:] += out.duration_length_totals

    if distributed:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    denom = max(float(totals[5].item()), 1.0)
    metrics = {
        "loss": float(totals[0].item() / denom),
        "rf_loss": float(totals[1].item() / denom),
        "duration_loss": float(totals[2].item() / denom),
        "duration_mae_frames": float(totals[3].item() / denom),
        "target_frames_mean": float(totals[4].item() / denom),
        "num_samples": float(totals[5].item()),
    }
    if ctx.duration_only:
        metrics.update(
            duration_condition_group_metrics(totals[condition_offset:length_bucket_offset])
        )
    if ctx.predicts_duration:
        metrics.update(duration_length_bucket_metrics(totals[length_bucket_offset:]))
    if was_training:
        model.train()
    return metrics
