"""Training objectives: the RF velocity loss and the MeanFlow distillation loss.

The Duration Predictor loss is a Huber loss computed where its metrics are, in
:mod:`irodori_tts.training.step`.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch

from irodori_tts.config import TrainConfig
from irodori_tts.meanflow import (
    adaptive_meanflow_loss,
    compute_teacher_meanflow_target,
    sample_meanflow_interval,
)
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.rf import rf_interpolate, rf_velocity_target


def bf16_autocast(use_bf16: bool):
    """The autocast context of a model forward: BF16 on CUDA, or none (FP32)."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()


def utterance_mean_masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Squared error averaged over the valid frames of each utterance, then over the batch,
    so that every utterance weighs the same whatever its length."""
    diff = (pred - target) ** 2
    diff = diff.mean(dim=-1)
    weight = valid_mask.float()
    per_sample = (diff * weight).sum(dim=-1) / weight.sum(dim=-1).clamp_min(1.0)
    return per_sample.mean()


def compute_meanflow_distillation_loss(
    *,
    model,
    teacher: TextToLatentRFDiT,
    train_cfg: TrainConfig,
    x0: torch.Tensor,
    latent_mask: torch.Tensor,
    batch: dict,
    use_bf16: bool,
) -> torch.Tensor:
    """MeanFlow distillation loss of one batch.

    Draws an interval ``r <= t`` per row and the noise, lets the frozen ``teacher`` roll
    out the guided mean velocity over the interval (rows with ``r == t`` use the RF
    velocity target instead), and regresses the student ``model`` on it.

    ``batch`` is the collated batch with its ``*_drop`` row masks, on the device of ``x0``.
    The teacher may live on another device; it always runs in FP32, and both models see the
    same encoded conditions (the student's condition encoders are frozen copies).
    """
    batch_size = x0.shape[0]
    r, t, delta_t, anchor_mask = sample_meanflow_interval(
        batch_size=batch_size,
        device=x0.device,
        logit_mean=train_cfg.meanflow_time_logit_mean,
        logit_std=train_cfg.meanflow_time_logit_std,
        anchor_prob=train_cfg.meanflow_anchor_prob,
    )
    noise = torch.randn_like(x0)
    x_t = rf_interpolate(x0, noise, t)
    teacher_device = next(teacher.parameters()).device
    cross_device_teacher = teacher_device != x0.device

    def to_teacher(value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        return value.to(device=teacher_device, non_blocking=not cross_device_teacher)

    with torch.no_grad(), torch.autocast(device_type=teacher_device.type, enabled=False):
        teacher_batch = {k: to_teacher(v) for k, v in batch.items()}
        base_conditions = teacher.encode_conditions(teacher_batch).drop_rows(teacher_batch)
        formula = rf_velocity_target(x0, noise).float()
        target = formula.clone()
        non_anchor_index = torch.nonzero(~anchor_mask, as_tuple=False).squeeze(-1)
        if non_anchor_index.numel() > 0:
            teacher_index = non_anchor_index.to(device=teacher_device)
            untagged_tokens = None
            if train_cfg.meanflow_needs_untagged_text:
                if "untagged_ids" in teacher_batch:
                    untagged_tokens = (
                        teacher_batch["untagged_ids"].index_select(0, teacher_index),
                        teacher_batch["untagged_mask"].index_select(0, teacher_index),
                    )
                elif train_cfg.meanflow_cfg_tag_scale != train_cfg.meanflow_cfg_text_scale:
                    raise ValueError(
                        "A separate MeanFlow tag scale needs untagged_ids; build the batch "
                        "with TTSCollator(include_untagged_text=True)."
                    )
                # Otherwise (only the tag interval differs) the teacher lets tags follow text.
            rollout_target = compute_teacher_meanflow_target(
                teacher=teacher,
                x_t=to_teacher(x_t.index_select(0, non_anchor_index)),
                t=to_teacher(t.index_select(0, non_anchor_index)),
                r=to_teacher(r.index_select(0, non_anchor_index)),
                conditions=base_conditions.index(teacher_index),
                latent_mask=to_teacher(latent_mask.index_select(0, non_anchor_index)),
                teacher_steps=train_cfg.teacher_steps,
                guidance=train_cfg.meanflow_guidance,
                untagged_tokens=untagged_tokens,
                sample_chunk_size=train_cfg.meanflow_teacher_chunk_size,
                branch_batch_size=train_cfg.meanflow_teacher_branch_batch_size,
                fuse_base_branch=train_cfg.meanflow_teacher_fuse_base_branch,
            )
            target.index_copy_(
                0,
                non_anchor_index,
                rollout_target.to(
                    device=x0.device,
                    non_blocking=not cross_device_teacher,
                ),
            )
        target = target * latent_mask[:, :, None].float()
        student_conditions = base_conditions.to(x0.device, non_blocking=not cross_device_teacher)

    with bf16_autocast(use_bf16):
        pred = model(
            x_t=x_t,
            t=t,
            delta_t=delta_t,
            latent_mask=latent_mask,
            conditions=student_conditions,
        )
    if not isinstance(pred, torch.Tensor):
        raise RuntimeError("MeanFlow student forward must return one velocity tensor.")
    return adaptive_meanflow_loss(
        pred,
        target,
        latent_mask,
        power=train_cfg.meanflow_adaptive_weight_power,
        eps=train_cfg.meanflow_adaptive_weight_eps,
    )
