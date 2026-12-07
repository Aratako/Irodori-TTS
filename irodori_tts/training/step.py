"""The forward pass and loss of one batch, shared by training and validation.

:func:`training_step` covers the three objectives:

- ``rf``: velocity regression at a sampled timestep, jointly with the Duration Predictor
  loss when the model has one (LoRA, Speaker Inversion);
- ``duration_only``: the Duration Predictor loss alone, no latents involved;
- ``meanflow_distill``: mean-velocity regression on a frozen teacher's rollout.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from irodori_tts.config import TrainConfig
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.rf import (
    rf_interpolate,
    rf_velocity_target,
    sample_stratified_logit_normal_t,
)
from irodori_tts.training.condition_dropout import (
    draw_condition_dropout,
    duration_condition_presence,
)
from irodori_tts.training.duration_metrics import (
    DURATION_CONDITION_GROUP_TOTAL_SIZE,
    DURATION_LENGTH_BUCKET_TOTAL_SIZE,
    duration_condition_group_totals,
    duration_length_bucket_totals,
)
from irodori_tts.training.losses import (
    bf16_autocast,
    compute_meanflow_distillation_loss,
    utterance_mean_masked_mse,
)


@dataclass(frozen=True)
class StepContext:
    """What a step needs besides the model and the batch."""

    train_cfg: TrainConfig
    device: torch.device
    use_bf16: bool
    # The model has a Duration Predictor.
    use_duration_predictor: bool
    # Frozen RF teacher; required for MeanFlow distillation.
    teacher: TextToLatentRFDiT | None = None

    @property
    def meanflow(self) -> bool:
        return self.train_cfg.train_mode == "meanflow_distill"

    @property
    def duration_only(self) -> bool:
        return self.train_cfg.train_mode == "duration_only"

    @property
    def predicts_duration(self) -> bool:
        """The step runs the Duration Predictor and reports its loss and metrics.
        MeanFlow distillation never does, even on a model that has a predictor."""
        return self.use_duration_predictor and not self.meanflow


@dataclass
class StepOutput:
    """Losses and metric sums of one batch. Without a Duration Predictor loss the duration
    fields are zero."""

    # The batch on the device, with the ``*_drop`` masks that were drawn for it.
    batch: dict
    # What is optimized: ``rf_loss + duration_loss_weight * duration_loss``, or the
    # duration loss alone in ``duration_only`` mode.
    loss: torch.Tensor
    # Velocity loss (the MeanFlow distillation loss in that mode).
    rf_loss: torch.Tensor
    duration_loss: torch.Tensor
    duration_mae_frames: torch.Tensor
    # See irodori_tts.training.duration_metrics; the group sums are filled in
    # ``duration_only`` mode only.
    duration_length_totals: torch.Tensor
    duration_group_totals: torch.Tensor


def training_step(
    model: torch.nn.Module,
    batch: dict,
    ctx: StepContext,
    *,
    validation: bool = False,
) -> StepOutput:
    """Run one collated batch through the model and compute its loss.

    The caller owns everything around it: gradient mode, ``backward``, ``model.train()`` /
    ``eval()``. ``validation`` only turns off the text and style dropout for the ``rf``
    and ``duration_only`` objectives; identity-source selection and its dropout stay, and
    MeanFlow validation draws the same dropout as training.

    Random draws come from the global generator of the device, always in this order:
    condition dropout (:func:`draw_condition_dropout`); then for ``rf`` the timesteps and
    the noise, for ``meanflow_distill`` the interval and the noise (inside
    :func:`compute_meanflow_distillation_loss`); ``duration_only`` draws nothing more.
    Seeded runs reproduce only as long as this order and the number of draws are kept.
    """
    train_cfg = ctx.train_cfg
    device = ctx.device
    batch = draw_condition_dropout(
        batch,
        device,
        train_cfg,
        include_duration=ctx.predicts_duration,
        drop_text_style=ctx.meanflow or not validation,
    )
    num_frames = batch["num_frames"]

    rf_loss = torch.zeros((), device=device, dtype=torch.float32)
    duration_pred = None
    if ctx.meanflow:
        if ctx.teacher is None:
            raise RuntimeError("MeanFlow distillation requires a teacher model.")
        rf_loss = compute_meanflow_distillation_loss(
            model=model,
            teacher=ctx.teacher,
            train_cfg=train_cfg,
            x0=batch["latent"],
            latent_mask=batch["latent_mask"],
            batch=batch,
            use_bf16=ctx.use_bf16,
        )
    elif ctx.duration_only:
        with bf16_autocast(ctx.use_bf16):
            duration_pred = model(batch=batch, duration_only=True)
    else:
        x0 = batch["latent"]
        latent_mask = batch["latent_mask"]
        t = sample_stratified_logit_normal_t(
            batch_size=num_frames.shape[0],
            device=device,
            mean=train_cfg.timestep_logit_mean,
            std=train_cfg.timestep_logit_std,
            t_min=train_cfg.timestep_min,
            t_max=train_cfg.timestep_max,
        )
        noise = torch.randn_like(x0)
        x_t = rf_interpolate(x0, noise, t)
        v_target = rf_velocity_target(x0, noise)
        with bf16_autocast(ctx.use_bf16):
            if ctx.use_duration_predictor:
                v_pred, duration_pred = model(
                    batch=batch,
                    x_t=x_t,
                    t=t,
                    latent_mask=latent_mask,
                    return_duration=True,
                )
            else:
                v_pred = model(batch=batch, x_t=x_t, t=t, latent_mask=latent_mask)
        rf_loss = utterance_mean_masked_mse(
            v_pred.float(), v_target.float(), valid_mask=latent_mask
        )

    duration_loss = torch.zeros((), device=device, dtype=torch.float32)
    duration_mae_frames = torch.zeros((), device=device, dtype=torch.float32)
    duration_group_totals = torch.zeros(
        DURATION_CONDITION_GROUP_TOTAL_SIZE,
        device=device,
        dtype=torch.float64,
    )
    duration_length_totals = torch.zeros(
        DURATION_LENGTH_BUCKET_TOTAL_SIZE,
        device=device,
        dtype=torch.float64,
    )
    if ctx.predicts_duration:
        # The predictor works on log1p(frames); errors are reported in frames.
        duration_target = torch.log1p(num_frames.float())
        duration_loss_per_sample = F.huber_loss(
            duration_pred.float(),
            duration_target,
            delta=float(train_cfg.duration_huber_delta),
            reduction="none",
        )
        duration_loss = duration_loss_per_sample.mean()
        pred_frames = torch.expm1(duration_pred.float()).clamp_min(0.0)
        duration_mae_frames = (pred_frames - num_frames.float()).abs().mean()
        duration_length_totals = duration_length_bucket_totals(
            pred_frames=pred_frames,
            target_frames=num_frames,
        )
        if ctx.duration_only:
            has_speaker, has_voice, has_style = duration_condition_presence(
                batch,
                speaker_inversion=train_cfg.speaker_inversion_enabled,
            )
            duration_group_totals = duration_condition_group_totals(
                duration_loss_per_sample=duration_loss_per_sample,
                pred_frames=pred_frames,
                target_frames=num_frames.float(),
                has_speaker=has_speaker,
                has_voice=has_voice,
                has_style=has_style,
            )
    if ctx.duration_only:
        loss = duration_loss
    else:
        loss = rf_loss + (float(train_cfg.duration_loss_weight) * duration_loss)
    return StepOutput(
        batch=batch,
        loss=loss,
        rf_loss=rf_loss,
        duration_loss=duration_loss,
        duration_mae_frames=duration_mae_frames,
        duration_length_totals=duration_length_totals,
        duration_group_totals=duration_group_totals,
    )
