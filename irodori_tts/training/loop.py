"""The training loop: micro-batches, optimizer steps, logging, checkpoints, validation."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.optim import current_lr, current_pretrained_text_encoder_lr
from irodori_tts.progress import TrainProgress
from irodori_tts.training.checkpoints import (
    CheckpointRetention,
    final_checkpoint_path,
    periodic_checkpoint_path,
    runtime_state_for_checkpoint,
    save_checkpoint,
)
from irodori_tts.training.condition_dropout import (
    CONDITION_USAGE_KEYS,
    condition_usage_metrics,
    condition_usage_totals,
)
from irodori_tts.training.data import CudaPrefetchLoader, TrainingData, collect_dataloader_state
from irodori_tts.training.distributed import DistributedContext, reduce_mean, reduce_sum
from irodori_tts.training.duration_metrics import (
    DURATION_CONDITION_GROUP_TOTAL_SIZE,
    DURATION_LENGTH_BUCKET_TOTAL_SIZE,
    duration_condition_group_metrics,
    duration_length_bucket_metrics,
)
from irodori_tts.training.model_setup import ResumePosition, TrainingModel
from irodori_tts.training.reporting import (
    WINDOW_SAMPLING_TOTAL_SIZE,
    StepReport,
    progress_bar_metrics,
    train_log_line,
    train_wandb_metrics,
    validation_log_line,
    validation_wandb_metrics,
    window_sampling_metrics,
    window_sampling_totals,
)
from irodori_tts.training.step import StepContext, StepOutput, training_step
from irodori_tts.training.validation import run_validation


@dataclass
class _StepValues:
    """Losses and metric sums of one optimizer step, on this rank."""

    loss: torch.Tensor
    rf_loss: torch.Tensor
    duration_loss: torch.Tensor
    duration_mae_frames: torch.Tensor
    duration_group_totals: torch.Tensor
    duration_length_totals: torch.Tensor

    @classmethod
    def zeros(cls, device: torch.device) -> _StepValues:
        def scalar() -> torch.Tensor:
            return torch.zeros((), device=device, dtype=torch.float32)

        return cls(
            loss=scalar(),
            rf_loss=scalar(),
            duration_loss=scalar(),
            duration_mae_frames=scalar(),
            duration_group_totals=torch.zeros(
                DURATION_CONDITION_GROUP_TOTAL_SIZE, device=device, dtype=torch.float64
            ),
            duration_length_totals=torch.zeros(
                DURATION_LENGTH_BUCKET_TOTAL_SIZE, device=device, dtype=torch.float64
            ),
        )

    def add(self, out: StepOutput) -> None:
        self.loss += out.loss.detach()
        self.rf_loss += out.rf_loss.detach()
        self.duration_loss += out.duration_loss.detach()
        self.duration_mae_frames += out.duration_mae_frames.detach()
        self.duration_group_totals += out.duration_group_totals
        self.duration_length_totals += out.duration_length_totals

    def take(self, micro_batches: int) -> _StepValues:
        """The values of the step that ``micro_batches`` additions make up: the mean of
        the losses and the sum of the metric totals. This object starts over at zero."""
        taken = _StepValues(
            loss=self.loss / float(micro_batches),
            rf_loss=self.rf_loss / float(micro_batches),
            duration_loss=self.duration_loss / float(micro_batches),
            duration_mae_frames=self.duration_mae_frames / float(micro_batches),
            duration_group_totals=self.duration_group_totals.clone(),
            duration_length_totals=self.duration_length_totals.clone(),
        )
        for value in vars(self).values():
            value.zero_()
        return taken


class Trainer:
    """Runs a prepared training run from its start position to ``max_steps``.

    One optimizer step consumes ``gradient_accumulation_steps`` micro-batches. After a
    step, in this order: the log (every ``log_every`` steps), the periodic checkpoint
    (``save_every``), the validation pass with its best-loss checkpoint (``valid_every``).
    Training ends with a validation pass, unless the last step just had one, and the final
    checkpoint.

    With DDP every rank runs the loop; only the main process logs and writes files.
    """

    def __init__(
        self,
        *,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        training_model: TrainingModel,
        optimizer,
        scheduler,
        data: TrainingData,
        dist_ctx: DistributedContext,
        output_dir: Path,
        retention: CheckpointRetention,
        start: ResumePosition,
        progress: TrainProgress,
        wandb_run=None,
    ) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.raw_model = training_model.raw_model
        self.model = training_model.model
        self.teacher = training_model.teacher
        self.base_init = training_model.base_init
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.data = data
        self.dist_ctx = dist_ctx
        self.output_dir = output_dir
        self.retention = retention
        self.progress = progress
        self.wandb_run = wandb_run

        device = dist_ctx.device
        self.step_ctx = StepContext(
            train_cfg=train_cfg,
            device=device,
            use_bf16=train_cfg.precision == "bf16",
            use_duration_predictor=self.raw_model.cfg.use_duration_predictor,
            teacher=self.teacher,
        )
        self.accum_steps = int(train_cfg.gradient_accumulation_steps)
        self.global_batch_size = train_cfg.batch_size * dist_ctx.world_size * self.accum_steps
        # The prefetcher reads one batch ahead; it reports the position of the batch in
        # training, so checkpoints take the loader state from it.
        self.train_batches = (
            CudaPrefetchLoader(data.loader, device)
            if train_cfg.dataloader_cuda_prefetch and device.type == "cuda"
            else data.loader
        )

        self.step = start.step
        # Number of epochs started (the sampler epoch of the current one, plus one) and the
        # sampler epoch in progress. A resumed run that trains no further batch saves both
        # unchanged.
        self.epoch = start.epochs_started
        self.sampler_epoch = start.epoch
        # Position of the last trained batch within its epoch.
        self.epoch_step = start.epoch_step
        self._start = start
        self._micro_steps = 0
        self._accumulator = _StepValues.zeros(device)
        # Statistics since the last logged step, on this rank.
        self._condition_usage_totals = torch.zeros(
            len(CONDITION_USAGE_KEYS), device=device, dtype=torch.float64
        )
        self._window_sampling_totals = torch.zeros(
            WINDOW_SAMPLING_TOTAL_SIZE, device=device, dtype=torch.float64
        )
        self._cumulative_target_frames = torch.zeros((), device=device, dtype=torch.float64)
        self._cumulative_target_frames.fill_(start.cumulative_target_frames)

    @property
    def _validation_enabled(self) -> bool:
        return self.data.valid_loader is not None and self.train_cfg.valid_every > 0

    def train(self) -> None:
        """Train until ``max_steps``, then validate once more if due and save the final
        checkpoint."""
        train_cfg = self.train_cfg
        self.model.train()
        if self.teacher is not None:
            self.teacher.eval()
        if self.scheduler is not None and self.step == 0:
            # Ensure the very first optimizer step uses warmup-scaled LR.
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

        # A restored loader continues its epoch: the sampler already holds that epoch's
        # order, and the batch count goes on from the stored position.
        mid_epoch_resume = self._start.loader_state_restored
        epoch_step_offset = self._start.epoch_step
        next_sampler_epoch = self._start.epoch
        while self.step < train_cfg.max_steps:
            self.sampler_epoch = next_sampler_epoch
            self.data.train_dataset.epoch = self.sampler_epoch
            if self.data.train_sampler is not None and not mid_epoch_resume:
                self.data.train_sampler.set_epoch(self.sampler_epoch)
            self.epoch = next_sampler_epoch = self.sampler_epoch + 1
            for raw_epoch_step, batch in enumerate(self.train_batches, start=1):
                self.epoch_step = raw_epoch_step + epoch_step_offset
                if not self._micro_step(batch):
                    continue
                step_values = self._optimizer_step()
                if self.step % train_cfg.log_every == 0:
                    self._log_step(step_values)
                if train_cfg.save_every > 0 and self.step % train_cfg.save_every == 0:
                    self._save_periodic_checkpoint()
                if self._validation_enabled and self.step % train_cfg.valid_every == 0:
                    self._validate("valid step")
                if self.step >= train_cfg.max_steps:
                    break
            mid_epoch_resume = False
            epoch_step_offset = 0

        if self._validation_enabled and self.step % train_cfg.valid_every != 0:
            self._validate("valid final step")
        self._save_final_checkpoint()

    def _micro_step(self, batch: dict) -> bool:
        """Forward and backward of one micro-batch. Returns whether it completes the
        accumulation of an optimizer step."""
        self._micro_steps += 1
        should_step = (self._micro_steps % self.accum_steps) == 0
        # DDP synchronizes gradients in backward; only the last micro-batch of a step
        # needs to.
        sync_context = (
            self.model.no_sync() if self.dist_ctx.distributed and not should_step else nullcontext()
        )
        with sync_context:
            out = training_step(self.model, batch, self.step_ctx)
            (out.loss / float(self.accum_steps)).backward()
        self._accumulator.add(out)

        self._condition_usage_totals += condition_usage_totals(out.batch)
        if not self.step_ctx.duration_only:
            window_totals = window_sampling_totals(out.batch)
            self._window_sampling_totals += window_totals
            self._cumulative_target_frames += window_totals[1]
        return should_step

    def _optimizer_step(self) -> _StepValues:
        """Clip, step the optimizer and the scheduler, and count the step. Returns the
        accumulated values of the step."""
        step_values = self._accumulator.take(self.accum_steps)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip_norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()
        self.step += 1
        self.progress.update(self.step)
        return step_values

    def _log_step(self, step_values: _StepValues) -> None:
        """Reduce the step's values over the ranks and report them. Every rank takes part
        in the reductions; the statistics collected since the last log start over."""
        ctx = self.step_ctx
        world_size = self.dist_ctx.world_size
        distributed = self.dist_ctx.distributed

        def mean_over_ranks(value: torch.Tensor) -> float:
            return reduce_mean(value, world_size, distributed).item()

        report = StepReport(
            step=self.step,
            loss=mean_over_ranks(step_values.loss),
            rf_loss=mean_over_ranks(step_values.rf_loss),
            duration_loss=mean_over_ranks(step_values.duration_loss),
            duration_mae_frames=mean_over_ranks(step_values.duration_mae_frames),
            lr=current_lr(self.optimizer),
            pretrained_lr=current_pretrained_text_encoder_lr(self.optimizer),
        )
        if ctx.predicts_duration:
            report.duration_length_metrics = duration_length_bucket_metrics(
                reduce_sum(step_values.duration_length_totals, distributed)
            )
        if ctx.duration_only:
            report.duration_group_metrics = duration_condition_group_metrics(
                reduce_sum(step_values.duration_group_totals, distributed)
            )
        self.progress.log(
            step=self.step,
            epoch=self.epoch,
            epoch_step=self.epoch_step,
            epoch_total=len(self.data.loader),
            metrics=progress_bar_metrics(report, ctx),
            global_batch_size=self.global_batch_size,
        )

        sampling_metrics = condition_usage_metrics(
            reduce_sum(self._condition_usage_totals.clone(), distributed)
        )
        self._condition_usage_totals.zero_()
        if not ctx.duration_only:
            totals = reduce_sum(self._window_sampling_totals.clone(), distributed)
            total_frames = reduce_sum(self._cumulative_target_frames.clone(), distributed)
            sampling_metrics.update(window_sampling_metrics(totals, total_frames))
            self._window_sampling_totals.zero_()
        if not self.dist_ctx.is_main_process:
            return
        self.progress.write(train_log_line(report, ctx))
        self.progress.write("sampling=" + json.dumps(sampling_metrics))
        if self.wandb_run is not None:
            self.wandb_run.log(train_wandb_metrics(report, sampling_metrics, ctx), step=self.step)

    def _resume_state(self) -> tuple[dict, dict]:
        """Loader position and loop counters for a checkpoint. Collective with DDP: every
        rank must call it, whether or not it writes the checkpoint."""
        dataloader_state = collect_dataloader_state(
            self.train_batches,
            distributed=self.dist_ctx.distributed,
            rank=self.dist_ctx.rank,
            world_size=self.dist_ctx.world_size,
        )
        runtime_state = runtime_state_for_checkpoint(
            cumulative_target_frames=self._cumulative_target_frames,
            epoch=self.epoch,
            sampler_epoch=self.sampler_epoch,
            epoch_step=self.epoch_step,
        )
        return dataloader_state, runtime_state

    def _save_checkpoint(self, path: Path, dataloader_state, runtime_state) -> None:
        save_checkpoint(
            path,
            self.raw_model,
            self.optimizer,
            self.scheduler,
            self.step,
            self.model_cfg,
            self.train_cfg,
            base_init=self.base_init,
            dataloader_state=dataloader_state,
            runtime_state=runtime_state,
        )

    def _save_periodic_checkpoint(self) -> None:
        dataloader_state, runtime_state = self._resume_state()
        if self.dist_ctx.is_main_process:
            self._save_checkpoint(
                periodic_checkpoint_path(self.output_dir, self.step, self.train_cfg),
                dataloader_state,
                runtime_state,
            )
            self.retention.prune_periodic()

    def _validate(self, label: str) -> None:
        """Run the validation pass, report it under ``label`` and save a checkpoint if its
        loss is among the best."""
        ctx = self.step_ctx
        valid_metrics = run_validation(
            self.model,
            self.data.valid_loader,
            ctx,
            distributed=self.dist_ctx.distributed,
        )
        dataloader_state = None
        runtime_state = None
        if self.retention.enabled:
            dataloader_state, runtime_state = self._resume_state()
        if not self.dist_ctx.is_main_process:
            return
        self.progress.write(validation_log_line(label, self.step, valid_metrics, ctx))
        if self.wandb_run is not None:
            self.wandb_run.log(validation_wandb_metrics(valid_metrics, ctx), step=self.step)
        val_loss = float(valid_metrics["loss"])
        best_path = self.retention.save_if_best(
            val_loss=val_loss,
            step=self.step,
            save=lambda path: self._save_checkpoint(path, dataloader_state, runtime_state),
        )
        if best_path is not None:
            self.progress.write(
                f"saved best val checkpoint: {best_path.name} (loss={val_loss:.6f})"
            )

    def _save_final_checkpoint(self) -> None:
        dataloader_state, runtime_state = self._resume_state()
        if self.dist_ctx.is_main_process:
            self._save_checkpoint(
                final_checkpoint_path(self.output_dir, self.train_cfg),
                dataloader_state,
                runtime_state,
            )
            if self.wandb_run is not None:
                self.wandb_run.summary["train/final_step"] = self.step
            self.progress.write(f"Training finished at step={self.step}.")
