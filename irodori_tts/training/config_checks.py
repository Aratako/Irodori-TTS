"""Settling and checking the configuration of a run before anything is built.

:func:`resolve_mode_settings` is the only place where one setting is derived from another.
:func:`validate_run_config` then checks the result and changes nothing.
:func:`resolve_precision` and :func:`configure_tf32` apply what depends on the device.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import torch

from irodori_tts.checkpoint import (
    check_model_config_compatibility,
    normalize_checkpoint_path,
    read_v5_model_config,
)
from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.dataset import length_repeat_counts
from irodori_tts.lora import LORA_BIAS_MODES, is_lora_adapter_dir, train_config_uses_lora
from irodori_tts.training.cli import TRAIN_MODES, WANDB_MODES, RunConfig

# Settings that define the MeanFlow distillation target; a resumed run must keep them.
MEANFLOW_RESUME_OBJECTIVE_FIELDS = (
    "tag_dropout",
    "teacher_checkpoint",
    "teacher_steps",
    "meanflow_anchor_prob",
    "meanflow_time_logit_mean",
    "meanflow_time_logit_std",
    "meanflow_adaptive_weight_power",
    "meanflow_adaptive_weight_eps",
    "meanflow_cfg_text_scale",
    "meanflow_cfg_tag_scale",
    "meanflow_cfg_speaker_scale",
    "meanflow_cfg_voice_scale",
    "meanflow_cfg_style_scale",
    "meanflow_cfg_min_t",
    "meanflow_cfg_max_t",
    "meanflow_cfg_min_t_voice",
    "meanflow_cfg_min_t_style",
    "meanflow_cfg_min_t_tag",
    "text_condition_dropout",
    "speaker_condition_dropout",
    "voice_probability_with_reference",
    "voice_condition_dropout",
    "style_condition_dropout",
    "style_condition_dropout_tagged",
)


def resolve_mode_settings(run: RunConfig) -> RunConfig:
    """Settle the settings that follow from the train mode.

    - ``train_mode``, ``precision`` and ``pretrained_text_encoder_optimizer`` are
      lower-cased;
    - MeanFlow distillation trains a ``meanflow`` model, and a new student starts from
      the teacher checkpoint (``--init-checkpoint`` may only repeat it);
    - Speaker Inversion has no matrix parameter for Muon: the default optimizer becomes
      AdamW, an explicitly requested Muon is an error.
    """
    model_cfg = run.model_cfg
    train_cfg = run.train_cfg
    init_checkpoint = run.init_checkpoint

    pretrained_text_encoder_optimizer = (
        str(train_cfg.pretrained_text_encoder_optimizer).strip().lower()
    )
    if pretrained_text_encoder_optimizer not in {"adamw", "muon"}:
        raise ValueError(
            "pretrained_text_encoder_optimizer must be one of ['adamw', 'muon'], "
            f"got {train_cfg.pretrained_text_encoder_optimizer!r}."
        )
    train_mode = str(train_cfg.train_mode).strip().lower()
    if train_mode not in TRAIN_MODES:
        raise ValueError(
            f"train_mode must be one of {sorted(TRAIN_MODES)}, got {train_cfg.train_mode!r}"
        )
    precision = str(train_cfg.precision).strip().lower()
    if precision not in {"fp32", "bf16"}:
        raise ValueError(f"precision must be one of ['fp32', 'bf16'], got {train_cfg.precision!r}")
    train_cfg = replace(
        train_cfg,
        train_mode=train_mode,
        precision=precision,
        pretrained_text_encoder_optimizer=pretrained_text_encoder_optimizer,
    )

    flow_parameterization = str(model_cfg.flow_parameterization).strip().lower()
    if flow_parameterization not in {"rf_velocity", "meanflow"}:
        raise ValueError(
            "model.flow_parameterization must be 'rf_velocity' or 'meanflow', "
            f"got {model_cfg.flow_parameterization!r}"
        )
    if train_mode == "meanflow_distill":
        if not train_cfg.teacher_checkpoint:
            raise ValueError("train_mode='meanflow_distill' requires train.teacher_checkpoint.")
        if run.resume is None:
            teacher_path = str(Path(train_cfg.teacher_checkpoint).expanduser())
            if init_checkpoint is not None:
                init_path = str(normalize_checkpoint_path(init_checkpoint))
                if init_path != str(normalize_checkpoint_path(teacher_path)):
                    raise ValueError(
                        "MeanFlow student and teacher must initialize from the same RF checkpoint; "
                        "omit --init-checkpoint or set it equal to train.teacher_checkpoint."
                    )
            init_checkpoint = teacher_path
        model_cfg = replace(model_cfg, flow_parameterization="meanflow")
    elif flow_parameterization != "rf_velocity":
        raise ValueError(
            "model.flow_parameterization='meanflow' is only valid with "
            "train_mode='meanflow_distill'."
        )

    if (
        train_cfg.speaker_inversion_enabled
        and str(train_cfg.optimizer).strip().lower() == "muon"
        and not run.optimizer_explicit
    ):
        train_cfg = replace(train_cfg, optimizer="adamw")
    return replace(run, model_cfg=model_cfg, train_cfg=train_cfg, init_checkpoint=init_checkpoint)


def validate_meanflow_resume_objective(
    train_cfg: TrainConfig,
    *,
    resume_train_cfg: dict,
    resume_model_cfg: dict,
) -> None:
    """Prevent a MeanFlow checkpoint and Muon state resuming onto a new target."""
    if str(resume_train_cfg.get("train_mode", "")).strip().lower() != "meanflow_distill":
        raise ValueError("MeanFlow training can only resume a meanflow_distill checkpoint.")
    if str(resume_model_cfg.get("flow_parameterization", "")).strip().lower() != "meanflow":
        raise ValueError("MeanFlow resume checkpoint must contain a MeanFlow student.")

    for field in MEANFLOW_RESUME_OBJECTIVE_FIELDS:
        if field not in resume_train_cfg:
            raise ValueError(
                f"MeanFlow resume checkpoint is missing objective field train.{field}."
            )
        current_value = getattr(train_cfg, field)
        resume_value = resume_train_cfg[field]
        if field == "teacher_checkpoint":
            current_value = str(normalize_checkpoint_path(current_value))
            resume_value = str(normalize_checkpoint_path(resume_value))
        if current_value != resume_value:
            raise ValueError(
                f"MeanFlow resume checkpoint expects train.{field}={resume_value!r}, "
                f"but current config requests {current_value!r}."
            )


def _check_unit_interval(train_cfg: TrainConfig, *names: str) -> None:
    for name in names:
        value = getattr(train_cfg, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")


def _check_model(model_cfg: ModelConfig) -> None:
    if model_cfg.pretrained_projector_hidden_ratio <= 0:
        raise ValueError(
            "model.pretrained_projector_hidden_ratio must be > 0, got "
            f"{model_cfg.pretrained_projector_hidden_ratio}."
        )
    if not 0.0 <= model_cfg.pretrained_projector_dropout <= 1.0:
        raise ValueError(
            "model.pretrained_projector_dropout must be in [0, 1], got "
            f"{model_cfg.pretrained_projector_dropout}."
        )
    if model_cfg.use_duration_predictor:
        if model_cfg.duration_hidden_dim <= 0:
            raise ValueError(
                f"duration_hidden_dim must be > 0, got {model_cfg.duration_hidden_dim}"
            )
        if model_cfg.duration_layers <= 0:
            raise ValueError(f"duration_layers must be > 0, got {model_cfg.duration_layers}")
        if not (0.0 <= model_cfg.duration_dropout <= 1.0):
            raise ValueError(
                f"duration_dropout must be in [0, 1], got {model_cfg.duration_dropout}"
            )
        if model_cfg.duration_token_init_frames <= 0:
            raise ValueError(
                "duration_token_init_frames must be > 0, "
                f"got {model_cfg.duration_token_init_frames}"
            )


def _check_optimization(train_cfg: TrainConfig) -> None:
    if train_cfg.pretrained_text_encoder_learning_rate <= 0:
        raise ValueError(
            "pretrained_text_encoder_learning_rate must be > 0, got "
            f"{train_cfg.pretrained_text_encoder_learning_rate}."
        )
    if (
        train_cfg.pretrained_text_encoder_optimizer == "muon"
        and str(train_cfg.optimizer).strip().lower() != "muon"
    ):
        raise ValueError("pretrained_text_encoder_optimizer='muon' requires optimizer='muon'.")
    if train_cfg.gradient_accumulation_steps <= 0:
        raise ValueError(
            f"gradient_accumulation_steps must be > 0, got {train_cfg.gradient_accumulation_steps}"
        )
    if train_cfg.gradient_checkpointing_store_every < 0:
        raise ValueError(
            "gradient_checkpointing_store_every must be >= 0, "
            f"got {train_cfg.gradient_checkpointing_store_every}"
        )


def _check_conditioning(train_cfg: TrainConfig) -> None:
    if not (0.0 <= train_cfg.text_condition_dropout <= 1.0):
        raise ValueError(
            f"text_condition_dropout must be in [0, 1], got {train_cfg.text_condition_dropout}"
        )
    if train_cfg.max_text_len <= 0:
        raise ValueError(f"max_text_len must be > 0, got {train_cfg.max_text_len}")
    if not (0.0 <= train_cfg.speaker_condition_dropout <= 1.0):
        raise ValueError(
            "speaker_condition_dropout must be in [0, 1], "
            f"got {train_cfg.speaker_condition_dropout}"
        )
    _check_unit_interval(
        train_cfg,
        "voice_probability_with_reference",
        "voice_condition_dropout",
        "style_condition_dropout",
    )
    if not 0 <= train_cfg.tag_dropout <= 1:
        raise ValueError("tag_dropout must be in [0, 1]")
    if train_cfg.style_condition_dropout_tagged is not None:
        if not 0.0 <= train_cfg.style_condition_dropout_tagged <= 1.0:
            raise ValueError("style_condition_dropout_tagged must be in [0, 1]")


def _check_duration(run: RunConfig) -> None:
    model_cfg, train_cfg = run.model_cfg, run.train_cfg
    if train_cfg.duration_loss_weight < 0:
        raise ValueError(f"duration_loss_weight must be >= 0, got {train_cfg.duration_loss_weight}")
    if not (0.0 <= train_cfg.duration_speaker_dropout <= 1.0):
        raise ValueError(
            f"duration_speaker_dropout must be in [0, 1], got {train_cfg.duration_speaker_dropout}"
        )
    _check_unit_interval(train_cfg, "duration_voice_dropout", "duration_style_dropout")
    if train_cfg.duration_huber_delta <= 0:
        raise ValueError(f"duration_huber_delta must be > 0, got {train_cfg.duration_huber_delta}")
    uses_adapter = train_config_uses_lora(train_cfg) or train_cfg.speaker_inversion_enabled
    if train_cfg.train_mode == "rf" and model_cfg.use_duration_predictor and not uses_adapter:
        raise ValueError(
            "train_mode='rf' trains the model without a Duration Predictor: set "
            "model.use_duration_predictor=false. (LoRA and Speaker Inversion keep the "
            "predictor of their base checkpoint; train_mode='duration_only' trains one.)"
        )
    if train_cfg.train_mode != "duration_only":
        return
    if not model_cfg.use_duration_predictor:
        raise ValueError("train_mode='duration_only' requires model.use_duration_predictor=True.")
    if train_config_uses_lora(train_cfg):
        raise ValueError("train_mode='duration_only' does not support LoRA training.")
    if run.init_checkpoint is None and run.resume is None:
        raise ValueError(
            "train_mode='duration_only' requires --init-checkpoint or --resume "
            "so the frozen text/speaker encoders are initialized from trained weights."
        )


def _check_meanflow(run: RunConfig) -> None:
    train_cfg = run.train_cfg
    if run.resume is not None:
        validate_meanflow_resume_objective(
            train_cfg,
            resume_train_cfg=run.resume.train_config,
            resume_model_cfg=run.resume.model_config,
        )
    if train_config_uses_lora(train_cfg):
        raise ValueError("meanflow_distill does not support LoRA training.")
    if train_cfg.speaker_inversion_enabled:
        raise ValueError("meanflow_distill does not support Speaker Inversion training.")
    if train_cfg.teacher_steps <= 0:
        raise ValueError("meanflow_distill requires teacher_steps > 0.")
    if not 0.0 <= train_cfg.meanflow_anchor_prob <= 1.0:
        raise ValueError("meanflow_anchor_prob must be in [0, 1].")
    if train_cfg.meanflow_time_logit_std <= 0:
        raise ValueError("meanflow_time_logit_std must be positive.")
    if train_cfg.meanflow_adaptive_weight_power < 0:
        raise ValueError("meanflow_adaptive_weight_power must be non-negative.")
    if train_cfg.meanflow_adaptive_weight_eps <= 0:
        raise ValueError("meanflow_adaptive_weight_eps must be positive.")
    if not math.isfinite(train_cfg.meanflow_cfg_tag_scale) or train_cfg.meanflow_cfg_tag_scale < 0:
        raise ValueError("meanflow_cfg_tag_scale must be finite and nonnegative")
    if train_cfg.meanflow_cfg_min_t > train_cfg.meanflow_cfg_max_t:
        raise ValueError("meanflow_cfg_min_t must be <= meanflow_cfg_max_t.")
    for field in (
        "meanflow_cfg_min_t_voice",
        "meanflow_cfg_min_t_style",
        "meanflow_cfg_min_t_tag",
    ):
        if not math.isfinite(getattr(train_cfg, field)):
            raise ValueError(f"{field} must be finite.")
    if train_cfg.meanflow_teacher_chunk_size <= 0:
        raise ValueError("meanflow_teacher_chunk_size must be positive.")
    if not 1 <= train_cfg.meanflow_teacher_branch_batch_size <= 5:
        raise ValueError("meanflow_teacher_branch_batch_size must be in [1, 5].")
    if train_cfg.meanflow_teacher_device_offset < 0:
        raise ValueError("meanflow_teacher_device_offset must be non-negative.")
    if train_cfg.meanflow_compile_teacher and not hasattr(torch, "compile"):
        raise RuntimeError("meanflow_compile_teacher requires torch.compile (PyTorch 2+).")


def _check_speaker_inversion(run: RunConfig) -> None:
    train_cfg = run.train_cfg
    if run.init_checkpoint is None:
        raise ValueError(
            "speaker_inversion_enabled=True requires --init-checkpoint so the frozen "
            "base TTS model is initialized from trained weights."
        )
    if run.resume is not None:
        raise ValueError(
            "speaker_inversion_enabled=True saves embedding-only checkpoints; "
            "--resume full trainer state is not supported. Use "
            "speaker_inversion_init_embedding to continue from a saved embedding."
        )
    if train_config_uses_lora(train_cfg):
        raise ValueError("speaker_inversion_enabled=True does not support LoRA training.")
    if train_cfg.train_mode != "rf":
        raise ValueError("speaker_inversion_enabled=True supports train_mode='rf' only.")
    if train_cfg.speaker_inversion_tokens <= 0:
        raise ValueError(
            f"speaker_inversion_tokens must be > 0, got {train_cfg.speaker_inversion_tokens}"
        )
    if train_cfg.speaker_inversion_init_std < 0:
        raise ValueError(
            f"speaker_inversion_init_std must be >= 0, got {train_cfg.speaker_inversion_init_std}"
        )
    if str(train_cfg.optimizer).strip().lower() == "muon":
        raise ValueError(
            "speaker_inversion_enabled=True supports optimizer='adamw'. "
            "Muon has no compatible matrix parameter when only speaker tokens are trainable."
        )


def _check_data_and_schedule(train_cfg: TrainConfig) -> list[str]:
    if train_cfg.length_repeat:
        # Raises for malformed rules.
        length_repeat_counts(torch.zeros(1, dtype=torch.int64), train_cfg.length_repeat)
    if train_cfg.dataloader_prefetch_factor <= 0:
        raise ValueError(
            f"dataloader_prefetch_factor must be > 0, got {train_cfg.dataloader_prefetch_factor}"
        )
    if train_cfg.length_bucket_window_batches <= 0:
        raise ValueError(
            "length_bucket_window_batches must be > 0, "
            f"got {train_cfg.length_bucket_window_batches}"
        )
    if not (0.0 <= train_cfg.valid_ratio < 1.0):
        raise ValueError(f"valid_ratio must be in [0, 1), got {train_cfg.valid_ratio}")
    if train_cfg.valid_every < 0:
        raise ValueError(f"valid_every must be >= 0, got {train_cfg.valid_every}")
    if train_cfg.valid_ratio > 0.0 and train_cfg.valid_every <= 0:
        raise ValueError("valid_every must be > 0 when valid_ratio > 0.")
    if train_cfg.checkpoint_best_n < 0:
        raise ValueError(f"checkpoint_best_n must be >= 0, got {train_cfg.checkpoint_best_n}")
    if train_cfg.wandb_mode not in WANDB_MODES:
        raise ValueError(
            f"wandb_mode must be one of {sorted(WANDB_MODES)}, got {train_cfg.wandb_mode!r}"
        )
    if train_cfg.valid_ratio == 0.0 and train_cfg.valid_every > 0:
        return ["warning: valid_every is set but valid_ratio=0. Validation is disabled."]
    return []


def _check_lora(run: RunConfig) -> None:
    train_cfg = run.train_cfg
    if not (0.0 <= train_cfg.lora_dropout <= 1.0):
        raise ValueError(f"lora_dropout must be in [0, 1], got {train_cfg.lora_dropout}")
    if train_cfg.lora_r <= 0:
        raise ValueError(f"lora_r must be > 0, got {train_cfg.lora_r}")
    if train_cfg.lora_alpha <= 0:
        raise ValueError(f"lora_alpha must be > 0, got {train_cfg.lora_alpha}")
    if str(train_cfg.lora_bias).strip().lower() not in LORA_BIAS_MODES:
        raise ValueError(
            f"lora_bias must be one of: {', '.join(LORA_BIAS_MODES)}, got "
            f"{train_cfg.lora_bias!r}. ('lora_only' is not supported: the saved adapter "
            "would not contain the trained biases.)"
        )
    if run.resume is None and run.init_checkpoint is None:
        raise ValueError(
            "LoRA fine-tuning requires --init-checkpoint for the base model, "
            "or --resume from a LoRA adapter checkpoint directory."
        )


def _check_resume(run: RunConfig) -> None:
    train_cfg = run.train_cfg
    resume = run.resume
    check_model_config_compatibility(
        resume.path, read_v5_model_config(resume.model_config), run.model_cfg
    )
    if train_config_uses_lora(train_cfg):
        if not is_lora_adapter_dir(resume.path):
            raise ValueError("LoRA resume expects an adapter checkpoint directory.")
    elif resume.path.is_dir():
        raise ValueError(
            "Non-LoRA resume expects a .pt training checkpoint, not a checkpoint directory."
        )
    if run.init_checkpoint is not None and not train_config_uses_lora(train_cfg):
        raise ValueError(
            "--resume and --init-checkpoint can only be combined for LoRA adapter resumes."
        )


def validate_run_config(run: RunConfig) -> list[str]:
    """Raise for a configuration that cannot be trained; change nothing.

    Expects the result of :func:`resolve_mode_settings`. Returns warnings about settings
    that are accepted but have no effect.
    """
    train_cfg = run.train_cfg
    _check_model(run.model_cfg)
    _check_optimization(train_cfg)
    _check_conditioning(train_cfg)
    warnings = _check_data_and_schedule(train_cfg)
    _check_duration(run)
    if train_cfg.train_mode == "meanflow_distill":
        _check_meanflow(run)
    if train_cfg.speaker_inversion_enabled:
        _check_speaker_inversion(run)
    if train_config_uses_lora(train_cfg):
        _check_lora(run)
    if run.resume is not None:
        _check_resume(run)
    return warnings


def resolve_precision(
    train_cfg: TrainConfig, device: torch.device, *, is_main_process: bool
) -> TrainConfig:
    """Fall back to FP32 where BF16 autocast is not available (non-CUDA device, or a GPU
    without BF16 support). Expects the precision of :func:`resolve_mode_settings`."""
    if train_cfg.precision != "bf16":
        return train_cfg
    if device.type != "cuda":
        if is_main_process:
            print("warning: precision=bf16 requested on non-CUDA device. Falling back to fp32.")
        return replace(train_cfg, precision="fp32")
    if not torch.cuda.is_bf16_supported():
        if is_main_process:
            print("warning: CUDA bf16 is not supported on this GPU. Falling back to fp32.")
        return replace(train_cfg, precision="fp32")
    return train_cfg


def configure_tf32(train_cfg: TrainConfig, device: torch.device, *, is_main_process: bool) -> None:
    """Apply ``allow_tf32`` to the CUDA backends of this process."""
    if device.type == "cuda":
        tf32_enabled = bool(train_cfg.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
        torch.backends.cudnn.allow_tf32 = tf32_enabled
        torch.set_float32_matmul_precision("high" if tf32_enabled else "highest")
        if is_main_process:
            print(f"TF32 matmul/cuDNN: {'enabled' if tf32_enabled else 'disabled'}")
    elif train_cfg.allow_tf32 and is_main_process:
        print("warning: allow_tf32=True requested on non-CUDA device; ignoring.")
