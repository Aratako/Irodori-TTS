"""Building what a run trains: the model with its starting weights, the MeanFlow teacher,
the LoRA adapter or Speaker Inversion embedding, the optimizer, and the state restored by
``--resume``.

The statements that create parameters run in a fixed order (model, base weights, LoRA
adapter, MeanFlow teacher, MeanFlow time input, Speaker Inversion embedding). Seeded
initialization depends on it, and so does optimizer state, which is positional.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from irodori_tts.checkpoint import check_model_config_compatibility, read_v5_model_config
from irodori_tts.config import TrainConfig
from irodori_tts.duration_units import bracket_token_codes
from irodori_tts.lora import (
    apply_lora,
    count_parameters,
    load_lora_adapter,
    train_config_uses_lora,
)
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.optim import (
    build_optimizer,
    build_scheduler,
    current_lr,
    current_pretrained_text_encoder_lr,
)
from irodori_tts.speaker_inversion import SPEAKER_EMBEDDING_KEY, load_speaker_inversion_payload
from irodori_tts.tokenizer import PretrainedTextTokenizer
from irodori_tts.training.checkpoint_init import (
    RunBase,
    apply_base_initialization,
    resolve_special_token_init,
)
from irodori_tts.training.checkpoints import RUNTIME_STATE_KEY
from irodori_tts.training.cli import ResumeCheckpoint, RunConfig
from irodori_tts.training.data import TrainingData, select_dataloader_state_for_rank
from irodori_tts.training.distributed import DistributedContext
from irodori_tts.training.freezing import apply_train_mode_freeze


@dataclass
class TrainingModel:
    """The model of a run in the forms the loop needs."""

    # Owns the parameters: the ``TextToLatentRFDiT``, or the PEFT model wrapping it (LoRA).
    # The optimizer and the checkpoints work on this one.
    raw_model: torch.nn.Module
    # What the loop calls: ``raw_model``, compiled and/or wrapped in DDP when asked for.
    model: torch.nn.Module
    # Frozen RF teacher of MeanFlow distillation.
    teacher: TextToLatentRFDiT | None
    # Base checkpoint of the run, as recorded in LoRA checkpoints.
    base_init: dict | None


@dataclass
class ResumePosition:
    """Where a run starts: at zero, or where the resumed checkpoint stopped."""

    step: int = 0
    # Sampler epoch to continue with.
    epoch: int = 0
    # Epochs the interrupted run had started, the one in progress included.
    epochs_started: int = 0
    # Batches of that epoch already trained; nonzero only with a restored loader position.
    epoch_step: int = 0
    loader_state_restored: bool = False
    # This rank's share of the target frames seen so far.
    cumulative_target_frames: float = 0.0


def resolve_meanflow_teacher_device(
    *,
    student_device: torch.device,
    local_rank: int,
    local_world_size: int,
    device_offset: int,
    visible_cuda_devices: int | None = None,
) -> torch.device:
    """Device of the MeanFlow teacher: the student's own (offset 0), or the GPU
    ``device_offset`` after the student's, which must lie beyond the GPUs of all local
    student ranks."""
    if device_offset < 0:
        raise ValueError("MeanFlow teacher device offset must be non-negative.")
    if device_offset == 0:
        return student_device
    if student_device.type != "cuda":
        raise ValueError("A separate MeanFlow teacher device requires CUDA.")
    if local_world_size <= 0:
        raise ValueError("MeanFlow local world size must be positive.")
    if not 0 <= local_rank < local_world_size:
        raise ValueError(
            f"MeanFlow local_rank={local_rank} is outside local_world_size={local_world_size}."
        )
    if device_offset < local_world_size:
        raise ValueError(
            "Paired MeanFlow teacher GPUs must not overlap student GPUs: "
            f"offset={device_offset} local_world_size={local_world_size}."
        )
    device_count = (
        torch.cuda.device_count() if visible_cuda_devices is None else visible_cuda_devices
    )
    teacher_index = local_rank + device_offset
    if device_offset + local_world_size > device_count or teacher_index >= device_count:
        raise ValueError(
            "Paired MeanFlow teacher GPU is unavailable: "
            f"local_rank={local_rank} offset={device_offset} "
            f"local_world_size={local_world_size} visible_cuda_devices={device_count}."
        )
    return torch.device(f"cuda:{teacher_index}")


def _initialize_weights(
    raw_model: torch.nn.Module,
    run: RunConfig,
    tokenizer: PretrainedTextTokenizer,
    base: RunBase | None,
    *,
    is_main_process: bool,
) -> tuple[torch.nn.Module, dict | None]:
    """Give the new model its starting weights and wrap it for LoRA.

    Returns the model (the PEFT wrapper with LoRA) and the ``base_init`` record. A resumed
    full-training run is left as built: its weights are loaded with the optimizer state.
    """
    model_cfg, train_cfg = run.model_cfg, run.train_cfg
    preloaded = None if base is None else base.checkpoint
    uses_lora = train_config_uses_lora(train_cfg)
    # Only full RF training may start from a base with fewer text control tokens.
    allow_new_tokens = (
        train_cfg.train_mode == "rf" and not uses_lora and not train_cfg.speaker_inversion_enabled
    )
    if run.resume is not None:
        if not uses_lora:
            return raw_model, None
        base_init = run.resume.base_init
        if run.init_checkpoint is not None:
            # The base checkpoint has moved since the adapter was saved.
            base_init = {"mode": "checkpoint", "checkpoint_path": str(base.path)}
        apply_base_initialization(
            raw_model,
            model_cfg=model_cfg,
            base_init=base_init,
            is_main_process=is_main_process,
            allow_new_tokens=allow_new_tokens,
            preloaded_checkpoint=preloaded,
        )
        return load_lora_adapter(raw_model, run.resume.path, is_trainable=True), base_init

    base_init = None
    if run.init_checkpoint is not None:
        base_init = {"mode": "checkpoint", "checkpoint_path": str(base.path)}
    apply_base_initialization(
        raw_model,
        model_cfg=model_cfg,
        base_init=base_init,
        is_main_process=is_main_process,
        reset_duration=train_cfg.train_mode == "duration_only",
        allow_new_tokens=allow_new_tokens,
        preloaded_checkpoint=preloaded,
        new_row_sources=resolve_special_token_init(
            train_cfg.special_token_init,
            model_cfg.text_special_tokens_resolved,
            tokenizer,
            model_cfg.text_vocab_size,
        ),
    )
    if uses_lora:
        raw_model = apply_lora(raw_model, train_cfg)
    return raw_model, base_init


def _build_meanflow_teacher(
    raw_model: torch.nn.Module,
    run: RunConfig,
    teacher_base: RunBase,
    *,
    student_device: torch.device,
    teacher_device: torch.device,
) -> TextToLatentRFDiT:
    """The frozen RF teacher, from the teacher checkpoint ``teacher_base``: the weights the
    student starts from, before the student gets its MeanFlow time input."""
    model_cfg = run.model_cfg
    checkpoint = teacher_base.checkpoint
    if run.resume is None:
        if teacher_device == student_device:
            # The student was just initialized from the teacher checkpoint.
            return copy.deepcopy(raw_model)
        teacher_cfg = replace(model_cfg, flow_parameterization="rf_velocity")
    else:
        teacher_cfg = read_v5_model_config(checkpoint.model_config)
        if str(teacher_cfg.flow_parameterization).strip().lower() != "rf_velocity":
            raise ValueError("train.teacher_checkpoint must be an RF velocity checkpoint.")
        check_model_config_compatibility(teacher_base.path, teacher_cfg, model_cfg)
    teacher = TextToLatentRFDiT(
        teacher_cfg,
        pretrained_backbone_config=checkpoint.text_encoder_config,
        load_pretrained_backbone_weights=False,
    ).to(teacher_device)
    teacher.load_state_dict(checkpoint.state, strict=True)
    return teacher


def _enable_speaker_inversion(
    raw_model: torch.nn.Module, train_cfg: TrainConfig, dist_ctx: DistributedContext
) -> None:
    init_embedding = None
    if train_cfg.speaker_inversion_init_embedding is not None:
        init_payload = load_speaker_inversion_payload(
            train_cfg.speaker_inversion_init_embedding,
        )
        init_embedding = init_payload[SPEAKER_EMBEDDING_KEY]
        if dist_ctx.is_main_process:
            print(
                "Loaded Speaker Inversion init embedding: "
                f"{train_cfg.speaker_inversion_init_embedding}"
            )
    speaker_inversion = raw_model.enable_speaker_inversion(
        num_tokens=train_cfg.speaker_inversion_tokens,
        init_std=train_cfg.speaker_inversion_init_std,
        init_embedding=init_embedding,
    )
    speaker_inversion.to(dist_ctx.device)
    if dist_ctx.is_main_process:
        print(
            "Speaker Inversion parameters initialized: "
            f"embedding={tuple(speaker_inversion.embedding.shape)}."
        )


def _freeze_for_train_mode(
    raw_model: torch.nn.Module, train_cfg: TrainConfig, teacher_device: torch.device
) -> str | None:
    """Apply the freeze of the train mode; returns the line that reports it, if any."""
    counts = apply_train_mode_freeze(raw_model, train_cfg)
    if counts is None:
        return None
    if train_cfg.train_mode == "meanflow_distill":
        return (
            "MeanFlow distillation enabled: "
            f"trainable_dit={counts.trainable:,} frozen={counts.frozen:,} "
            f"teacher_steps={train_cfg.teacher_steps} "
            f"teacher_device={teacher_device} "
            f"teacher_chunk={train_cfg.meanflow_teacher_chunk_size} "
            f"branch_batch={train_cfg.meanflow_teacher_branch_batch_size} "
            f"fuse_base_branch={train_cfg.meanflow_teacher_fuse_base_branch} "
            f"compile_teacher={train_cfg.meanflow_compile_teacher}."
        )
    if train_cfg.train_mode == "duration_only":
        return (
            "Duration-only training enabled: "
            f"trainable={counts.trainable:,} frozen={counts.frozen:,}."
        )
    return f"Speaker Inversion freeze applied: trainable={counts.trainable:,} frozen={counts.frozen:,}."


def _enable_gradient_checkpointing(
    raw_model: torch.nn.Module, train_cfg: TrainConfig, *, is_main_process: bool
) -> None:
    raw_model.set_gradient_checkpointing(
        True, store_every=train_cfg.gradient_checkpointing_store_every
    )
    if is_main_process:
        scope = "diffusion blocks and the pretrained text encoder (when supported)"
        store_every = train_cfg.gradient_checkpointing_store_every
        store_note = (
            "" if store_every == 0 else f" (activations kept for 1 of every {store_every} blocks)"
        )
        print(f"Gradient checkpointing enabled on {scope}{store_note}.")
    if train_cfg.train_mode != "rf":
        # Only plain RF training updates the text backbones; frozen ones need no
        # recomputation in backward.
        for name in ("pretrained_text_backbone", "pretrained_caption_backbone"):
            backbone = getattr(raw_model, name, None)
            if backbone is not None:
                backbone.set_gradient_checkpointing(False)


def build_training_model(
    run: RunConfig,
    tokenizer: PretrainedTextTokenizer,
    dist_ctx: DistributedContext,
    base: RunBase | None,
) -> TrainingModel:
    """Build the model of the run, initialize it and prepare it for its train mode.

    ``base`` is the base checkpoint of the run (``checkpoint_init.load_run_base``).

    In order: construct the model; load the base weights (``--init-checkpoint``, or the
    pretrained backbones) and wrap it for LoRA; build the MeanFlow teacher and turn the
    student into a MeanFlow model; add the Speaker Inversion embedding; freeze what the
    mode does not train; enable gradient checkpointing, ``torch.compile`` and DDP.

    The weights of a resumed full-training run are not loaded here; see
    :func:`restore_resume_state`.
    """
    model_cfg, train_cfg = run.model_cfg, run.train_cfg
    device = dist_ctx.device
    is_main_process = dist_ctx.is_main_process
    meanflow_mode = train_cfg.train_mode == "meanflow_distill"

    # The text backbones are built from the config stored with the weights they will get:
    # those of the resumed checkpoint, or of the base checkpoint. Without either, the
    # pretrained backbones are downloaded.
    if run.resume is not None and not train_config_uses_lora(train_cfg):
        backbone_config = run.resume.text_encoder_config
        load_backbone_weights = False
    else:
        backbone_config = None if base is None else base.checkpoint.text_encoder_config
        load_backbone_weights = base is None
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(dist_ctx.world_size)))
    teacher_device = resolve_meanflow_teacher_device(
        student_device=device,
        local_rank=dist_ctx.local_rank,
        local_world_size=local_world_size,
        device_offset=(train_cfg.meanflow_teacher_device_offset if meanflow_mode else 0),
    )
    # A MeanFlow student is built as the RF model whose weights it takes; its extra time
    # input is added after initialization (see below).
    construction_model_cfg = (
        replace(model_cfg, flow_parameterization="rf_velocity") if meanflow_mode else model_cfg
    )
    raw_model: torch.nn.Module = TextToLatentRFDiT(
        construction_model_cfg,
        pretrained_backbone_config=backbone_config,
        load_pretrained_backbone_weights=load_backbone_weights,
    ).to(device)
    if model_cfg.use_duration_predictor:
        # A fresh predictor needs the table; resume and MeanFlow load the saved one.
        raw_model.duration_predictor.set_bracket_codes(
            bracket_token_codes(tokenizer.tokenizer, model_cfg.text_vocab_size_resolved)
        )
    raw_model, base_init = _initialize_weights(
        raw_model, run, tokenizer, base, is_main_process=is_main_process
    )

    teacher = None
    if meanflow_mode:
        teacher = _build_meanflow_teacher(
            raw_model, run, base, student_device=device, teacher_device=teacher_device
        )
        # Match the first run's module/parameter registration order on resume.
        # Optimizer states are positional: constructing MF directly registers
        # delta_cond_module before the DiT instead of appending it after RF init.
        raw_model.enable_meanflow_parameterization()
        raw_model.cfg = model_cfg
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teacher.float().eval()
        if train_cfg.meanflow_compile_teacher:
            # Bypasses nn.Module attribute registration: the compiled callable is not a
            # submodule of the teacher.
            object.__setattr__(
                teacher,
                "_meanflow_compiled_forward",
                torch.compile(
                    teacher.velocity,
                    dynamic=True,
                    fullgraph=False,
                ),
            )

    if train_config_uses_lora(train_cfg) and is_main_process:
        trainable_params, total_params = count_parameters(raw_model)
        print(
            "LoRA enabled: "
            f"r={train_cfg.lora_r} alpha={train_cfg.lora_alpha} "
            f"dropout={train_cfg.lora_dropout:.3f} "
            f"target_modules={train_cfg.lora_target_modules!r} "
            f"modules_to_save={train_cfg.lora_modules_to_save!r} "
            f"trainable={trainable_params:,}/{total_params:,}"
        )
    if train_cfg.speaker_inversion_enabled:
        _enable_speaker_inversion(raw_model, train_cfg, dist_ctx)
    freeze_report = _freeze_for_train_mode(raw_model, train_cfg, teacher_device)
    if freeze_report is not None and is_main_process:
        print(freeze_report)
    if train_cfg.gradient_checkpointing:
        _enable_gradient_checkpointing(raw_model, train_cfg, is_main_process=is_main_process)

    model = raw_model
    if train_cfg.compile_model:
        if not hasattr(torch, "compile"):
            raise RuntimeError("compile_model=True requires torch.compile (PyTorch 2+).")
        if is_main_process:
            print("torch.compile enabled (dynamic=True).")
        model = torch.compile(raw_model, dynamic=True)
    if dist_ctx.distributed:
        model = DDP(
            model,
            device_ids=[dist_ctx.local_rank] if device.type == "cuda" else None,
            output_device=dist_ctx.local_rank if device.type == "cuda" else None,
            find_unused_parameters=bool(train_cfg.ddp_find_unused_parameters),
            broadcast_buffers=False,
        )
    return TrainingModel(raw_model=raw_model, model=model, teacher=teacher, base_init=base_init)


def build_optimization(
    raw_model: torch.nn.Module, train_cfg: TrainConfig, dist_ctx: DistributedContext
):
    """Build the optimizer over the trainable parameters and the learning-rate scheduler
    (None for a constant rate), and report them."""
    optimizer = build_optimizer(raw_model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    if dist_ctx.is_main_process:
        print(
            f"Optimizer={train_cfg.optimizer} Scheduler={train_cfg.lr_scheduler} lr={current_lr(optimizer):.3e}"
        )
        pretrained_lr = current_pretrained_text_encoder_lr(optimizer)
        if pretrained_lr is not None:
            print(
                "Pretrained text encoder "
                f"optimizer={train_cfg.pretrained_text_encoder_optimizer} "
                f"lr={pretrained_lr:.3e}."
            )
        if train_cfg.gradient_accumulation_steps > 1:
            print(
                f"Gradient accumulation enabled: steps={train_cfg.gradient_accumulation_steps} (effective global batch={train_cfg.batch_size * dist_ctx.world_size * train_cfg.gradient_accumulation_steps})."
            )
    return optimizer, scheduler


def restore_resume_state(
    resume: ResumeCheckpoint,
    *,
    training_model: TrainingModel,
    optimizer,
    scheduler,
    data: TrainingData,
    train_cfg: TrainConfig,
    dist_ctx: DistributedContext,
) -> ResumePosition:
    """Load weights, optimizer, scheduler and loader position from the resume checkpoint.

    The window sampling and ``length_repeat`` must be those of the checkpoint: the stored
    loader position counts reads of that dataset. A LoRA run has already loaded its
    adapter. Without a stored loader position the data restarts at the beginning of an
    epoch.
    """
    payload = resume.payload
    if resume.train_config["sampling"] != asdict(train_cfg.sampling):
        raise ValueError("Resume sampling configuration mismatch")
    # The restored loader position counts reads of the repeated dataset.
    if resume.train_config["length_repeat"] != train_cfg.length_repeat:
        raise ValueError("Resume objective mismatch: length_repeat")
    if not train_config_uses_lora(train_cfg):
        training_model.raw_model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    position = ResumePosition(step=int(payload["step"]))
    if scheduler is not None:
        scheduler_state = payload.get("scheduler")
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        elif position.step > 0:
            scheduler.last_step = position.step
    runtime_state = payload.get(RUNTIME_STATE_KEY)
    if isinstance(runtime_state, dict):
        position.epoch = int(runtime_state.get("sampler_epoch", 0))
        position.epochs_started = int(runtime_state.get("epoch", position.epoch))
        # The checkpoint stores the sum over ranks.
        position.cumulative_target_frames = (
            runtime_state.get("cumulative_target_frames", 0) / dist_ctx.world_size
        )
    dataloader_state = select_dataloader_state_for_rank(
        payload,
        distributed=dist_ctx.distributed,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
    )
    if dataloader_state is not None:
        data.train_dataset.epoch = position.epoch
        if data.train_sampler is not None:
            data.train_sampler.set_epoch(position.epoch)
        data.loader.load_state_dict(dataloader_state)
        position.loader_state_restored = True
        if isinstance(runtime_state, dict):
            position.epoch_step = int(runtime_state.get("epoch_step", 0))
    if dist_ctx.is_main_process:
        print(f"Resumed from step={position.step}")
        if dataloader_state is None:
            print(
                "warning: resume checkpoint has no dataloader_state; "
                "data iteration will restart at the beginning of an epoch."
            )
        else:
            print("Restored dataloader state for mid-epoch resume.")
    return position


def write_initialization_audit(raw_model: torch.nn.Module, output_dir: Path) -> None:
    """Write ``initialization.json``: which weights were copied from the base checkpoint,
    created fresh, discarded or expanded. Nothing is written for a model that was not
    initialized from a base."""
    audit = getattr(raw_model, "initialization_audit", None)
    if audit is not None:
        (output_dir / "initialization.json").write_text(json.dumps(audit, indent=2))


def check_frozen_student_matches_teacher(
    raw_model: torch.nn.Module, teacher: TextToLatentRFDiT
) -> None:
    """MeanFlow distillation feeds the teacher's encoded conditions to the student, so
    every frozen student weight must equal the teacher's."""
    teacher_params = dict(teacher.named_parameters())
    for name, parameter in raw_model.named_parameters():
        if not parameter.requires_grad and (
            name not in teacher_params
            or not torch.equal(parameter.detach().cpu(), teacher_params[name].detach().cpu())
        ):
            raise ValueError(f"Frozen student/teacher weights differ: {name}")
