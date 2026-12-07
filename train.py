#!/usr/bin/env python3
"""Train Irodori-TTS: ``python train.py --config configs/<recipe>.yaml [options]``.

This file is the entry point only; the steps it calls live in :mod:`irodori_tts.training`.
"""

from __future__ import annotations

import argparse
import contextlib
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist

from irodori_tts.config import ModelConfig, TrainConfig, dump_configs
from irodori_tts.progress import TrainProgress
from irodori_tts.training.checkpoint_init import load_run_base
from irodori_tts.training.checkpoints import CheckpointRetention
from irodori_tts.training.cli import load_run_config, parse_args
from irodori_tts.training.config_checks import (
    configure_tf32,
    resolve_mode_settings,
    resolve_precision,
    validate_run_config,
)
from irodori_tts.training.data import build_training_data
from irodori_tts.training.distributed import DistributedContext, setup_distributed
from irodori_tts.training.loop import Trainer
from irodori_tts.training.model_setup import (
    ResumePosition,
    build_optimization,
    build_training_model,
    check_frozen_student_matches_teacher,
    restore_resume_state,
    write_initialization_audit,
)
from irodori_tts.training.text_assets import load_text_tokenizer


def set_seed(seed: int) -> None:
    """Seed the Python and torch generators of this process."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_wandb(model_cfg: ModelConfig, train_cfg: TrainConfig, output_dir: Path):
    """Start the Weights & Biases run of the main process."""
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging is enabled, but `wandb` is not installed. "
            "Install it with `pip install wandb`."
        ) from exc
    wandb_run = wandb.init(
        project=train_cfg.wandb_project,
        entity=train_cfg.wandb_entity,
        name=train_cfg.wandb_run_name,
        mode=train_cfg.wandb_mode,
        dir=str(output_dir),
        config={
            "model": asdict(model_cfg),
            "train": asdict(train_cfg),
            "script": "train.py",
        },
    )
    print(
        f"W&B enabled: project={train_cfg.wandb_project} mode={train_cfg.wandb_mode} run={wandb_run.name if wandb_run is not None else train_cfg.wandb_run_name}"
    )
    return wandb_run


def progress_description(train_cfg: TrainConfig) -> str:
    """Title of the progress bar."""
    if train_cfg.train_mode == "duration_only":
        return "Train Duration"
    if train_cfg.train_mode == "meanflow_distill":
        return "Train MeanFlow"
    return "Train RF"


def run_training(
    args: argparse.Namespace, dist_ctx: DistributedContext, cleanup: contextlib.ExitStack
) -> None:
    """Run the training that ``args`` describes on this process. What it opens (the W&B
    run, the progress bar) is registered with ``cleanup``."""
    is_main_process = dist_ctx.is_main_process
    device = dist_ctx.device

    # 1. Configuration: file, command line and resume checkpoint; then everything that
    #    can be checked before a model or a dataset exists, the base checkpoint included.
    run = load_run_config(args, is_main_process=is_main_process)
    set_seed(run.train_cfg.seed + dist_ctx.rank)
    run = resolve_mode_settings(run)
    for warning in validate_run_config(run):
        if is_main_process:
            print(warning)
    train_cfg = resolve_precision(run.train_cfg, device, is_main_process=is_main_process)
    run = replace(run, train_cfg=train_cfg)
    model_cfg = run.model_cfg
    configure_tf32(train_cfg, device, is_main_process=is_main_process)
    base = load_run_base(run)

    output_dir = Path(train_cfg.output_dir)
    if is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        dump_configs(output_dir / "config.json", model_cfg, train_cfg)
        print(f"Compute precision={train_cfg.precision} (weights/optimizer states kept in fp32).")
    if dist_ctx.distributed:
        dist.barrier()
    if is_main_process and dist_ctx.distributed:
        print(f"DDP enabled: world_size={dist_ctx.world_size} (local_rank={dist_ctx.local_rank})")
    wandb_run = None
    if train_cfg.wandb_enabled and is_main_process:
        wandb_run = init_wandb(model_cfg, train_cfg, output_dir)
        cleanup.callback(wandb_run.finish)

    # 2. Data.
    tokenizer = load_text_tokenizer(run, base, dist_ctx)
    data = build_training_data(model_cfg, train_cfg, tokenizer, dist_ctx)
    retention = CheckpointRetention(
        output_dir,
        train_cfg,
        has_validation=data.valid_loader is not None and train_cfg.valid_every > 0,
        is_main_process=is_main_process,
    )

    # 3. Model, optimizer and, with --resume, the state of the interrupted run.
    training_model = build_training_model(run, tokenizer, dist_ctx, base)
    # The model holds its own copy of the weights.
    del base
    optimizer, scheduler = build_optimization(training_model.raw_model, train_cfg, dist_ctx)
    start = ResumePosition()
    if run.resume is not None:
        start = restore_resume_state(
            run.resume,
            training_model=training_model,
            optimizer=optimizer,
            scheduler=scheduler,
            data=data,
            train_cfg=train_cfg,
            dist_ctx=dist_ctx,
        )
    if is_main_process:
        write_initialization_audit(training_model.raw_model, output_dir)
    if training_model.teacher is not None:
        check_frozen_student_matches_teacher(training_model.raw_model, training_model.teacher)

    # 4. Training.
    progress = TrainProgress(
        max_steps=train_cfg.max_steps,
        start_step=start.step,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
        enabled=train_cfg.progress,
        show_all_ranks=train_cfg.progress_all_ranks,
        description=progress_description(train_cfg),
    )
    cleanup.callback(progress.close)
    Trainer(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        training_model=training_model,
        optimizer=optimizer,
        scheduler=scheduler,
        data=data,
        dist_ctx=dist_ctx,
        output_dir=output_dir,
        retention=retention,
        start=start,
        progress=progress,
        wandb_run=wandb_run,
    ).train()


def _destroy_process_group() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    dist_ctx: DistributedContext = setup_distributed(args.device)
    # Closes what the run opened, in reverse order, whether it finishes or fails, during
    # setup too: the progress bar, the W&B run, the DDP process group.
    with contextlib.ExitStack() as cleanup:
        if dist_ctx.distributed:
            cleanup.callback(_destroy_process_group)
        run_training(args, dist_ctx, cleanup)


if __name__ == "__main__":
    main()
