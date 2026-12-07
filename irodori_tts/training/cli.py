"""Command line of ``train.py`` and the run configuration it resolves to.

The YAML config supplies the ``model``, ``train`` and ``sampling`` sections; an option
given on the command line replaces one ``train`` key; ``--resume`` adds the configs stored
in the checkpoint. The result is a :class:`RunConfig`, still unchecked: see
:mod:`irodori_tts.training.config_checks`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from irodori_tts.checkpoint import load_torch_payload
from irodori_tts.config import (
    ModelConfig,
    SamplingConfig,
    TrainConfig,
    load_config_yaml,
    merge_dataclass_overrides,
)
from irodori_tts.lora import (
    LORA_BIAS_MODES,
    LORA_TARGET_PRESETS,
    LORA_TRAIN_CONFIG_FIELDS,
    LORA_TRAINER_STATE_NAME,
)

TRAIN_MODES = {"rf", "duration_only", "meanflow_distill"}
WANDB_MODES = {"online", "offline", "disabled"}


def build_parser() -> argparse.ArgumentParser:
    """The ``train.py`` options. Every option that overrides a config key has the name of
    its ``TrainConfig`` field as destination and no default of its own."""
    parser = argparse.ArgumentParser(
        description="Train Irodori-TTS.",
        # An abbreviation or a misspelt option must not silently select another option.
        allow_abbrev=False,
        epilog=(
            "Except for --config, --device, --resume and --init-checkpoint, an option overrides "
            "one key of the `train` section of the config (the key of the same name; --lr: "
            "learning_rate, --manifest: manifest_path, --tf32: allow_tf32, --progress-all: "
            "progress_all_ranks, --speaker-inversion / --lora / --wandb: *_enabled). "
            "An omitted option leaves the config value unchanged."
        ),
    )
    parser.add_argument(
        "--config",
        required=True,
        help="YAML config with the `model`, `train` and `sampling` sections.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume full training state from a training checkpoint (.pt or LoRA checkpoint dir).",
    )
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help=(
            "Initialize model weights from a checkpoint (.pt or .safetensors) and start a new run "
            "with fresh optimizer / scheduler state."
        ),
    )
    parser.add_argument(
        "--manifest",
        "--manifest-path",
        dest="manifest_path",
        default=None,
        help=(
            "JSONL manifest with text, latent_path and num_frames (optional voice_captions, "
            "style_captions, and speaker_id for reference sampling)."
        ),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default=None,
        help=(
            "Compute precision for model forward pass. "
            "Model weights and optimizer states remain FP32."
        ),
    )
    parser.add_argument(
        "--tf32",
        dest="allow_tf32",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable TF32 matmul/cuDNN kernels on CUDA for speed.",
    )
    parser.add_argument(
        "--compile-model",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable torch.compile for the training model.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable activation checkpointing on diffusion blocks to reduce memory.",
    )
    parser.add_argument(
        "--train-mode",
        choices=sorted(TRAIN_MODES),
        default=None,
        help=(
            "Training objective: rf runs DiT/RF training; meanflow_distill distills a "
            "frozen RF teacher; duration_only trains only the duration predictor."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help=(
            "Number of micro-batches to accumulate before optimizer.step(). "
            "1 disables accumulation."
        ),
    )
    parser.add_argument(
        "--max-text-len",
        type=int,
        default=None,
        help="Token limit of the text; longer texts are an error (nothing is truncated).",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", dest="learning_rate", type=float, default=None)
    parser.add_argument(
        "--pretrained-text-encoder-learning-rate",
        type=float,
        default=None,
        help=(
            "Learning rate for a trainable pretrained text/caption backbone. "
            "The main scheduler multiplier is applied to this LR as well."
        ),
    )
    parser.add_argument(
        "--pretrained-text-encoder-optimizer",
        choices=["adamw", "muon"],
        default=None,
        help=(
            "Optimizer for trainable pretrained text/caption backbone matrices. "
            "Embedding, norm, and bias parameters remain on AdamW."
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    parser.add_argument("--adam-beta1", type=float, default=None)
    parser.add_argument("--adam-beta2", type=float, default=None)
    parser.add_argument("--adam-eps", type=float, default=None)
    parser.add_argument("--muon-momentum", type=float, default=None)
    parser.add_argument("--lr-scheduler", choices=["none", "cosine", "wsd"], default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--stable-steps", type=int, default=None)
    parser.add_argument("--min-lr-scale", type=float, default=None)
    parser.add_argument(
        "--ref-min-seconds",
        type=float,
        default=None,
        help=(
            "Minimum reference-audio length (seconds) sampled per training step "
            "when concatenating same-speaker clips to build a long reference."
        ),
    )
    parser.add_argument(
        "--ref-max-seconds",
        type=float,
        default=None,
        help=(
            "Maximum reference-audio length (seconds). Concat is capped here, "
            "and the sampled target length is drawn from [min, max]."
        ),
    )
    parser.add_argument("--duration-loss-weight", type=float, default=None)
    parser.add_argument("--duration-speaker-dropout", type=float, default=None)
    parser.add_argument("--duration-voice-dropout", type=float, default=None)
    parser.add_argument("--duration-style-dropout", type=float, default=None)
    parser.add_argument("--duration-huber-delta", type=float, default=None)
    parser.add_argument(
        "--text-condition-dropout",
        type=float,
        default=None,
        help="Probability of dropping text conditioning during training.",
    )
    parser.add_argument(
        "--tag-dropout",
        type=float,
        default=None,
        help="Probability of removing all annotation tags from a training text.",
    )
    parser.add_argument(
        "--speaker-condition-dropout",
        type=float,
        default=None,
        help="Probability of dropping speaker/reference conditioning during training.",
    )
    parser.add_argument(
        "--speaker-inversion",
        dest="speaker_inversion_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train only learned speaker inversion embedding tokens.",
    )
    parser.add_argument(
        "--speaker-inversion-tokens",
        type=int,
        default=None,
        help="Number of learned Speaker Inversion tokens.",
    )
    parser.add_argument(
        "--speaker-inversion-init-std",
        type=float,
        default=None,
        help="Stddev for random Speaker Inversion token initialization.",
    )
    parser.add_argument(
        "--speaker-inversion-init-embedding",
        default=None,
        help=("Optional existing Speaker Inversion .speaker.safetensors file to continue from."),
    )
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument(
        "--checkpoint-best-n",
        type=int,
        default=None,
        help=(
            "Keep up to N best validation-loss checkpoints in addition to latest. "
            "When validation is disabled, keeps latest N+1 periodic checkpoints. "
            "Set 0 to disable checkpoint-count limiting."
        ),
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=None,
        help=("Split ratio for validation set from the single manifest. 0 disables validation."),
    )
    parser.add_argument(
        "--valid-every",
        type=int,
        default=None,
        help=("Run validation every N training steps. Set <=0 to disable validation."),
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable tqdm progress bar.",
    )
    parser.add_argument(
        "--progress-all",
        dest="progress_all_ranks",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show tqdm progress bars for all ranks in DDP mode (default: rank0 only).",
    )
    parser.add_argument(
        "--wandb",
        dest="wandb_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Weights & Biases logging.",
    )
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="Weights & Biases project name.",
    )
    parser.add_argument(
        "--wandb-entity",
        default=None,
        help="Weights & Biases entity/team name.",
    )
    parser.add_argument(
        "--wandb-run-name",
        default=None,
        help="Weights & Biases run name.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=sorted(WANDB_MODES),
        default=None,
        help="Weights & Biases mode.",
    )
    parser.add_argument(
        "--lora",
        dest="lora_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable PEFT LoRA fine-tuning.",
    )
    parser.add_argument("--lora-r", type=int, default=None, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha scaling.")
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=None,
        help="LoRA dropout probability.",
    )
    parser.add_argument(
        "--lora-bias",
        choices=LORA_BIAS_MODES,
        default=None,
        help="Biases trained beside the LoRA weights.",
    )
    parser.add_argument(
        "--lora-target-modules",
        default=None,
        help=(
            "LoRA target preset, regex, or comma-separated module suffix list. "
            f"Presets: {', '.join(sorted(LORA_TARGET_PRESETS))}."
        ),
    )
    parser.add_argument(
        "--lora-modules-to-save",
        default=None,
        help=(
            "Comma-separated full modules to keep trainable and save inside the LoRA adapter. "
            "Use 'auto' to save duration_predictor for duration-enabled models, or 'none' to disable."
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--ddp-find-unused-parameters",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "DDP find_unused_parameters. Needed when a conditional branch "
            "(e.g. speaker/text conditioning) may be fully masked on one rank in some steps."
        ),
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line (``sys.argv`` by default)."""
    args = build_parser().parse_args(argv)
    if args.resume is not None and Path(args.resume).suffix.lower() == ".safetensors":
        raise ValueError(
            "--resume expects a training checkpoint (.pt or LoRA checkpoint dir). "
            "Use --init-checkpoint for inference-only .safetensors weights."
        )
    return args


@dataclass(frozen=True)
class ResumeCheckpoint:
    """The training checkpoint given with ``--resume``, loaded on the CPU."""

    path: Path
    # Everything the checkpoint holds: weights, optimizer and scheduler state, step,
    # loader position.
    payload: dict
    model_config: dict
    train_config: dict
    # Base checkpoint of a LoRA run (``{"mode": "checkpoint", "checkpoint_path": ...}``).
    base_init: dict | None
    text_encoder_config: dict | None


@dataclass(frozen=True)
class RunConfig:
    """What a run was asked to do."""

    model_cfg: ModelConfig
    train_cfg: TrainConfig
    # Path given with --init-checkpoint (weights only; optimizer and step start fresh).
    init_checkpoint: str | None
    resume: ResumeCheckpoint | None
    # The config file or the command line names the optimizer (it is not the default).
    optimizer_explicit: bool


def _read_resume_checkpoint(path: Path) -> ResumeCheckpoint:
    """Load a ``.pt`` training checkpoint, or the trainer state of a LoRA adapter directory."""
    payload = load_torch_payload(path / LORA_TRAINER_STATE_NAME if path.is_dir() else path)
    model_config = payload.get("model_config")
    train_config = payload.get("train_config")
    for name, value in (("model_config", model_config), ("train_config", train_config)):
        if not isinstance(value, dict):
            raise ValueError(
                f"Resume checkpoint has no {name}: {path}. --resume needs a training "
                "checkpoint written by train.py (.pt or LoRA checkpoint dir)."
            )
    base_init = payload.get("base_init")
    if base_init is not None and not isinstance(base_init, dict):
        raise ValueError("Resume checkpoint base_init must be a dictionary when present.")
    text_encoder_config = payload.get("text_encoder_config")
    if text_encoder_config is not None and not isinstance(text_encoder_config, dict):
        raise ValueError("Resume checkpoint text_encoder_config must be a dictionary when present.")
    return ResumeCheckpoint(
        path=path,
        payload=payload,
        model_config=model_config,
        train_config=train_config,
        base_init=base_init,
        text_encoder_config=text_encoder_config,
    )


def load_run_config(args: argparse.Namespace, *, is_main_process: bool) -> RunConfig:
    """Read the config file, apply the command-line overrides and load the resume
    checkpoint.

    A resumed LoRA run takes its adapter settings from the checkpoint unless the config or
    the command line names them, in which case they must agree.
    """
    exp_cfg = load_config_yaml(args.config)
    unknown_root = sorted(set(exp_cfg) - {"model", "train", "sampling"})
    if unknown_root:
        raise ValueError(f"Unknown top-level config keys: {unknown_root}")
    if is_main_process:
        print(f"Loaded config: {args.config}")
    model_cfg = merge_dataclass_overrides(ModelConfig(), exp_cfg.get("model"), section="model")
    train_section = exp_cfg.get("train")
    if isinstance(train_section, dict) and "sampling" in train_section:
        raise ValueError("Set sampling in the top-level 'sampling' section, not in 'train'.")
    train_cfg = merge_dataclass_overrides(TrainConfig(), train_section, section="train")
    sampling = merge_dataclass_overrides(
        SamplingConfig(), exp_cfg.get("sampling"), section="sampling"
    )
    train_cfg = replace(train_cfg, sampling=sampling)
    # Options that were given replace the config values; their names are TrainConfig fields.
    cli_overrides = {
        name: value
        for name, value in vars(args).items()
        if value is not None and name in TrainConfig.__dataclass_fields__
    }
    train_cfg = replace(train_cfg, **cli_overrides)
    if not train_cfg.manifest_path:
        raise ValueError("A manifest is required in the config or --manifest")

    resume = None
    if args.resume is not None:
        resume = _read_resume_checkpoint(Path(args.resume).expanduser())
        train_cfg = _restore_resume_lora_config(
            train_cfg,
            resume_train_cfg=resume.train_config,
            args=args,
            exp_cfg=exp_cfg,
        )
    return RunConfig(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        init_checkpoint=args.init_checkpoint,
        resume=resume,
        optimizer_explicit=(
            args.optimizer is not None
            or (isinstance(train_section, dict) and "optimizer" in train_section)
        ),
    )


def _restore_resume_lora_config(
    train_cfg: TrainConfig,
    *,
    resume_train_cfg: dict,
    args: argparse.Namespace,
    exp_cfg: dict,
) -> TrainConfig:
    train_overrides = exp_cfg.get("train", {})
    if not isinstance(train_overrides, dict):
        train_overrides = {}

    updates: dict[str, object] = {}
    for field in LORA_TRAIN_CONFIG_FIELDS:
        if field not in resume_train_cfg:
            continue
        explicit = getattr(args, field) is not None or field in train_overrides
        current_value = getattr(train_cfg, field)
        resume_value = resume_train_cfg[field]
        if explicit:
            if current_value != resume_value:
                raise ValueError(
                    f"Resume checkpoint expects train.{field}={resume_value!r}, "
                    f"but current config requests {current_value!r}."
                )
            continue
        updates[field] = resume_value

    if updates:
        train_cfg = replace(train_cfg, **updates)
    return train_cfg
