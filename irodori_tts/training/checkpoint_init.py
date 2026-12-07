"""The starting weights of a run: where they come from and how a new model gets them.

A new run starts from pretrained text backbones alone, or from a base checkpoint: the file
given with ``--init-checkpoint``, or the base that a resumed LoRA adapter recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from irodori_tts.checkpoint import (
    LoadedCheckpoint,
    check_model_config_compatibility,
    normalize_checkpoint_path,
)
from irodori_tts.config import ModelConfig
from irodori_tts.initialization import (
    initialize,
    initialize_control_token_rows,
    load_base_checkpoint,
    read_source_model_config,
)
from irodori_tts.lora import resolve_lora_modules_to_save, train_config_uses_lora
from irodori_tts.tokenizer import PretrainedTextTokenizer
from irodori_tts.training.cli import RunConfig


@dataclass(frozen=True)
class RunBase:
    """The base checkpoint of a run, loaded on the CPU."""

    path: Path
    checkpoint: LoadedCheckpoint


def run_base_path(run: RunConfig) -> Path | None:
    """The checkpoint whose weights a run starts from or distills, if it has one:
    ``--init-checkpoint`` (which MeanFlow distillation sets to its teacher), the base that
    a resumed LoRA adapter recorded, or the teacher of a resumed MeanFlow run."""
    if run.init_checkpoint is not None:
        return normalize_checkpoint_path(run.init_checkpoint)
    if run.resume is None:
        return None
    if train_config_uses_lora(run.train_cfg):
        base_init = run.resume.base_init or {}
        checkpoint_path = base_init.get("checkpoint_path")
        if base_init.get("mode") == "checkpoint" and isinstance(checkpoint_path, str):
            return normalize_checkpoint_path(checkpoint_path)
    elif run.train_cfg.train_mode == "meanflow_distill":
        return normalize_checkpoint_path(run.train_cfg.teacher_checkpoint)
    return None


def load_run_base(run: RunConfig) -> RunBase | None:
    """Read the base checkpoint of a run (see :func:`run_base_path`), once for everything
    that needs it: the tokenizer source, the starting weights and the MeanFlow teacher.

    A run whose result could not be used is refused here. A LoRA adapter must be mergeable
    into this base afterwards: ``convert_checkpoint_to_safetensors.py`` requires a v5 RF
    base without a Duration Predictor that the adapter's model lacks, and a predictor that
    only the adapter's model has must be saved with the adapter. Speaker Inversion saves
    the embedding alone, so it needs the v5 model the embedding will be used with, and
    may not add a Duration Predictor to it. A resumed MeanFlow distillation reloads its
    teacher as a v5 model.
    """
    path = run_base_path(run)
    if path is None:
        return None
    checkpoint = load_base_checkpoint(path)
    uses_lora = train_config_uses_lora(run.train_cfg)
    distills = run.train_cfg.train_mode == "meanflow_distill"
    if not (uses_lora or distills or run.train_cfg.speaker_inversion_enabled):
        return RunBase(path, checkpoint)
    source_cfg, from_v41 = read_source_model_config(checkpoint.model_config)
    if distills and from_v41:
        raise ValueError(
            f"MeanFlow distillation needs a v5 teacher checkpoint, but {path} holds v4.1 "
            "weights; the checkpoints of such a run could not be resumed. Train a v5 model "
            "from the v4.1 weights first (train_mode='rf') and set its checkpoint as "
            "train.teacher_checkpoint."
        )
    if run.train_cfg.speaker_inversion_enabled and from_v41:
        raise ValueError(
            f"Speaker Inversion needs a v5 base checkpoint, but {path} holds v4.1 weights; "
            "the embedding would be trained against a v5 model initialized from them that "
            "is never saved. Train a v5 model from the v4.1 weights first (train_mode='rf') "
            "and pass its checkpoint as --init-checkpoint."
        )
    if (
        run.train_cfg.speaker_inversion_enabled
        and run.model_cfg.use_duration_predictor
        and not source_cfg.use_duration_predictor
    ):
        raise ValueError(
            f"The base checkpoint {path} has no Duration Predictor, but "
            "model.use_duration_predictor is true; Speaker Inversion would build an "
            "untrained predictor that stays frozen and is never saved. Set "
            "model.use_duration_predictor to match the base checkpoint (false)."
        )
    if uses_lora:
        if from_v41:
            raise ValueError(
                f"LoRA training needs a v5 base checkpoint, but {path} holds v4.1 weights; an "
                "adapter trained on them could not be merged or exported. Train a v5 model "
                "from the v4.1 weights first (train_mode='rf' without LoRA) and pass its "
                "checkpoint as --init-checkpoint."
            )
        if source_cfg.flow_parameterization != "rf_velocity":
            raise ValueError(
                f"LoRA training needs an RF base checkpoint, but {path} holds a MeanFlow "
                f"model (flow_parameterization={source_cfg.flow_parameterization!r}); "
                "MeanFlow weights cannot initialize a run."
            )
        if source_cfg.use_duration_predictor and not run.model_cfg.use_duration_predictor:
            raise ValueError(
                f"The base checkpoint {path} has a Duration Predictor, but "
                "model.use_duration_predictor is false; an adapter trained this way could "
                "not be merged into its base. Set model.use_duration_predictor: true and "
                "the duration_* settings of the base checkpoint."
            )
        if run.model_cfg.use_duration_predictor and not source_cfg.use_duration_predictor:
            saved = resolve_lora_modules_to_save(
                run.train_cfg.lora_modules_to_save, use_duration_predictor=True
            )
            if "duration_predictor" not in (saved or []):
                raise ValueError(
                    f"The base checkpoint {path} has no Duration Predictor, and "
                    f"lora_modules_to_save={run.train_cfg.lora_modules_to_save!r} would not "
                    "save the one model.use_duration_predictor adds; the adapter could not "
                    "be merged into its base. Set lora_modules_to_save: auto (or list "
                    "duration_predictor), or set model.use_duration_predictor: false."
                )
    return RunBase(path, checkpoint)


def resolve_special_token_init(
    mapping: dict[str, list[str]] | None,
    special_tokens: tuple[str, ...],
    tokenizer: PretrainedTextTokenizer,
    base_vocab_size: int,
) -> list[list[int] | None] | None:
    """Vocabulary ids that initialize each text control token (None: mean of all rows)."""
    if not mapping:
        return None
    unknown = sorted(set(mapping) - set(special_tokens))
    if unknown:
        raise ValueError(f"special_token_init names tokens that are not control tokens: {unknown}")
    hf_tokenizer = tokenizer.tokenizer
    vocabulary = hf_tokenizer.get_vocab()
    sources: list[list[int] | None] = []
    for token in special_tokens:
        names = mapping.get(token)
        if names is None:
            sources.append(None)
            continue
        if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
            raise ValueError(f"special_token_init[{token!r}] must be a nonempty list of tokens")
        ids = []
        for name in names:
            index = vocabulary.get(name)
            if index is None or index >= base_vocab_size:
                raise ValueError(
                    f"special_token_init[{token!r}]: {name!r} is not a single token of the "
                    "base vocabulary"
                )
            ids.append(int(index))
        sources.append(ids)
    return sources


def apply_base_initialization(
    raw_model: torch.nn.Module,
    *,
    model_cfg: ModelConfig,
    base_init: dict | None,
    is_main_process: bool,
    reset_duration: bool = False,
    allow_new_tokens: bool = False,
    preloaded_checkpoint: LoadedCheckpoint | None = None,
    new_row_sources: list[list[int] | None] | None = None,
) -> None:
    """Give a newly built model its starting weights.

    Without ``base_init`` the model keeps the pretrained backbones it was built with, and
    ``new_row_sources`` (see :func:`resolve_special_token_init`) initializes the embedding
    rows of the appended control tokens. With ``base_init`` (``{"mode": "checkpoint",
    "checkpoint_path": ...}``) the weights come from that checkpoint, a v5 one or the v4.1
    weights, through :func:`irodori_tts.initialization.initialize`; ``preloaded_checkpoint``
    is the content of that file as :func:`load_run_base` returned it, which is where a base
    that the run cannot use is refused. ``reset_duration`` keeps the Duration
    Predictor fresh. A base with other control tokens is accepted only with
    ``allow_new_tokens`` (full RF training).

    What was copied, created and discarded is left in ``raw_model.initialization_audit``.
    """
    mode = None if base_init is None else base_init.get("mode")
    if mode is None:
        if is_main_process:
            print(
                "Using trainable pretrained text encoder with "
                f"condition projector(s): {model_cfg.text_tokenizer_repo}"
            )
        copied_rows = (
            raw_model.source_vocab_size if model_cfg.text_special_tokens_resolved else None
        )
        if new_row_sources is not None and copied_rows != model_cfg.text_vocab_size_resolved:
            if copied_rows != model_cfg.text_vocab_size:
                raise ValueError("Pretrained embedding size does not match the base vocabulary")
            # Text and captions use the same base vocabulary. Each table
            # supplies its own source weights, just as in checkpoint migration.
            weights = dict(raw_model.named_parameters())
            raw_model.initialization_audit = {
                "expanded": [
                    initialize_control_token_rows(
                        key, weights[key], weights[key][:copied_rows], new_row_sources
                    )
                    for key in sorted(raw_model.condition_token_embedding_keys())
                ],
            }
        return
    if mode != "checkpoint":
        raise ValueError(f"Unsupported base_init mode: {mode!r}")

    checkpoint_path = base_init.get("checkpoint_path")
    if not isinstance(checkpoint_path, str) or not checkpoint_path:
        raise ValueError("LoRA checkpoint metadata is missing base_init.checkpoint_path.")
    init_path = normalize_checkpoint_path(checkpoint_path)
    if preloaded_checkpoint is None:
        raise ValueError("base_init requires the loaded base checkpoint (preloaded_checkpoint).")
    base = preloaded_checkpoint
    source_cfg, _ = read_source_model_config(base.model_config)
    if (
        source_cfg.text_special_tokens_resolved != model_cfg.text_special_tokens_resolved
        and not allow_new_tokens
    ):
        raise ValueError(
            "Adding text tokens requires full RF training first; "
            "Duration, MeanFlow, LoRA and Speaker Inversion must use a base "
            "checkpoint with the same text_special_tokens."
        )
    # initialize() audits append-only vocabulary growth. Resume uses
    # the unmodified config comparison and forbids any ID changes.
    comparison_cfg = replace(model_cfg, text_special_tokens=list(source_cfg.text_special_tokens))
    check_model_config_compatibility(init_path, source_cfg, comparison_cfg)

    audit = initialize(
        raw_model,
        {"model": base.state, "model_config": base.model_config},
        reset_duration=reset_duration,
        new_row_sources=new_row_sources,
    )
    raw_model.initialization_audit = audit
    if is_main_process:
        print(
            f"Checkpoint migration: copied={len(audit['copied'])} fresh={len(audit['fresh'])} discarded={len(audit['discarded'])}"
        )
