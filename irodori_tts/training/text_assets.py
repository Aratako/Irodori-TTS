"""The text tokenizer of a run and where it comes from.

Text, voice captions and style captions share one tokenizer. It is loaded from the
Hugging Face repository named in the model config, or, when the run starts from a
checkpoint that was exported together with its tokenizer, from that directory, so that such
a run needs no network access.
"""

from __future__ import annotations

from pathlib import Path

import torch.distributed as dist

from irodori_tts.checkpoint import build_tokenizer, find_bundled_tokenizer
from irodori_tts.lora import train_config_uses_lora
from irodori_tts.tokenizer import PretrainedTextTokenizer
from irodori_tts.training.checkpoint_init import RunBase
from irodori_tts.training.cli import RunConfig
from irodori_tts.training.distributed import DistributedContext


def find_run_tokenizer_dir(run: RunConfig, base: RunBase | None) -> Path | None:
    """The tokenizer directory exported with the checkpoint the run starts from, or None
    to read the tokenizer repository of the model config.

    MeanFlow distillation follows its teacher checkpoint (``base``). Other runs follow the
    checkpoint they start from, the base checkpoint or else the ``--resume`` checkpoint,
    when it is a self-contained export: a tokenizer directory beside the file and a text
    encoder config stored in it.
    """
    if run.train_cfg.train_mode == "meanflow_distill":
        tokenizer_dir = find_bundled_tokenizer(base.path, search_parent_dir=True)
        if tokenizer_dir is not None and base.checkpoint.text_encoder_config is None:
            raise ValueError(
                "Bundled tokenizer was found, but the MeanFlow teacher checkpoint has no "
                "embedded text encoder config."
            )
        return tokenizer_dir
    if base is not None:
        checkpoint, text_encoder_config = base.path, base.checkpoint.text_encoder_config
    elif run.resume is not None and not train_config_uses_lora(run.train_cfg):
        # (A LoRA adapter directory holds no tokenizer; its base checkpoint may.)
        checkpoint, text_encoder_config = run.resume.path, run.resume.text_encoder_config
    else:
        return None
    # Only a tokenizer exported for this very file marks it as a self-contained export.
    tokenizer_dir = find_bundled_tokenizer(checkpoint, search_parent_dir=False)
    return tokenizer_dir if text_encoder_config is not None else None


def load_text_tokenizer(
    run: RunConfig, base: RunBase | None, dist_ctx: DistributedContext
) -> PretrainedTextTokenizer:
    """Load the tokenizer of the run on this rank and report it.

    With DDP, rank 0 loads first and may download; the other ranks wait for it and then
    read the local cache only.
    """
    model_cfg = run.model_cfg
    tokenizer_dir = find_run_tokenizer_dir(run, base)

    def load(local_files_only: bool) -> PretrainedTextTokenizer:
        return build_tokenizer(
            model_cfg, tokenizer_dir=tokenizer_dir, local_files_only=local_files_only
        )

    if dist_ctx.is_main_process:
        tokenizer = load(False)
    if dist_ctx.distributed:
        dist.barrier()
    if not dist_ctx.is_main_process:
        tokenizer = load(True)
    if dist_ctx.distributed:
        dist.barrier()
    if dist_ctx.is_main_process:
        print(
            f"Text tokenizer={tokenizer_dir or model_cfg.text_tokenizer_repo} "
            f"vocab={tokenizer.vocab_size} add_bos={model_cfg.text_add_bos} "
            "padding_side=right."
        )
    return tokenizer
