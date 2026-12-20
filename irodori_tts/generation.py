"""Latent generation for a batch of rows: encode the conditions and each row's preceding
audio, then run the sampler that fits the model (RF with guidance, or MeanFlow)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from .conditions import Conditions
from .config import SamplingConfig
from .dataset import pad_latents
from .guidance import CfgGuidance
from .meanflow import sample_euler_meanflow
from .model import TextToLatentRFDiT
from .rf import draw_initial_noise, sample_euler_rf_cfg
from .velocity_graphs import VelocityGraphs


def _crop_histories(
    batch: Mapping[str, torch.Tensor],
    lengths: Sequence[int],
    *,
    max_prefix_frames: int,
    max_clip_frames: int,
) -> list[torch.Tensor]:
    """Each row's most recent preceding audio, (frames, latent_dim), cropped so that
    history and target together stay within the training clip length."""
    prefixes = [
        x[m][-max_prefix_frames:]
        for x, m in zip(batch["prefix_latent"], batch["prefix_mask"], strict=False)
    ]
    elapsed = batch["target_start"]
    if any(int(start) < len(p) for start, p in zip(elapsed, prefixes, strict=False)):
        raise ValueError("Original audio length is shorter than supplied prefix")
    # A shorter target leaves room for more history. Crop only the encoder input.
    return [
        history[max(0, len(history) - (max_clip_frames - count)) :]
        for history, count in zip(prefixes, lengths, strict=True)
    ]


def generate_latents(
    model: TextToLatentRFDiT,
    batch: Mapping[str, torch.Tensor],
    total_frames: int | Sequence[int],
    *,
    conditions: Conditions | None = None,
    velocity_graphs: VelocityGraphs | None = None,
    has_history: bool = True,
    seed: int | Sequence[int] = 0,
    num_steps: int = 40,
    max_prefix_frames: int = SamplingConfig.max_prefix_frames,
    max_clip_frames: int = SamplingConfig.max_clip_frames,
    use_context_kv_cache: bool = True,
    guidance: CfgGuidance | None = None,
    speaker_uncond_mode: str = "mask",
    rf_options: Mapping[str, Any] | None = None,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Generate every row in one pass with the ordinary RF/MF sampler.

    ``batch`` is a collated batch (see ``model.encode_conditions``) of requests and
    candidates; every row keeps its own length (``total_frames``, in frames) and its own
    seed (``seed``; an int gives row i the seed ``seed + 100000 * i``). A row with
    continuation audio (``prefix_latent`` / ``prefix_mask``) is conditioned on its most
    recent history, cropped to ``max_prefix_frames`` and so that history and target
    together stay within ``max_clip_frames``, the training clip length.

    ``untagged_ids`` / ``untagged_mask`` in the batch are the transcripts without tags
    (empty mask for rows without tags); they are encoded when the guidance needs a tag
    branch. ``guidance``, ``speaker_uncond_mode`` and ``rf_options`` (further keyword
    arguments of ``rf.sample_euler_rf_cfg``) apply to RF models only. ``*_drop`` row masks
    in the batch remove a condition from their rows (``Conditions.drop_rows``); a row
    whose text is dropped gets no tag branch.

    When supplied, ``conditions`` holds the same batch encoded without the prefix,
    before condition dropout. The runtime sets ``has_history=False`` only for batches
    without continuation audio, which already have a masked placeholder prefix.

    Returns latents (B, max(total_frames), latent_dim), zero beyond each row's length.
    """
    bsz = batch["text_ids"].shape[0]
    lengths = (
        [int(total_frames)] * bsz
        if isinstance(total_frames, int)
        else [int(n) for n in total_frames]
    )
    seeds = [int(seed) + i * 100000 for i in range(bsz)] if isinstance(seed, int) else list(seed)
    if len(lengths) != bsz or len(seeds) != bsz or min(*lengths, max_prefix_frames, num_steps) <= 0:
        raise ValueError("Positive lengths/steps and one seed/length per row required")
    if max(lengths) > max_clip_frames:
        raise ValueError(
            f"Target of {max(lengths)} frames exceeds the one-pass limit of {max_clip_frames}"
        )
    device = model.device
    meanflow = model.cfg.flow_parameterization == "meanflow"
    guidance = CfgGuidance() if guidance is None else guidance
    with torch.inference_mode():
        if conditions is None:
            conditions = model.encode_conditions(batch, include_prefix=False)
        conditions = conditions.drop_rows(batch)
        # Re-encode only the changed transcripts. Align text widths for packed CFG
        # even if retokenization grows a sequence.
        untagged_mask = batch.get("untagged_mask")
        tag_rows = untagged_mask.any(1) if untagged_mask is not None else None
        if tag_rows is not None and batch.get("text_drop") is not None:
            # A row without text has no tags to guide either.
            tag_rows = tag_rows & ~batch["text_drop"].to(tag_rows.device)
        untagged = None
        if tag_rows is not None and tag_rows.any() and not meanflow and guidance.needs_tag_branch:
            conditions, state, mask = model.encode_untagged_text(
                conditions, batch["untagged_ids"], untagged_mask, tag_rows
            )
            # Empty masks identify rows that need no tag-drop velocity.
            text = torch.zeros_like(conditions.text)
            text_mask = torch.zeros_like(conditions.text_mask)
            text[tag_rows], text_mask[tag_rows] = state, mask
            untagged = (text, text_mask)

        if has_history:
            histories = _crop_histories(
                batch, lengths, max_prefix_frames=max_prefix_frames, max_clip_frames=max_clip_frames
            )
            history, history_mask = pad_latents(histories)
            prefix, prefix_mask, prefix_positions, target_start = model.encode_prefix(
                history.to(device), history_mask.to(device)
            )
            conditions = replace(
                conditions,
                prefix=prefix,
                prefix_mask=prefix_mask,
                prefix_positions=prefix_positions,
                target_start=target_start,
            )

        width = max(lengths)
        latent_mask = (
            torch.arange(width, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
        )
        common: dict[str, Any] = {
            "num_steps": num_steps,
            "use_context_kv_cache": use_context_kv_cache,
        }
        if velocity_graphs is not None:
            common["velocity_graphs"] = velocity_graphs
        if step_callback is not None:
            common["step_callback"] = step_callback
        if str(speaker_uncond_mode).strip().lower() == "noise" and not meanflow:
            # The speaker noise comes from the same stream as the initial noise, so the
            # sampler draws both, from the first row's seed.
            common["seed"] = seeds[0]
        else:
            common["initial_noise"] = pad_latents(
                [
                    draw_initial_noise(
                        seeds[i], (1, n, model.cfg.latent_dim), device=device, dtype=model.dtype
                    )[0][0]
                    for i, n in enumerate(lengths)
                ]
            )[0]
        if meanflow:
            x = sample_euler_meanflow(model, conditions, latent_mask, **common)
        else:
            x = sample_euler_rf_cfg(
                model,
                conditions,
                latent_mask,
                guidance=guidance,
                speaker_uncond_mode=speaker_uncond_mode,
                untagged_text=untagged,
                **common,
                **dict(rf_options or {}),
            )
        result = x.new_zeros(bsz, width, model.cfg.latent_dim)
        for i, n in enumerate(lengths):
            result[i, :n] = x[i, :n]
        return result
