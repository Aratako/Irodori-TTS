"""Per-row choice of the speaker identity source and dropout of the conditions.

A training row has up to four conditions: the text, a reference latent (config and CLI:
``speaker``), a voice caption and a style caption. :func:`draw_condition_dropout` decides
per row which of them the model sees and records the decision as boolean ``*_drop`` masks
in the batch; the model applies them (``Conditions.drop_rows``).
"""

from __future__ import annotations

import torch

from irodori_tts.config import TrainConfig
from irodori_tts.training.data import move_batch_to_device

# Counters of :func:`condition_usage_totals`, in tensor order.
CONDITION_USAGE_KEYS = (
    "voice_missing",
    "style_missing",
    "voice_random_drop",
    "style_random_drop",
    "voice_style",
    "voice_no_style",
    "no_voice_style",
    "no_voice_no_style",
    "tag_dropped",
    "identity_voice",
    "identity_reference",
    "identity_none",
    "samples",
)


def draw_condition_dropout(
    batch: dict,
    device: torch.device | str,
    train_cfg: TrainConfig,
    *,
    include_duration: bool = False,
    drop_text_style: bool = True,
) -> dict:
    """Move a collated batch to ``device`` and add its ``*_drop`` row masks.

    A row that has both a voice caption and a reference keeps exactly one of them as its
    identity source (the voice caption with ``voice_probability_with_reference``); the
    kept source is then dropped with its own probability. Speaker Inversion has no source
    to choose: the learned embedding is the identity of every row.

    ``drop_text_style`` also draws the style and text dropout (off for RF and duration
    validation, which scores the fully conditioned prediction). ``include_duration`` adds
    a second, independent set ``duration_{voice,speaker,style}_drop`` with the
    ``duration_*_dropout`` rates for the Duration Predictor of a jointly trained model. In
    ``duration_only`` mode the plain masks use the duration rates themselves and the text
    is never dropped.

    Each mask is one ``torch.rand`` call on ``device``, in a fixed order (identity source;
    voice, reference, style; text; then the duration set). Seeded runs depend on that
    order and on the number of calls.
    """
    values = move_batch_to_device(batch, device)
    has_voice = values["voice_mask"].any(1)
    has_ref = values["ref_mask"].any(1)

    def draw(probability):
        return torch.rand(has_voice.shape, device=device) < probability

    speaker_inversion = train_cfg.speaker_inversion_enabled
    if not speaker_inversion:
        use_voice = has_voice & (~has_ref | draw(train_cfg.voice_probability_with_reference))
        use_ref = has_ref & ~use_voice

    def set_profile(prefix, *, duration):
        voice_dropout = (
            train_cfg.duration_voice_dropout if duration else train_cfg.voice_condition_dropout
        )
        ref_dropout = (
            train_cfg.duration_speaker_dropout if duration else train_cfg.speaker_condition_dropout
        )
        if speaker_inversion:
            # The learned embedding is the identity of every row: no source to choose.
            values[prefix + "voice_drop"] = torch.ones_like(has_voice)
            values[prefix + "speaker_drop"] = torch.zeros_like(has_voice)
        else:
            values[prefix + "voice_drop"] = ~use_voice | draw(voice_dropout)
            values[prefix + "speaker_drop"] = ~use_ref | draw(ref_dropout)
        if drop_text_style:
            style_dropout = (
                train_cfg.duration_style_dropout if duration else train_cfg.style_condition_dropout
            )
            tagged_dropout = train_cfg.style_condition_dropout_tagged
            if not duration and tagged_dropout is not None and "has_scoped_tag" in values:
                # Same random draw; only the threshold differs per row.
                style_dropout = torch.where(
                    values["has_scoped_tag"],
                    torch.full_like(has_voice, tagged_dropout, dtype=torch.float32),
                    torch.full_like(has_voice, style_dropout, dtype=torch.float32),
                )
            values[prefix + "style_drop"] = draw(style_dropout)

    duration_only = train_cfg.train_mode == "duration_only"
    set_profile("", duration=duration_only)
    if drop_text_style and not duration_only:
        values["text_drop"] = draw(train_cfg.text_condition_dropout)
    if include_duration and not duration_only:
        set_profile("duration_", duration=True)
    return values


def duration_condition_presence(
    batch: dict, *, speaker_inversion: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per row, whether the Duration-only forward sees a reference, a voice caption and a
    style caption: present in the batch and not dropped. With Speaker Inversion every row
    has the learned embedding in place of a reference."""
    masks = {}
    for name in ("voice", "style"):
        present = batch[name + "_mask"].any(1)
        masks[name] = present & ~batch.get(name + "_drop", torch.zeros_like(present))
    if speaker_inversion:
        present = torch.ones_like(masks["voice"])
    else:
        # Even a partial reference patch is valid.
        present = batch["ref_mask"].any(1)
    speaker = present & ~batch.get("speaker_drop", torch.zeros_like(present))
    return speaker, masks["voice"], masks["style"]


def condition_usage_totals(batch: dict) -> torch.Tensor:
    """Row counts of one batch after :func:`draw_condition_dropout`, in the order of
    ``CONDITION_USAGE_KEYS``: captions missing from the data, captions dropped at random,
    voice/style combinations seen by the model, rows whose tags were removed, and the
    identity source of each row."""
    available = {name: batch[name + "_mask"].any(1) for name in ("voice", "style")}
    dropped = {
        name: available[name] & batch.get(name + "_drop", torch.zeros_like(available[name]))
        for name in available
    }
    voice, style = (available[name] & ~dropped[name] for name in ("voice", "style"))
    reference = ~batch["speaker_drop"]
    counts = (
        (~available["voice"]).sum(),
        (~available["style"]).sum(),
        dropped["voice"].sum(),
        dropped["style"].sum(),
        (voice & style).sum(),
        (voice & ~style).sum(),
        (~voice & style).sum(),
        (~voice & ~style).sum(),
        batch.get("tag_dropped", torch.zeros_like(voice)).sum(),
        voice.sum(),
        reference.sum(),
        (~voice & ~reference).sum(),
        voice.new_tensor(voice.numel(), dtype=torch.int64),
    )
    return torch.stack(counts).double()


def condition_usage_metrics(totals: torch.Tensor) -> dict[str, float]:
    """``conditioning/<name>_rate`` from summed :func:`condition_usage_totals`."""
    counts = dict(zip(CONDITION_USAGE_KEYS, totals.tolist(), strict=True))
    samples = max(1, counts["samples"])
    metrics = {}
    for name in CONDITION_USAGE_KEYS[:-1]:
        denominator = samples
        if name.endswith("_random_drop"):
            # Missing inputs and deliberate dropout are separate diagnostics.
            denominator = max(1, samples - counts[name.removesuffix("_random_drop") + "_missing"])
        metrics["conditioning/" + name + "_rate"] = counts[name] / denominator
    return metrics
