"""The encoded conditions a velocity or duration prediction is computed from."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace

import torch

# Conditions that can be dropped: for classifier-free guidance at inference, per row by
# condition dropout in training.
CONDITION_NAMES = ("text", "speaker", "voice", "style")


@dataclass
class Conditions:
    """Encoded conditions of a batch of B rows.

    States are (B, S, D) with their own S and D per condition; masks are (B, S) bool. A
    condition is absent for a row when its mask row is all False: dropping a condition
    only clears the mask and leaves the state in place.

    - ``text``: the transcript (tokens).
    - ``speaker``: the reference audio (a summary token followed by latent patches), or
      Speaker Inversion embeddings.
    - ``voice`` / ``style``: the voice and style captions (tokens).
    - ``prefix``: the audio preceding the target (latent patches). ``prefix_positions``
      (B, S) is the first frame of each patch, counted from the start of that audio.
    - ``target_start`` (B,): the frame position of the first target frame, which is the
      length of the preceding audio.
    """

    text: torch.Tensor
    text_mask: torch.Tensor
    speaker: torch.Tensor
    speaker_mask: torch.Tensor
    voice: torch.Tensor
    voice_mask: torch.Tensor
    style: torch.Tensor
    style_mask: torch.Tensor
    prefix: torch.Tensor
    prefix_mask: torch.Tensor
    prefix_positions: torch.Tensor
    target_start: torch.Tensor

    def drop(self, name: str, rows: torch.Tensor | None = None) -> Conditions:
        """Drop condition ``name`` for ``rows`` (a (B,) bool mask or row indices), or for
        every row when ``rows`` is None."""
        if name not in CONDITION_NAMES:
            raise ValueError(f"Unknown condition: {name}")
        key = name + "_mask"
        mask = getattr(self, key)
        mask = mask.clone()
        if rows is None:
            mask.zero_()
        else:
            mask[rows] = False
        return replace(self, **{key: mask})

    def drop_rows(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        prefix: str = "",
        names: Sequence[str] = CONDITION_NAMES,
    ) -> Conditions:
        """Apply the condition dropout of a training batch: for each of ``names``, the row
        mask ``batch[prefix + name + "_drop"]`` if the batch has one."""
        conditions = self
        for name in names:
            rows = batch.get(prefix + name + "_drop")
            if rows is not None:
                conditions = conditions.drop(name, rows)
        return conditions

    def index(self, rows: torch.Tensor) -> Conditions:
        """Select rows by a (B,) bool mask or by row indices."""
        return Conditions(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    def to(self, device: torch.device, *, non_blocking: bool = False) -> Conditions:
        """Move every tensor to ``device``."""
        return Conditions(
            **{
                f.name: getattr(self, f.name).to(device=device, non_blocking=non_blocking)
                for f in fields(self)
            }
        )

    @classmethod
    def cat(cls, parts: Sequence[Conditions]) -> Conditions:
        """Concatenate along the batch axis. Every part must have the same sequence
        lengths."""
        return cls(
            **{f.name: torch.cat([getattr(part, f.name) for part in parts], 0) for f in fields(cls)}
        )
