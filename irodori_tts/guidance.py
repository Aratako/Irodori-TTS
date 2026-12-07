"""Classifier-free guidance settings shared by the RF sampler and the MeanFlow teacher."""

from __future__ import annotations

from dataclasses import dataclass

# Guidance scale of the transcript's tags when a request does not set one.
DEFAULT_TAG_SCALE = 5.0


@dataclass(frozen=True)
class CfgGuidance:
    """Guidance scale and interval of every condition.

    A condition is guided on ``min_t <= t <= max_t`` of the flow time (t=1 is noise). The
    weak conditions start later: voice, style and tags have their own ``min_t_*``, because
    the difference to their dropped branch concentrates at high noise and turns mostly
    into model error below t~0.7.

    Tags are part of the transcript. Text guidance ``scale_text * (full - null)`` splits
    into words ``(untagged - null)`` and tags ``(full - untagged)``; the tag part takes
    ``scale_tag`` on its own interval, which never extends past the text interval. That
    costs one more branch (the transcript without tags), needed only when the split
    changes the result (:attr:`needs_tag_branch`).
    """

    scale_text: float = 3.0
    scale_speaker: float = 5.0
    scale_voice: float = 3.0
    scale_style: float = 5.0
    scale_tag: float = DEFAULT_TAG_SCALE
    min_t: float = 0.5
    max_t: float = 1.0
    min_t_voice: float = 0.7
    min_t_style: float = 0.7
    min_t_tag: float = 0.7

    @property
    def tag_start(self) -> float:
        """Lower end of the tag interval."""
        return max(float(self.min_t_tag), float(self.min_t))

    @property
    def needs_tag_branch(self) -> bool:
        """Whether tags need their own branch: their scale differs from the text scale,
        or their interval starts later than the text interval (tags then get no guidance
        between ``min_t`` and ``min_t_tag``). Otherwise tags simply follow the text."""
        text = max(0.0, self.scale_text)
        later = text > 0 and self.min_t_tag > self.min_t
        return self.scale_tag != text or later
