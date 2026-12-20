"""The Duration Predictor: frames of speech for a transcript, from its text states.

It predicts one frame count per text token and sums them, with the tag handling of
``duration_units`` (scope tags scale the tokens they enclose, a bracket span counts as one
unit). The speaker, voice and style conditions enter as one vector each and modulate every
block. The output is ``log1p(frames)`` per row; one frame is one codec latent
(``codec.FRAMES_PER_SECOND`` per second).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .duration_units import DurationTokenLayout, build_duration_token_layout
from .layers import RMSNorm, SwiGLU

# Largest |log| rate a duration scope tag can apply to its tokens.
DURATION_MAX_LOG_RATE = 3.0


def _ensure_nonempty_rows(
    x: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give a row without valid tokens one zero-state token, so that every row has a sum."""
    if mask.ndim != 2 or mask.shape[0] != x.shape[0] or mask.shape[1] != x.shape[1]:
        raise ValueError(
            f"mask must have shape (B, S) matching x, got x={tuple(x.shape)} "
            f"mask={tuple(mask.shape)}"
        )
    mask = mask.to(device=x.device, dtype=torch.bool)
    has_any = mask.any(dim=1)
    if bool(has_any.all()):
        return x, mask
    if x.shape[1] <= 0:
        raise ValueError("Cannot predict a duration for an empty text sequence.")
    x = x.clone()
    mask = mask.clone()
    x[~has_any] = 0
    mask[~has_any, 0] = True
    return x, mask


class DurationSwiGLUBlock(nn.Module):
    """SwiGLU block modulated by the speaker, voice and style vectors (AdaRN-Zero).

    ``x`` is (B, S, dim); the condition vectors are (B, speaker_dim) and (B, caption_dim).
    The modulation projections start at zero, so a new block ignores its conditions.
    """

    def __init__(
        self,
        *,
        dim: int,
        hidden_dim: int,
        dropout: float,
        norm_eps: float,
        speaker_dim: int,
        caption_dim: int,
    ):
        super().__init__()
        self.norm = RMSNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.modulation = self._zero_modulation(speaker_dim, dim)
        # A dropped condition pools to zero. Bias-free projections keep
        # that branch's contribution exactly zero after training as well.
        self.voice_modulation = self._zero_modulation(caption_dim, dim, bias=False)
        self.style_modulation = self._zero_modulation(caption_dim, dim, bias=False)

    @staticmethod
    def _zero_modulation(cond_dim, dim, *, bias=True):
        projection = nn.Linear(cond_dim, dim * 3, bias=bias)
        nn.init.zeros_(projection.weight)
        if bias:
            nn.init.zeros_(projection.bias)
        return projection

    def forward(
        self,
        x: torch.Tensor,
        speaker_vec: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm(x)
        modulation = (
            self.modulation(F.silu(speaker_vec))
            + self.voice_modulation(F.silu(voice_vec))
            + self.style_modulation(F.silu(style_vec))
        )
        shift, scale, gate = (part.unsqueeze(1) for part in modulation.chunk(3, dim=-1))
        h = h * (1.0 + scale) + shift
        return x + self.dropout(torch.tanh(gate) * self.mlp(h))


class DurationPredictor(nn.Module):
    """Token-sum duration predictor with tag-aware summation (see duration_units.py).

    Every text token predicts its own frame count; scope tags add no frames and scale their
    enclosed tokens by a predicted rate; each closed [...] span is pooled into one unit with
    one frame count. Speaker, voice and style modulate every block.

    ``scope_pairs`` are the (opening, closing) token IDs of the scope tags.
    ``bracket_vocab_size`` is the size of the text vocabulary; the per-token bracket codes
    are a buffer that :meth:`set_bracket_codes` fills from the tokenizer.
    """

    def __init__(
        self,
        *,
        text_dim: int,
        hidden_dim: int,
        layers: int,
        dropout: float,
        speaker_dim: int,
        caption_dim: int,
        norm_eps: float,
        token_init_frames: float,
        scope_pairs: Sequence[tuple[int, int]],
        bracket_vocab_size: int,
        bracket_init_frames: float,
    ):
        super().__init__()
        for name, value in (
            ("text_dim", text_dim),
            ("hidden_dim", hidden_dim),
            ("layers", layers),
            ("speaker_dim", speaker_dim),
            ("caption_dim", caption_dim),
            ("token_init_frames", token_init_frames),
            ("bracket_vocab_size", bracket_vocab_size),
            ("bracket_init_frames", bracket_init_frames),
        ):
            if value <= 0:
                raise ValueError(f"duration predictor {name} must be > 0, got {value}")
        pairs = [(int(o), int(c)) for o, c in scope_pairs]
        if not pairs:
            raise ValueError(
                "The Duration Predictor needs <name>/</name> pairs in text_special_tokens."
            )

        self.text_dim = int(text_dim)
        self.speaker_dim = int(speaker_dim)
        self.null_speaker = nn.Parameter(torch.zeros(int(speaker_dim)))
        self.token_input_proj = nn.Linear(int(text_dim), int(hidden_dim))
        self.token_blocks = nn.ModuleList(
            DurationSwiGLUBlock(
                dim=int(hidden_dim),
                hidden_dim=int(hidden_dim),
                dropout=float(dropout),
                norm_eps=float(norm_eps),
                speaker_dim=int(speaker_dim),
                caption_dim=int(caption_dim),
            )
            for _ in range(int(layers))
        )
        self.token_out_norm = RMSNorm(int(hidden_dim), eps=float(norm_eps))
        self.token_out_proj = nn.Linear(int(hidden_dim), 1)
        nn.init.zeros_(self.token_out_proj.weight)
        nn.init.constant_(
            self.token_out_proj.bias,
            float(math.log(math.expm1(float(token_init_frames)))),
        )

        self._bracket_codes_checked = False
        self.register_buffer(
            "scope_open_ids", torch.tensor([o for o, _ in pairs]), persistent=False
        )
        self.register_buffer(
            "scope_close_ids", torch.tensor([c for _, c in pairs]), persistent=False
        )
        self.scope_rate_norm = RMSNorm(int(hidden_dim), eps=float(norm_eps))
        # Zero init: every scope starts as a 1x rate.
        self.scope_rate_out_proj = nn.Linear(int(hidden_dim), 1)
        nn.init.zeros_(self.scope_rate_out_proj.weight)
        nn.init.zeros_(self.scope_rate_out_proj.bias)
        # Filled from the tokenizer by set_bracket_codes() and saved with the weights,
        # so inference needs no tokenizer-side bracket handling.
        self.register_buffer(
            "bracket_codes", torch.zeros(int(bracket_vocab_size), dtype=torch.int8)
        )
        self.unit_out_norm = RMSNorm(int(hidden_dim), eps=float(norm_eps))
        self.unit_out_proj = nn.Linear(int(hidden_dim), 1)
        nn.init.zeros_(self.unit_out_proj.weight)
        nn.init.constant_(
            self.unit_out_proj.bias, float(math.log(math.expm1(float(bracket_init_frames))))
        )

    def set_bracket_codes(self, codes: torch.Tensor) -> None:
        if codes.shape != self.bracket_codes.shape:
            raise ValueError(
                f"bracket codes must have shape {tuple(self.bracket_codes.shape)}, "
                f"got {tuple(codes.shape)}"
            )
        self.bracket_codes.copy_(codes.to(device=self.bracket_codes.device, dtype=torch.int8))
        self._bracket_codes_checked = False

    def token_layout(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> DurationTokenLayout:
        """Layout of the valid text tokens (row-major)."""
        if text_ids.shape != text_mask.shape:
            raise ValueError(
                f"text_ids {tuple(text_ids.shape)} must match text_mask {tuple(text_mask.shape)}"
            )
        if not self._bracket_codes_checked:
            if not bool((self.bracket_codes != 0).any()):
                raise RuntimeError(
                    "Duration bracket code table is empty; set it with set_bracket_codes()."
                )
            self._bracket_codes_checked = True
        return build_duration_token_layout(
            text_ids.to(device=text_mask.device),
            text_mask,
            bracket_codes=self.bracket_codes,
            scope_open_ids=self.scope_open_ids,
            scope_close_ids=self.scope_close_ids,
        )

    def sum_token_frames(
        self,
        h: torch.Tensor,
        rows: torch.Tensor,
        batch_size: int,
        layout: DurationTokenLayout,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat token-sum head. ``h`` (T, hidden) holds the valid tokens row-major, optionally
        followed by inert tokens whose ``rows`` entry is ``batch_size``. Returns the frames of
        each batch row (B,) and of each token (T,); a bracket unit's frames are split evenly
        over its tokens so that the token frames still add up to the row total."""
        token_logits = self.token_out_proj(self.token_out_norm(h)).squeeze(-1)
        frames = F.softplus(token_logits.float())
        layout = layout.padded_to(h.shape[0])
        if layout.scope_source.shape[1] > 0:
            alpha = self.scope_rate_out_proj(self.scope_rate_norm(h)).squeeze(-1).float()
            source = layout.scope_source
            gathered = alpha[source.clamp_min(0)]
            log_rate = torch.where(source >= 0, gathered, torch.zeros_like(gathered)).sum(-1)
            frames = frames * torch.exp(
                log_rate.clamp(-DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE)
            )
        frames = torch.where(layout.silent, torch.zeros_like(frames), frames)
        num_tokens = h.shape[0]
        member = layout.unit >= 0
        index = torch.where(member, layout.unit, torch.full_like(layout.unit, num_tokens))
        pooled = h.new_zeros(num_tokens + 1, h.shape[-1], dtype=torch.float32)
        pooled.index_add_(0, index, h.float())
        count = frames.new_zeros(num_tokens + 1).index_add_(0, index, torch.ones_like(frames))[
            :num_tokens
        ]
        mean = (pooled[:num_tokens] / count.clamp_min(1.0)[:, None]).to(h.dtype)
        unit_logits = self.unit_out_proj(self.unit_out_norm(mean)).squeeze(-1)
        share = F.softplus(unit_logits.float()) / count.clamp_min(1.0)
        unit_share = share[layout.unit.clamp_min(0)]
        frames = frames + torch.where(member, unit_share, torch.zeros_like(unit_share))
        total = frames.new_zeros(batch_size + 1).index_add_(0, rows, frames)
        return total[:batch_size], frames

    def _speaker_vec(
        self,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        speaker_state: torch.Tensor,
        has_speaker: torch.Tensor,
    ) -> torch.Tensor:
        null_vec = self.null_speaker.to(device=device, dtype=dtype)[None, :].expand(batch_size, -1)
        if speaker_state.ndim != 3 or speaker_state.shape[0] != batch_size:
            raise ValueError(
                f"speaker_state must have shape (B, S, D), got {tuple(speaker_state.shape)}"
            )
        if speaker_state.shape[-1] != self.speaker_dim:
            raise ValueError(
                f"speaker_state last dim must be {self.speaker_dim}, got {speaker_state.shape[-1]}"
            )
        speaker_vec = speaker_state[:, 0].to(device=device, dtype=dtype)
        return torch.where(has_speaker[:, None], speaker_vec, null_vec)

    def token_states(
        self,
        text_state: torch.Tensor,
        speaker_state: torch.Tensor,
        has_speaker: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Predict each token independently before pooling the bracket and scope tags."""
        speaker_vec = self._speaker_vec(
            batch_size=text_state.shape[0],
            device=text_state.device,
            dtype=text_state.dtype,
            speaker_state=speaker_state,
            has_speaker=has_speaker,
        )
        h = self.token_input_proj(text_state)
        for block in self.token_blocks:
            h = block(h, speaker_vec, voice_vec, style_vec)
        return h

    def _frames(
        self,
        text_state: torch.Tensor,
        *,
        text_mask: torch.Tensor,
        text_ids: torch.Tensor,
        speaker_state: torch.Tensor,
        has_speaker: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Frames of each row (B,) and of each valid token (T,), row-major, with the
        (B, S) mask that says which tokens those are."""
        if text_state.ndim != 3 or text_state.shape[-1] != self.text_dim:
            raise ValueError(
                f"text_state must have shape (B, S, {self.text_dim}), got {tuple(text_state.shape)}"
            )
        text_state, text_mask = _ensure_nonempty_rows(text_state, text_mask)
        has_speaker = has_speaker.to(device=text_state.device, dtype=torch.bool)
        if has_speaker.ndim != 1 or has_speaker.shape[0] != text_state.shape[0]:
            raise ValueError(f"has_speaker must have shape (B,), got {tuple(has_speaker.shape)}")
        h = self.token_states(text_state, speaker_state, has_speaker, voice_vec, style_vec)
        batch_size, seq_len = text_mask.shape
        layout = self.token_layout(text_ids, text_mask)
        rows = torch.arange(batch_size, device=h.device)[:, None].expand(batch_size, seq_len)[
            text_mask
        ]
        total, flat_frames = self.sum_token_frames(h[text_mask], rows, batch_size, layout)
        return total, flat_frames, text_mask

    def forward(
        self,
        text_state: torch.Tensor,
        *,
        text_mask: torch.Tensor,
        text_ids: torch.Tensor,
        speaker_state: torch.Tensor,
        has_speaker: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``log1p(frames)`` per row, shape (B,).

        ``text_state`` (B, S, text_dim) and ``text_mask`` (B, S) are the encoded transcript,
        ``text_ids`` (B, S) the token IDs behind it. ``speaker_state`` (B, S', speaker_dim)
        contributes its first token (the summary of the reference); rows where
        ``has_speaker`` (B,) is False use a learned null vector instead. ``voice_vec`` and
        ``style_vec`` (B, caption_dim) are the pooled captions, zero when absent.
        """
        total, _, _ = self._frames(
            text_state,
            text_mask=text_mask,
            text_ids=text_ids,
            speaker_state=speaker_state,
            has_speaker=has_speaker,
            voice_vec=voice_vec,
            style_vec=style_vec,
        )
        return torch.log1p(total.clamp_min(0.0))

    def token_frames(self, text_state: torch.Tensor, **inputs: torch.Tensor) -> torch.Tensor:
        """Diagnostic: the predicted frames of each text token, shape (B, S), zero on
        padding. Takes the inputs of :meth:`forward`; each row sums to the frames that
        ``forward`` predicts for it."""
        _, flat_frames, text_mask = self._frames(text_state, **inputs)
        return flat_frames.new_zeros(text_mask.shape).masked_scatter(text_mask, flat_frames)
