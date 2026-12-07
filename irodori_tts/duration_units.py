"""Tag-aware summation for the token-sum Duration Predictor.

A token-sum predictor adds one predicted frame count per text token. Two kinds of
markup do not fit that sum:

- Scope tags (``<slow>...</slow>`` etc.) take no time themselves; they change how
  long the enclosed tokens take. The tag tokens add no frames and every token inside
  a scope is multiplied by ``exp(alpha)``, where ``alpha`` is predicted from the hidden
  state of the opening tag.
- Bracket tags (``[soft breathy exhalation]``) are free-form descriptions whose token
  count says nothing about the event's length. The tokens of a closed ``[...]`` span
  are mean-pooled into one unit that predicts one frame count.

Spans are found from token IDs alone, so the dataset and collator need no extra fields:
scope tags are the configured special tokens, and bracket tokens come from a per-vocab
code table (``bracket_token_codes``) stored in the predictor.

Everything here works on flat tokens: the valid tokens of a right-padded batch in
row-major order, each with its batch row.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

# Bit flags of a token string's bracket characters.
BRACKET_OPEN = 1  # contains "["
BRACKET_CLOSE_FIRST = 2  # its first bracket character is "]"
BRACKET_INSIDE_AFTER = 4  # its last bracket character is "[" (a span is open after it)
BRACKET_SELF_CLOSED = 8  # contains "[" followed later by "]"


def bracket_code(token: str) -> int:
    """Bit flags (``BRACKET_*``) of the bracket characters in a token string; 0 without any."""
    brackets = [ch for ch in token if ch in "[]"]
    if not brackets:
        return 0
    code = 0
    if "[" in brackets:
        code |= BRACKET_OPEN
        if "]" in brackets[brackets.index("[") + 1 :]:
            code |= BRACKET_SELF_CLOSED
    if brackets[0] == "]":
        code |= BRACKET_CLOSE_FIRST
    if brackets[-1] == "[":
        code |= BRACKET_INSIDE_AFTER
    return code


def bracket_token_codes(tokenizer, vocab_size: int) -> torch.Tensor:
    """Per-ID bracket codes (int8, ``vocab_size``) of a Hugging Face tokenizer."""
    tokens = tokenizer.convert_ids_to_tokens(list(range(int(vocab_size))))
    codes = torch.zeros(int(vocab_size), dtype=torch.int8)
    for index, token in enumerate(tokens):
        if token:
            codes[index] = bracket_code(str(token))
    if not bool((codes.int() & BRACKET_OPEN).any()):
        raise ValueError("Tokenizer vocabulary has no token containing '['")
    return codes


def scope_token_pairs(special_tokens: Sequence[str], base_vocab_size: int) -> list[tuple[int, int]]:
    """(open ID, close ID) of every ``<name>`` special token that has a ``</name>``."""
    ids = {token: int(base_vocab_size) + index for index, token in enumerate(special_tokens)}
    pairs = []
    for token, token_id in ids.items():
        if token.startswith("<") and not token.startswith("</") and token.endswith(">"):
            close = "</" + token[1:]
            if close in ids:
                pairs.append((token_id, ids[close]))
    return pairs


@dataclass
class DurationTokenLayout:
    """Per flat token (valid tokens, row-major); see the module docstring."""

    silent: torch.Tensor  # (N,) bool: adds no frames on its own (scope tag or bracket member)
    unit: torch.Tensor  # (N,) long: bracket unit index in [0, N), -1 outside units
    scope_source: torch.Tensor  # (N, K) long: flat index of the enclosing open tag, -1 if none

    def padded_to(self, length: int) -> DurationTokenLayout:
        """Append inert tokens (silent, outside every unit and scope)."""
        extra = int(length) - self.silent.shape[0]
        if extra < 0:
            raise ValueError("Layout is longer than the token sequence")
        if extra == 0:
            return self
        pad = torch.nn.functional.pad
        return DurationTokenLayout(
            silent=pad(self.silent, (0, extra), value=True),
            unit=pad(self.unit, (0, extra), value=-1),
            scope_source=pad(self.scope_source, (0, 0, 0, extra), value=-1),
        )


def _shift_right(x: torch.Tensor, fill) -> torch.Tensor:
    return torch.nn.functional.pad(x[:, :-1], (1, 0), value=fill)


def build_duration_token_layout(
    ids: torch.Tensor,
    mask: torch.Tensor,
    *,
    bracket_codes: torch.Tensor | None,
    scope_open_ids: torch.Tensor | None,
    scope_close_ids: torch.Tensor | None,
) -> DurationTokenLayout:
    """Layout of the valid tokens of right-padded ``ids``/``mask`` (B, S)."""
    if ids.shape != mask.shape or ids.ndim != 2:
        raise ValueError(f"ids and mask must both be (B, S), got {ids.shape} and {mask.shape}")
    mask = mask.to(dtype=torch.bool)
    batch_size, seq_len = ids.shape
    device = ids.device
    pos = torch.arange(seq_len, device=device).expand(batch_size, seq_len)
    silent = torch.zeros_like(mask)
    member = torch.zeros_like(mask)
    start = torch.zeros_like(mask)

    if bracket_codes is not None:
        codes = bracket_codes.to(device=device).long()[ids.clamp(0, bracket_codes.numel() - 1)]
        codes = torch.where(mask, codes, torch.zeros_like(codes))
        has_bracket = codes != 0
        opens = (codes & BRACKET_OPEN) != 0
        close_first = (codes & BRACKET_CLOSE_FIRST) != 0
        inside_after = (codes & BRACKET_INSIDE_AFTER) != 0
        self_closed = (codes & BRACKET_SELF_CLOSED) != 0

        last_bracket = torch.where(has_bracket, pos, -1).cummax(dim=1).values
        state_after = inside_after.gather(1, last_bracket.clamp_min(0)) & (last_bracket >= 0)
        inside_before = _shift_right(state_after, False)

        # First bracket token strictly after each position (seq_len when none).
        first_at_or_after = (
            torch.where(has_bracket, pos, seq_len).flip(1).cummin(dim=1).values.flip(1)
        )
        next_bracket = torch.nn.functional.pad(first_at_or_after[:, 1:], (0, 1), value=seq_len)
        next_closes = close_first.gather(1, next_bracket.clamp_max(seq_len - 1)) & (
            next_bracket < seq_len
        )
        closed_at_open = opens & torch.where(inside_after, next_closes, self_closed)

        last_open = torch.where(opens, pos, -1).cummax(dim=1).values
        unit_closed = closed_at_open.gather(1, last_open.clamp_min(0)) & (last_open >= 0)
        member = mask & (inside_before | opens) & unit_closed
        start = member & opens
        silent = silent | member

    num_pairs = 0 if scope_open_ids is None else int(scope_open_ids.numel())
    flat_index = (mask.reshape(-1).long().cumsum(0) - 1).reshape(batch_size, seq_len)
    sources = []
    if num_pairs:
        open_ids = scope_open_ids.to(device=device)
        close_ids = scope_close_ids.to(device=device)
        for k in range(num_pairs):
            is_open = mask & (ids == open_ids[k])
            is_close = mask & (ids == close_ids[k])
            silent = silent | is_open | is_close
            # Nesting depth with unmatched closes ignored: a running sum clamped at 0
            # is the raw sum minus its running minimum (when that is negative).
            raw = (is_open.long() - is_close.long()).cumsum(dim=1)
            depth = raw - raw.cummin(dim=1).values.clamp_max(0)
            inside = mask & (depth > 0) & ~is_open & ~is_close
            # The enclosing open tag of a token at depth d is the last open tag that
            # brought the depth to d: any later close below d needs a new open to return.
            levels = int(depth.max()) if depth.numel() else 0
            source = torch.full_like(pos, -1)
            for level in range(1, levels + 1):
                last = torch.where(is_open & (depth == level), pos, -1).cummax(dim=1).values
                at_level = inside & (depth == level) & (last >= 0)
                source = torch.where(at_level, flat_index.gather(1, last.clamp_min(0)), source)
            sources.append(source)

    flat_member = member[mask]
    unit = flat_member.new_full(flat_member.shape, -1, dtype=torch.long)
    if bracket_codes is not None:
        unit_index = start[mask].long().cumsum(0) - 1
        unit = torch.where(flat_member, unit_index, unit)
    if sources:
        scope_source = torch.stack(sources, dim=-1)[mask]
    else:
        scope_source = unit.new_zeros(unit.shape[0], 0)
    return DurationTokenLayout(silent=silent[mask], unit=unit, scope_source=scope_source)
