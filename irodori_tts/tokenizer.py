"""The text tokenizer of the model: a Hugging Face tokenizer plus the model's control
tokens, used for the transcript and for the voice and style captions."""

import copy
from collections.abc import Mapping, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from .text_normalization import tag_dropout_text


def register_special_tokens(tokenizer, tokens: Sequence[str], *, base_vocab_size: int) -> None:
    """Append control tokens with stable IDs, or verify an exported tokenizer."""
    if not tokens:
        return
    from tokenizers import AddedToken

    if len(set(tokens)) != len(tokens) or any(not isinstance(t, str) or not t for t in tokens):
        raise ValueError("Special tokens must be unique nonempty strings")
    if len(tokenizer) not in (base_vocab_size, base_vocab_size + len(tokens)):
        raise ValueError(
            "Tokenizer size does not match the configured base vocabulary and special tokens"
        )
    tokenizer.add_special_tokens(
        {"extra_special_tokens": [AddedToken(t, normalized=False, special=True) for t in tokens]},
        replace_extra_special_tokens=False,
    )
    ids = [tokenizer.convert_tokens_to_ids(t) for t in tokens]
    if ids != list(range(base_vocab_size, base_vocab_size + len(tokens))):
        raise ValueError("Special token IDs do not match checkpoint token order/base vocabulary")
    if len(tokenizer) != base_vocab_size + len(tokens):
        raise ValueError("Unexpected tokenizer vocabulary after special token registration")


class PretrainedTextTokenizer:
    """
    Hugging Face tokenizer wrapper for text conditioning.
    - right-padding for stable positional behavior
    - optional explicit BOS prepend
    """

    def __init__(self, tokenizer, add_bos: bool = True) -> None:
        self.tokenizer = tokenizer
        self.add_bos = bool(add_bos)
        # TTS collator uses fixed-length right-padding; enforce this regardless of pretrained defaults.
        self.tokenizer.padding_side = "right"

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                raise ValueError(
                    "Tokenizer has no pad_token_id (and no eos_token fallback). "
                    "Set a pad token before training/inference."
                )

        if self.add_bos and self.tokenizer.bos_token_id is None:
            raise ValueError("Tokenizer has no bos_token_id but add_bos=True.")
        self.rare_token_splitter = None

    def with_rare_token_split(
        self, splits: Mapping[str, Sequence[str]] | None = None
    ) -> "PretrainedTextTokenizer":
        """This tokenizer for reading text at inference, with the words that v5 misreads split.

        See token_split.py. The result shares the Hugging Face tokenizer; this object keeps
        encoding as before (captions, and everything in training).
        """
        from .token_split import RareTokenSplitter

        splitting = copy.copy(self)
        splitting.rare_token_splitter = RareTokenSplitter(
            self.tokenizer.backend_tokenizer, splits=splits
        )
        return splitting

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        add_bos: bool = True,
        local_files_only: bool = False,
        revision: str | None = None,
        special_tokens: Sequence[str] = (),
        base_vocab_size: int | None = None,
    ) -> "PretrainedTextTokenizer":
        """Load the tokenizer ``repo_id`` (a Hugging Face repository or a local directory).

        ``special_tokens`` are the model's control tokens, registered after the
        ``base_vocab_size`` tokens of the tokenizer itself, in the given order.
        """
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for pretrained text tokenization. "
                "Install with `pip install transformers sentencepiece`."
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(
            repo_id,
            use_fast=True,
            trust_remote_code=False,
            local_files_only=local_files_only,
            revision=revision,
        )
        if special_tokens:
            if base_vocab_size is None:
                raise ValueError("base_vocab_size is required when registering special tokens")
            register_special_tokens(tokenizer, special_tokens, base_vocab_size=base_vocab_size)
        return cls(tokenizer=tokenizer, add_bos=add_bos)

    @property
    def vocab_size(self) -> int:
        return int(len(self.tokenizer))

    @property
    def bos_token_id(self) -> int | None:
        return self.tokenizer.bos_token_id

    @property
    def pad_token_id(self) -> int:
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            raise RuntimeError("pad_token_id is unexpectedly None.")
        return int(pad_id)

    def encode(self, text: str, add_bos: bool | None = None) -> torch.Tensor:
        """Token ids of ``text``, (tokens,) int64, without truncation; BOS is prepended if
        ``add_bos`` (default: the tokenizer's setting) says so."""
        if self.rare_token_splitter is not None:
            token_ids = self.rare_token_splitter.encode(text)
        elif (
            torch.is_inference_mode_enabled()
            and self.tokenizer.is_fast
            and self.tokenizer.backend_tokenizer.truncation is None
            and self.tokenizer.backend_tokenizer.padding is None
        ):
            token_ids = self.tokenizer.backend_tokenizer.encode(text, add_special_tokens=False).ids
        else:
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        use_bos = self.add_bos if add_bos is None else bool(add_bos)
        if use_bos:
            bos_id = self.bos_token_id
            if bos_id is None:
                raise ValueError("Tokenizer has no bos_token_id but BOS prepend was requested.")
            token_ids.insert(0, int(bos_id))
        return torch.tensor(token_ids, dtype=torch.long)


class TranscriptTooLong(ValueError):
    """Only the spoken text can be split. Captions must fit as supplied."""


def encode_strict(
    tokenizer: PretrainedTextTokenizer, texts: Sequence[str], limit: int, name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids (B, S), right-padded, and their mask (B, S) for a batch of strings.

    Nothing is truncated: a row with no token or with more than ``limit`` tokens is an
    error, reported under ``name``.
    """
    if limit <= 0:
        raise ValueError(f"{name} token limit must be positive")
    encoded = [tokenizer.encode(text) for text in texts]
    for row, ids in enumerate(encoded):
        if ids.numel() == 0 or ids.numel() > limit:
            error = (
                TranscriptTooLong
                if ids.numel() > limit and name in ("text", "untagged text")
                else ValueError
            )
            raise error(
                f"{name} row {row}: {ids.numel()} tokens outside [1,{limit}]; truncation is disabled"
            )
    if len(encoded) == 1:
        ids = encoded[0].unsqueeze(0)
        return ids, torch.ones_like(ids, dtype=torch.bool)
    ids = pad_sequence(encoded, batch_first=True, padding_value=tokenizer.pad_token_id)
    mask = torch.arange(ids.shape[1])[None] < torch.tensor([len(x) for x in encoded])[:, None]
    return ids, mask


def encode_text_conditions(
    tokenizer: PretrainedTextTokenizer,
    texts: Sequence[str],
    voices: Sequence[str],
    styles: Sequence[str],
    *,
    max_text_len: int,
    max_voice_len: int,
    max_style_len: int,
    caption_tokenizer: PretrainedTextTokenizer | None = None,
    include_untagged_text: bool = False,
    tags_already_dropped: Sequence[bool] | None = None,
) -> dict[str, torch.Tensor]:
    """Tokenize the text conditions of a batch the way the model is trained on them.

    ``texts`` are the transcripts, ``voices`` and ``styles`` the captions of each row (an
    empty caption means the row has none). Returns ``text_ids`` / ``text_mask``,
    ``voice_ids`` / ``voice_mask`` and ``style_ids`` / ``style_mask``: ids (B, S) with
    their bool masks, on the CPU. A caption is encoded behind its ``"Voice: "`` or
    ``"Style: "`` prefix, and the mask row of a missing caption is all False. Lengths are
    checked strictly against the ``max_*_len`` token limits (see :func:`encode_strict`).

    ``caption_tokenizer`` encodes the captions when it is not ``tokenizer`` (inference
    that splits the words v5 misreads, which applies to reading text only).

    ``include_untagged_text`` adds ``untagged_ids`` / ``untagged_mask``: each transcript
    with its annotation tags removed, for the tag-drop branch of guidance. The mask row is
    all False for a transcript without tags, and for rows flagged in
    ``tags_already_dropped`` (tag dropout has removed the tags from ``texts`` itself).
    """
    text_ids, text_mask = encode_strict(tokenizer, texts, max_text_len, "text")
    out = {"text_ids": text_ids, "text_mask": text_mask}
    if include_untagged_text:
        skipped = tags_already_dropped or [False] * len(texts)
        stripped = [
            None if skip else tag_dropout_text(text)
            for text, skip in zip(texts, skipped, strict=True)
        ]
        rows = [i for i, text in enumerate(stripped) if text is not None]
        ids, mask = text_ids[:, :0], text_mask[:, :0]
        if rows:
            encoded, valid = encode_strict(
                tokenizer, [stripped[i] for i in rows], max_text_len, "untagged text"
            )
            ids = encoded.new_full((len(texts), encoded.shape[1]), tokenizer.pad_token_id)
            mask = valid.new_zeros(ids.shape)
            ids[rows], mask[rows] = encoded, valid
        out.update(untagged_ids=ids, untagged_mask=mask)
    caption_tokenizer = caption_tokenizer or tokenizer
    for name, captions, limit in (
        ("voice", voices, max_voice_len),
        ("style", styles, max_style_len),
    ):
        ids, mask = encode_strict(
            caption_tokenizer, [name.title() + ": " + caption for caption in captions], limit, name
        )
        mask &= torch.tensor([bool(caption.strip()) for caption in captions])[:, None]
        out[name + "_ids"], out[name + "_mask"] = ids, mask
    return out
