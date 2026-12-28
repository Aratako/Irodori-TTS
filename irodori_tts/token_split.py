"""Replace single-token words that Irodori-TTS v5 misreads as one token, at inference.

The modernbert-ja Unigram vocabulary keeps many long phrases and words as a single token
("予めご了承", "源泉徴収票", "VSCode", "GOOGLE"). Some of them were rare in the TTS training
data, and v5 garbles or skips them when it receives them as one token, while it reads them
correctly when split into shorter tokens or mapped to a better-trained letter-case token
("GOOGLE" -> "Google", "SOFTWARE" -> "Soft|ware"). With ``RuntimeKey.split_rare_tokens`` the
reading text is tokenized as usual, and every token listed in ``v5_token_splits.tsv`` is
replaced by its listed token(s). Nothing else changes: the tokens around a listed word, and
every word that is not listed, keep their ordinary ids. The input text itself is never
rewritten.

The list covers only words that were found to be garbled as one token and read correctly after
replacement. A rare word that v5 reads correctly is not listed, because splitting it can change
its reading or its prosody; for the same reason there is no score threshold over the whole
vocabulary.

Annotation tags are not reading text and keep their ordinary tokens: scoped tags
(``<whisper>``) stay single tokens, and a ``[...]`` description is tokenized as in training.

The list is written for the ``sbintuitions/modernbert-ja-310m`` vocabulary and does not apply
to checkpoints that use another tokenizer. Run ``python -m irodori_tts.token_split`` to check
the list or inspect how a word is tokenized.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from .text_normalization import ANNOTATION_TAG_PATTERN, normalize_text

SPLIT_TOKENIZER_REPO = "sbintuitions/modernbert-ja-310m"
TOKEN_SPLITS_PATH = Path(__file__).with_name("v5_token_splits.tsv")
SPACE_PREFIX = "\u2581"


def _check_entry(word: str, tokens: tuple[str, ...], where: str) -> None:
    joined = "".join(tokens)
    if (
        not word
        or not tokens
        or not all(tokens)
        or len(joined) != len(word)
        or joined.lower() != word.lower()
        or tokens == (word,)
    ):
        raise ValueError(
            f"{where}: {word!r} must map to one or more '|'-separated replacement tokens "
            "that match the word case-insensitively and are not identical to it"
        )


def load_token_splits(path: Path = TOKEN_SPLITS_PATH) -> dict[str, tuple[str, ...]]:
    """Read ``word<TAB>token|token`` lines: word -> the replacement token(s).

    Entries may split a token into shorter pieces, swap it for a better-trained case variant
    (e.g. ``GOOGLE`` -> ``Google``), or both (e.g. ``SOFTWARE`` -> ``Soft|ware``).
    Further columns, ``#`` lines and blank lines are ignored.
    """
    splits: dict[str, tuple[str, ...]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        word, _, rest = line.partition("\t")
        tokens = tuple(rest.partition("\t")[0].split("|"))
        where = f"{path.name}, line {number}"
        _check_entry(word, tokens, where)
        if word in splits:
            raise ValueError(f"{where}: {word!r} is listed more than once")
        splits[word] = tokens
    return splits


class RareTokenSplitter:
    """Encode text with the listed words replaced, using a fast `tokenizers.Tokenizer`."""

    def __init__(
        self,
        backend_tokenizer,
        splits: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        from tokenizers import Tokenizer

        # A private copy: the caller's tokenizer keeps its own padding and truncation state.
        self.tokenizer = Tokenizer.from_str(backend_tokenizer.to_str())
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        entries = (
            load_token_splits()
            if splits is None
            else {word: tuple(tokens) for word, tokens in splits.items()}
        )
        source = TOKEN_SPLITS_PATH.name if splits is None else "splits"
        # Token id of a listed word -> replacement token id(s).
        self.splits: dict[int, tuple[int, ...]] = {}
        for word, tokens in entries.items():
            _check_entry(word, tokens, source)
            overlap = set(tokens) & entries.keys()
            if overlap:
                raise ValueError(
                    f"{source}: replacement of {word!r} contains another listed word {sorted(overlap)}"
                )
            ids = [self.tokenizer.token_to_id(token) for token in (word, *tokens)]
            if None in ids:
                raise ValueError(
                    f"{source}: {word!r} or one of {tokens} is not a token of "
                    f"{SPLIT_TOKENIZER_REPO}"
                )
            self.splits[ids[0]] = tuple(ids[1:])

    def encode(self, text: str) -> list[int]:
        """Token ids of ``text``; annotation tags keep the ids of the unchanged tokenizer."""
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        if not any(token_id in self.splits for token_id in encoding.ids):
            return encoding.ids
        in_tag = [False] * len(text)
        for match in ANNOTATION_TAG_PATTERN.finditer(text):
            in_tag[match.start() : match.end()] = [True] * (match.end() - match.start())
        ids: list[int] = []
        for token_id, (start, end) in zip(encoding.ids, encoding.offsets, strict=True):
            split = self.splits.get(token_id)
            if split is None or any(in_tag[start:end]):
                ids.append(token_id)
            else:
                ids.extend(split)
        return ids


def suggest_token_splits(
    backend_tokenizer,
    word: str,
    splits: Mapping[str, Sequence[str]] | None = None,
) -> list[tuple[str, ...]]:
    """Suggest valid replacement token tuples for a single-token ``word``."""
    from tokenizers import Tokenizer

    if backend_tokenizer.token_to_id(word) is None:
        return []
    listed = () if splits is None else splits
    suggestions: list[tuple[str, ...]] = []
    # 1. Shorter-token split from the Unigram vocabulary with this token (and listed words) disabled.
    data = json.loads(backend_tokenizer.to_str())
    model = data.get("model", {})
    if model.get("type") == "Unigram" and model.get("vocab"):
        avoid = set(listed) | {word}
        for item in model["vocab"]:
            if item[0] in avoid:
                item[1] = -1e9
        reduced = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        reduced.no_padding()
        reduced.no_truncation()
        probe = (" " + word[1:]) if word.startswith(SPACE_PREFIX) else word
        pieces = tuple(
            reduced.id_to_token(i) for i in reduced.encode(probe, add_special_tokens=False).ids
        )
        if (
            len(pieces) >= 2
            and "".join(pieces) == word
            and all(backend_tokenizer.token_to_id(p) is not None for p in pieces)
            and not (set(pieces) & set(listed))
        ):
            suggestions.append(pieces)
    # 2. Single-token letter-case variants present in the vocabulary.
    lower = word.lower()
    variants = sorted(
        token
        for token in backend_tokenizer.get_vocab()
        if len(token) == len(word)
        and token.lower() == lower
        and token != word
        and token not in listed
    )
    for variant in variants:
        suggestions.append((variant,))
    return suggestions


def _check_normalized_words(splits: Mapping[str, Sequence[str]], source: str) -> None:
    for word in splits:
        raw = (" " + word[1:]) if word.startswith(SPACE_PREFIX) else word
        normalized = normalize_text(raw, preserve_tags=True)
        if normalized != raw:
            raise ValueError(
                f"{source}: {word!r} becomes {normalized!r} after normalize_text and would never match"
            )


def _load_released_backend_tokenizer():
    from .config import ModelConfig
    from .tokenizer import PretrainedTextTokenizer

    cfg = ModelConfig()
    return PretrainedTextTokenizer.from_pretrained(
        cfg.text_tokenizer_repo,
        add_bos=False,
        revision=cfg.text_encoder_revision,
        special_tokens=cfg.text_special_tokens_resolved,
        base_vocab_size=cfg.text_vocab_size,
    ).tokenizer.backend_tokenizer


def _inspect_word(backend_tokenizer, word: str, splits: Mapping[str, Sequence[str]]) -> list[str]:
    lines: list[str] = []
    targets = [word]
    if word.isascii() and backend_tokenizer.token_to_id(SPACE_PREFIX + word) is not None:
        targets.append(SPACE_PREFIX + word)
    for target in targets:
        raw = (" " + target[1:]) if target.startswith(SPACE_PREFIX) else target
        normalized = normalize_text(raw, preserve_tags=True)
        if normalized != raw:
            lines.append(f"{target}: normalized to {normalized!r} before tokenization")
        if backend_tokenizer.token_to_id(target) is None:
            encoded = [
                backend_tokenizer.id_to_token(i)
                for i in backend_tokenizer.encode(raw, add_special_tokens=False).ids
            ]
            lines.append(f"{target}: already multiple tokens: {'|'.join(encoded)}")
            continue
        if target in splits:
            lines.append(f"{target}: listed as {target}\t{'|'.join(splits[target])}")
            continue
        candidates = suggest_token_splits(backend_tokenizer, target, splits)
        if not candidates:
            lines.append(f"{target}: single token, no automatic split candidate found")
        else:
            formatted = ", ".join(f"{target}\t{'|'.join(c)}" for c in candidates)
            lines.append(f"{target}: single token -> {formatted}")
        # A listed word cannot be part of another word's replacement.
        used_by = [f"{w} ({'|'.join(tokens)})" for w, tokens in splits.items() if target in tokens]
        if used_by:
            lines.append(
                f"{target}: used in the replacement of {', '.join(used_by)}; "
                "to list it, change those lines too"
            )
    return lines


def main(argv: Sequence[str] | None = None, *, backend_tokenizer=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m irodori_tts.token_split",
        description=(
            "Validate irodori_tts/v5_token_splits.tsv, or inspect how words are tokenized in "
            f"{SPLIT_TOKENIZER_REPO}."
        ),
    )
    parser.add_argument(
        "words",
        nargs="*",
        help="Words to inspect (ASCII words also check their space-prefixed '▁' token).",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=TOKEN_SPLITS_PATH,
        help=f"TSV file to read (default: {TOKEN_SPLITS_PATH.name}).",
    )
    args = parser.parse_args(argv)

    splits = load_token_splits(args.path)
    tokenizer = backend_tokenizer or _load_released_backend_tokenizer()

    if args.words:
        for word in args.words:
            for line in _inspect_word(tokenizer, word.replace(" ", SPACE_PREFIX), splits):
                print(line)
        return 0

    _check_normalized_words(splits, args.path.name)
    RareTokenSplitter(tokenizer, splits)
    print(f"{args.path.name}: {len(splits)} entries OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
