"""Split single-token words that Irodori-TTS v5 cannot read as one token, at inference.

The modernbert-ja Unigram vocabulary keeps many long phrases as a single token
("予めご了承", "源泉徴収票", "VSCode"). Some of them were rare in the TTS training data, and
v5 garbles or skips them when it receives them as one token, while it reads them correctly
from the shorter tokens they are made of. With ``RuntimeKey.split_rare_tokens`` the reading
text is tokenized as usual, and every token listed in the split dictionary
(split_dictionary.py) is then replaced by the tokens of its listed split. Nothing else
changes: the tokens around a listed word, and every word that is not listed, keep their
ordinary ids. The input text itself is never rewritten.

The dictionary covers only words that were found to be garbled as one token and read
correctly once split. A rare word that v5 reads correctly is not listed, because splitting it
can change its reading or its prosody; for the same reason there is no score threshold over
the whole vocabulary.

Annotation tags are not reading text and keep their ordinary tokens: scoped tags
(``<whisper>``) stay single tokens, and a ``[...]`` description is tokenized as in training.

The dictionary is written for the ``sbintuitions/modernbert-ja-310m`` vocabulary and does not
apply to checkpoints that use another tokenizer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .text_normalization import ANNOTATION_TAG_PATTERN

SPLIT_TOKENIZER_REPO = "sbintuitions/modernbert-ja-310m"


class RareTokenSplitter:
    """Encode text with the listed single-token words split, using a Unigram
    `tokenizers.Tokenizer`."""

    def __init__(self, backend_tokenizer, splits: Mapping[str, Sequence[str]]) -> None:
        from tokenizers import Tokenizer

        # A private copy: the caller's tokenizer keeps its own padding and truncation state.
        self.tokenizer = Tokenizer.from_str(backend_tokenizer.to_str())
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        # token id of a listed word -> ids of its pieces.
        self.splits: dict[int, tuple[int, ...]] = {}
        # Entries that name a token the vocabulary does not have. The dictionary is updated
        # on its own, so one bad entry must not stop the rest from working.
        self.unusable: list[str] = []
        for word, pieces in splits.items():
            ids = [self.tokenizer.token_to_id(token) for token in (word, *pieces)]
            if None in ids:
                self.unusable.append(word)
            else:
                self.splits[ids[0]] = tuple(ids[1:])

    def encode(self, text: str) -> list[int]:
        """Token ids of ``text``; annotation tags keep the ids of the unchanged tokenizer."""
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        in_tag = [False] * len(text)
        for match in ANNOTATION_TAG_PATTERN.finditer(text):
            in_tag[match.start() : match.end()] = [True] * (match.end() - match.start())
        ids: list[int] = []
        for token_id, (start, end) in zip(encoding.ids, encoding.offsets, strict=True):
            pieces = self.splits.get(token_id)
            if pieces is None or any(in_tag[start:end]):
                ids.append(token_id)
            else:
                ids.extend(pieces)
        return ids
