from __future__ import annotations

import re
import unicodedata

SIMPLE_REPLACE_MAP: dict[str, str] = {
    "\t": " ",
    r"\[n\]": "",
    "[n]": "",
    "　": " ",
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}

REGEX_REPLACE_MAP = {
    re.compile(r"[▼♀♂《》≪≫①②③④⑤⑥]"): "",
    # Keep word boundaries and punctuation in English instead of joining words.
    re.compile(r"[\u02d7\u2010-\u2012\u2043\u2212]"): "-",
    re.compile(r"[\u2015\u2e3a\u2e3b]"): "—",
    re.compile(r"[\u23af\u23e4\u2500\u2501]"): "",
    re.compile(r"[\uff5e\u301C]"): "ー",
    re.compile(r"…{3,}"): "……",
}

# A complete [description] or <tag>, as written in the text.
ANNOTATION_TAG_PATTERN = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")

SCOPED_ANNOTATION_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")
SCOPED_ANNOTATION_TOKENS = tuple(
    token for name in SCOPED_ANNOTATION_TAGS for token in (f"<{name}>", f"</{name}>")
)


def strip_annotation_tags(text: str) -> str:
    """Remove annotation syntax/descriptions, retaining the enclosed spoken text."""
    return ANNOTATION_TAG_PATTERN.sub("", text)


def tag_dropout_text(text: str) -> str | None:
    """Return the training tag-drop variant only when spoken text remains."""
    stripped = strip_annotation_tags(text)
    return stripped if stripped != text and stripped.strip() else None


def strip_outer_brackets(text: str) -> str:
    pairs = {"「": "」", "『": "』", "（": "）", "【": "】", "(": ")"}

    while True:
        if len(text) < 2:
            break

        start_char = text[0]
        end_char = text[-1]

        if start_char in pairs and pairs[start_char] == end_char:
            depth = 0
            is_enclosing_all = True

            for i, char in enumerate(text):
                if char == start_char:
                    depth += 1
                elif char == end_char:
                    depth -= 1

                if depth == 0 and i < len(text) - 1:
                    is_enclosing_all = False
                    break

            if is_enclosing_all and depth == 0:
                text = text[1:-1]
                continue

        break

    return text


def normalize_text(text: str, *, preserve_tags: bool = False) -> str:
    """Normalize reading text, optionally preserving complete annotation tags verbatim.

    Protect tags before whole-text normalization so bracket stripping keeps its
    original scope instead of stripping brackets around each text fragment.
    Tag names and descriptions are not interpreted or restricted here.
    """
    tags: list[str] = []
    if preserve_tags:
        marker = "\ue000"
        while marker in text:
            marker = chr(ord(marker) + 1)

        def protect(match: re.Match) -> str:
            tags.append(match.group())
            return f"{marker}{len(tags) - 1}{marker}"

        text = ANNOTATION_TAG_PATTERN.sub(protect, text)

    for old, new in SIMPLE_REPLACE_MAP.items():
        text = text.replace(old, new)

    for pattern, replacement in REGEX_REPLACE_MAP.items():
        text = pattern.sub(replacement, text)

    text = strip_outer_brackets(text)

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("...", "…")
    text = text.replace("..", "…")

    for index, tag in enumerate(tags):
        text = text.replace(f"{marker}{index}{marker}", tag)

    return text
