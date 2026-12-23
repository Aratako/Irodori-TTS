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


def split_long_text(text: str, duration_scale: float) -> list[str]:
    """Split an overlong normalized transcript at natural breaks outside scoped tags."""
    # Record legal cuts as (spoken characters, text offset, preference). A closing
    # quote belongs to the preceding phrase. A decimal point is not a sentence end.
    cuts = []
    spoken = scope = brackets = 0
    priority = 4
    after_tag = False
    for match in re.finditer(ANNOTATION_TAG_PATTERN.pattern + r"|[\s\S]", text):
        unit = match.group()
        end = match.end()
        # Whitespace after a delivery tag must not move the cut past the tag.
        if after_tag and unit.isspace():
            continue
        if len(unit) > 1:
            if unit.startswith("</"):
                scope = max(0, scope - 1)
            elif unit.startswith("<"):
                scope += 1
            else:
                after_tag = True
                continue
        elif unit in "「『（(【":
            brackets += 1
            continue
        elif (
            unit in ('"', "'")
            and match.start() > 0
            and text[match.start() - 1].isspace()
            and end < len(text)
            and not text[end].isspace()
        ):
            # An opening quote after a break belongs to the following speech.
            continue
        elif unit in "」』）)】\"'":
            brackets = max(0, brackets - 1)
        elif unit in "。!?…\n" or (unit == "." and text[end : end + 1].isspace()):
            priority = int(brackets > 0)
        elif unit in "、,;:":
            priority = 2
        elif unit.isspace():
            priority = min(priority, 3)
        else:
            spoken += not unicodedata.category(unit).startswith("P")
            priority = 4
        after_tag = False
        if not scope and spoken:
            cuts.append((spoken, end, priority))

    # A short text can still exceed the token or duration budget. Halve the
    # spoken length in that case so a second split always makes progress.
    limit = max(1, int(100 / max(1.0, duration_scale)))
    if spoken <= limit:
        limit = max(1, spoken // 2)
    parts = []
    start = previous = i = 0
    while spoken - previous > limit:
        best = None
        while i < len(cuts) and cuts[i][0] <= previous + limit:
            count, end, priority = cuts[i]
            if count > previous and (best is None or priority <= best[2]):
                best = cuts[i]
            i += 1
        if best is None:
            # A single scoped span can be longer than the preferred chunk size.
            if i == len(cuts) or cuts[i][0] >= spoken:
                break
            best = cuts[i]
        previous, end, _ = best
        parts.append(text[start:end].strip())
        start = end
        while i and cuts[i - 1][1] > start:
            i -= 1
    parts.append(text[start:].strip())
    if len(parts) < 2:
        raise ValueError(
            "Text exceeds one pass and cannot be split outside a tag. Shorten the text or tagged span."
        )
    return parts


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
