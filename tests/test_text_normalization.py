"""Shared Japanese/English normalization and optional annotation preservation."""

import unittest

from irodori_tts.text_normalization import normalize_text


class TextNormalizationTests(unittest.TestCase):
    def test_english_word_boundaries_and_dashes_in_both_paths(self):
        text = "A well‑known e‐mail: I—really—don't know. 3–5 days, −5°C. Wait―what?"
        expected = "A well-known e-mail: I—really—don't know. 3–5 days, -5°C. Wait—what?"
        for preserve_tags in (False, True):
            with self.subTest(preserve_tags=preserve_tags):
                self.assertEqual(normalize_text(text, preserve_tags=preserve_tags), expected)

    def test_dash_normalization_preserves_annotations_and_japanese_rules(self):
        self.assertEqual(
            normalize_text(
                "[matter‑of‑fact―calm]<slow>well‑known</slow>。３〜５日！━─", preserve_tags=True
            ),
            "[matter‑of‑fact―calm]<slow>well-known</slow>。3ー5日!",
        )

    def test_annotated_sentence_keeps_its_tags(self):
        text = "[confused, hesitant]そういうこと、<slow>って</slow>[short pause]どういうこと？"
        self.assertEqual(normalize_text(text, preserve_tags=True), text[:-1] + "?")

    def test_tags_are_verbatim_and_body_is_normalized(self):
        text = "[Ａ–B;...\t?!]<SLOW>Ｈｅｌｌｏ...！</SLOW>[n]"
        self.assertEqual(
            normalize_text(text, preserve_tags=True),
            "[Ａ–B;...\t?!]<SLOW>Hello…!</SLOW>[n]",
        )

    def test_bracket_stripping_remains_whole_text(self):
        self.assertEqual(
            normalize_text("[Happy]「Ａ...」<slow>", preserve_tags=True),
            "[Happy]「A…」<slow>",
        )
        self.assertEqual(normalize_text("「[Happy]Ａ...」", preserve_tags=True), "[Happy]A…")

    def test_default_mode_strips_brackets_and_untagged_text_is_the_same_in_both(self):
        self.assertEqual(normalize_text("[n]「ＡＢＣ...？」"), "ABC…?")
        self.assertEqual(normalize_text("[n]「ＡＢＣ...？」", preserve_tags=True), "[n]「ABC…?」")
        for text in ("「Hello ＡＢＣ...？」", "😊そうです！", "No lowercase", "", "[unclosed..."):
            with self.subTest(text=text):
                self.assertEqual(normalize_text(text, preserve_tags=True), normalize_text(text))

    def test_placeholder_does_not_collide_with_input(self):
        text = "\ue0000\ue000[Ａ...]\ue001<slow>Ｂ！</slow>[n]"
        self.assertEqual(
            normalize_text(text, preserve_tags=True),
            "\ue0000\ue000[Ａ...]\ue001<slow>B!</slow>[n]",
        )
