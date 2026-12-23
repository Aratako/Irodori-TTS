"""Shared Japanese/English normalization and optional annotation preservation."""

import unittest

from irodori_tts.text_normalization import normalize_text, split_long_text


class TextNormalizationTests(unittest.TestCase):
    def test_split_keeps_opening_quotes_with_the_next_sentence(self):
        for quote in ('"', "'"):
            with self.subTest(quote=quote):
                speech = f"{quote}I agree.{quote}"
                self.assertEqual(split_long_text(f"He said. {speech}", 1), ["He said.", speech])
        self.assertEqual(split_long_text('"I agree!" He said.', 1), ['"I agree!"', "He said."])

    def test_split_prefers_sentences_and_keeps_tags_and_quotes(self):
        parts = [
            "[calm, slow]今日は晴れ。",
            "「明日は雨だ!」と彼は言った。",
            "<whisper>これは秘密、誰にも言わないで。</whisper>",
            "本当に?",
        ]
        self.assertEqual(split_long_text("".join(parts), 7.5), parts)
        self.assertEqual(
            split_long_text("今日は晴れ。" * 3, 10), ["今日は晴れ。今日は晴れ。", "今日は晴れ。"]
        )
        self.assertEqual(
            split_long_text("あいうえお、かきくけこ、さしすせそ。", 10),
            ["あいうえお、かきくけこ、", "さしすせそ。"],
        )
        self.assertEqual(
            split_long_text("あいうえおかきくけこさしすせそ。", 20),
            ["あいうえお", "かきくけこ", "さしすせそ。"],
        )

    def test_split_protects_nested_scopes_and_english_word_boundaries(self):
        span = "<slow>静かに、<soft>ゆっくり。</soft>次も。</slow>"
        self.assertEqual(split_long_text("前。" + span + "後。", 20), ["前。", span, "後。"])
        self.assertEqual(split_long_text("Only 3.14. One more.", 12), ["Only 3.14.", "One more."])
        with self.assertRaisesRegex(ValueError, "tag"):
            split_long_text(span, 20)

    def test_split_keeps_delivery_tags_with_the_following_words(self):
        for tags in ("[whispering]", "[pause] [whispering]", "[whispering]\n"):
            with self.subTest(tags=tags):
                self.assertEqual(
                    split_long_text(f"He said. {tags} I agree.", 1),
                    ["He said.", f"{tags} I agree."],
                )
        self.assertEqual(
            split_long_text("He said. I agree. [sigh]", 1), ["He said.", "I agree. [sigh]"]
        )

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
