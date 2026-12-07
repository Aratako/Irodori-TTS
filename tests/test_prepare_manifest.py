"""prepare_manifest.py: overlong clips are skipped whole, captions are optional but must be
well formed, tags are kept.
"""

import unittest
from types import SimpleNamespace

import torch

from irodori_tts.text_normalization import normalize_text
from prepare_manifest import _INVALID_CAPTIONS, _prepare_example


class PrepareManifestTests(unittest.TestCase):
    def test_max_seconds_skips_overlong_records_without_truncation(self):
        for channels in (1, 2):
            for limit, length in ((1.0, 7999), (1.0, 8000), (1.0, 8001), (None, 8001)):
                with self.subTest(channels=channels, limit=limit, length=length):
                    wav = torch.arange(length, dtype=torch.float32).repeat(channels, 1)
                    row = {
                        "text": "Full transcript.",
                        "audio": {"array": wav, "sampling_rate": 8000},
                        "voice_captions": ["low"],
                        "style_captions": ["calm"],
                    }
                    args = SimpleNamespace(
                        text_column="text",
                        audio_column="audio",
                        text_normalize=False,
                        voice_caption_column="voice_captions",
                        style_caption_column="style_captions",
                        speaker_columns=[],
                        min_sample_rate=0,
                        max_seconds=limit,
                    )
                    result = _prepare_example(7, row, args)
                    if limit is not None and length > 8000:
                        self.assertEqual(result.status, "skip", result.error)
                        self.assertEqual(result.skip_reason, "overlong_audio")
                        self.assertIsNone(result.wav)
                    else:
                        self.assertEqual(result.status, "ok", result.error)
                        self.assertEqual(result.text, row["text"])
                        self.assertEqual(result.voice_captions, ["low"])
                        self.assertEqual(result.style_captions, ["calm"])
                        self.assertEqual(result.sample_rate, 8000)
                        torch.testing.assert_close(result.wav, wav, rtol=0, atol=0)

    def test_caption_columns_are_optional_and_malformed_lists_are_errors(self):
        wav = torch.zeros(1, 80)
        args = SimpleNamespace(
            text_column="text",
            audio_column="audio",
            text_normalize=False,
            voice_caption_column="voice_captions",
            style_caption_column="style_captions",
            speaker_columns=[],
            min_sample_rate=0,
            max_seconds=None,
        )
        base = {
            "text": "Full transcript.",
            "audio": {"array": wav, "sampling_rate": 8000},
            "voice_captions": ["low"],
            "style_captions": ["calm"],
        }
        # A row may leave a caption out: no key, null or an empty list.
        for missing in ("voice_captions", "style_captions"):
            other = "style_captions" if missing == "voice_captions" else "voice_captions"
            for value in (None, [], "absent"):
                with self.subTest(missing=missing, value=value):
                    row = {**base, missing: value}
                    if value == "absent":
                        del row[missing]
                    result = _prepare_example(0, row, args)
                    self.assertEqual(result.status, "ok", result.error)
                    self.assertIsNone(getattr(result, missing))
                    self.assertEqual(getattr(result, other), base[other])
        # Without the options the dataset columns are not read at all.
        no_columns = SimpleNamespace(
            **{**vars(args), "voice_caption_column": None, "style_caption_column": None}
        )
        result = _prepare_example(0, base, no_columns)
        self.assertEqual(
            (result.status, result.voice_captions, result.style_captions), ("ok",) + (None,) * 2
        )
        for missing in ("voice_captions", "style_captions"):
            for value in ([""], ["low", 3], "low"):
                with self.subTest(missing=missing, value=value):
                    row = {**base, missing: value}
                    result = _prepare_example(0, row, args)
                    self.assertEqual(result.status, "error")
                    # This reason is the one the main loop turns into a fatal error.
                    self.assertEqual(result.skip_reason, _INVALID_CAPTIONS)
                    self.assertIn(missing, result.error)

    def test_text_normalization_preserves_tags(self):
        text = "[n][Ａ...];Ｈｅｌｌｏ？<slow>Ａ...</slow>"
        row = {
            "text": text,
            "voice_captions": ["low"],
            "style_captions": ["calm"],
            "audio": {"array": [0.0] * 80, "sampling_rate": 8000},
        }
        for enabled in (True, False):
            with self.subTest(normalize=enabled):
                args = SimpleNamespace(
                    text_column="text",
                    audio_column="audio",
                    text_normalize=enabled,
                    speaker_columns=[],
                    min_sample_rate=0,
                    max_seconds=None,
                    voice_caption_column="voice_captions",
                    style_caption_column="style_captions",
                )
                result = _prepare_example(0, row, args)
                self.assertEqual(result.status, "ok", result.error)
                expected = normalize_text(text, preserve_tags=True) if enabled else text
                self.assertEqual(result.text, expected)
