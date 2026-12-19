"""prepare_manifest.py: overlong clips are skipped whole, captions are optional but must be
well formed, tags are kept, and row failures are reported with their exception.
"""

import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace

import torch

from irodori_tts.text_normalization import normalize_text
from prepare_manifest import _INVALID_CAPTIONS, _ErrorReporter, _format_exception, _prepare_example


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

    def test_row_failures_name_the_exception(self):
        self.assertEqual(_format_exception(ValueError("bad audio")), "ValueError: bad audio")
        # An exception with no message is still identified by its type.
        self.assertEqual(_format_exception(RuntimeError()), "RuntimeError")
        args = SimpleNamespace(
            text_column="text",
            audio_column="audio",
            text_normalize=False,
            voice_caption_column=None,
            style_caption_column=None,
            speaker_columns=[],
            min_sample_rate=0,
            max_seconds=None,
        )
        result = _prepare_example(3, {"text": "hi", "audio": {}}, args)
        self.assertEqual((result.status, result.skip_reason), ("skip", "audio_decode"))
        self.assertIn("ValueError", result.error)

    def test_error_reporter_prints_first_failures_of_each_kind_only(self):
        reporter = _ErrorReporter("[rank 0/2] ")
        out = io.StringIO()
        with redirect_stderr(out):
            for idx in range(_ErrorReporter._MAX_PER_REASON + 3):
                reporter.report(idx, "audio_decode", "RuntimeError: no FFmpeg")
            reporter.report(-1, "dataset_iter_error", "OSError: gone")
            reporter.report(9, "empty_text", None)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "[rank 0/2] row 0: audio_decode: RuntimeError: no FFmpeg")
        # The cap applies per reason: later audio_decode failures are not printed, the
        # suppression is announced once, and another kind still gets through.
        self.assertEqual(
            sum("audio_decode: RuntimeError" in line for line in lines),
            _ErrorReporter._MAX_PER_REASON,
        )
        self.assertEqual(sum("counted but not printed" in line for line in lines), 1)
        self.assertIn("[rank 0/2] dataset: dataset_iter_error: OSError: gone", lines)
        self.assertFalse(any("empty_text" in line for line in lines))
