"""The training dataset: window sampling, whole-clip durations, length repeats, tag dropout and
collation.
"""

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from irodori_tts.config import SamplingConfig
from irodori_tts.dataset import LatentTextDataset, TTSCollator, length_repeat_counts, sample_window
from irodori_tts.text_normalization import strip_annotation_tags
from irodori_tts.tokenizer import PretrainedTextTokenizer, encode_text_conditions
from tests.support import save_word_tokenizer


class WindowSamplingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_window_bounds_and_distribution(self):
        cfg = SamplingConfig()
        rng = random.Random(3)
        for n in (1, 24, 25, 26, 200, 750, 751, 1500):
            for _ in range(300):
                s, t, h = sample_window(n, cfg, rng)
                self.assertTrue(0 <= s < n and 0 < t <= n - s)
                self.assertTrue(0 <= h <= min(s, cfg.max_prefix_frames))
                if n <= 25:
                    self.assertEqual((s, t, h), (0, n, 0))
                else:
                    self.assertGreaterEqual(t, 25)
        # Every clip length is generated whole nine times out of ten; the rest are
        # continuations from anywhere in the clip.
        for n in (500, 1500):
            samples = [sample_window(n, cfg, rng) for _ in range(20000)]
            whole = sum(sample == (0, n, 0) for sample in samples) / len(samples)
            self.assertAlmostEqual(whole, 0.9 + 0.1 * 0.1 * 0.5, delta=0.01)
            continuation = sum(s > 0 for s, _, _ in samples) / len(samples)
            self.assertAlmostEqual(continuation, 0.09, delta=0.01)
        self.assertTrue(any(h > 750 for _, _, h in samples))
        self.assertTrue(any(s > 0 and t > 750 for s, t, _ in samples))
        capped = SamplingConfig(max_prefix_frames=100, full_probability=0)
        self.assertLessEqual(max(sample_window(1500, capped, rng)[2] for _ in range(2000)), 100)
        with self.assertRaises(ValueError):
            sample_window(1501, cfg, rng)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_dataset_preserves_full_duration_and_rejects_truncation(self):
        class Tokens:
            pad_token_id = 0

            def encode(self, text):
                return torch.ones(len(text.split()), dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(torch.randn(1000, 4), root / "audio.pt")
            row = {
                "text": "hello world",
                "voice_captions": ["low"],
                "style_captions": ["calm"],
                "latent_path": "audio.pt",
                "num_frames": 1000,
            }
            path = root / "manifest.jsonl"
            path.write_text(json.dumps(row) + "\n")
            ds = LatentTextDataset(path, 4, sampling=SamplingConfig())
            self.assertTrue((root / "manifest.jsonl.irodori_index.pt").is_file())
            ds.epoch = 3
            a = ds[0]
            b = ds[0]
            self.assertEqual(a["num_frames"], 1000)
            self.assertLessEqual(a["target_start"] + len(a["latent"]), 1000)
            self.assertEqual(a["text"], "hello world")
            torch.testing.assert_close(a["latent"], b["latent"])
            collator = TTSCollator(
                Tokens(),
                4,
                max_text_len=32,
                max_voice_len=32,
                max_style_len=32,
            )
            packed = collator([a])
            self.assertEqual(int(packed["num_frames"][0]), 1000)
            scoped = collator(
                [
                    {**a, "text": "<slow>hello</slow>", "style": "calm"},
                    {**a, "text": "hello", "style": "<slow>calm</slow>"},
                ]
            )
            self.assertEqual(scoped["has_scoped_tag"].tolist(), [True, False])
            with self.assertRaisesRegex(ValueError, "truncation"):
                TTSCollator(
                    Tokens(),
                    4,
                    max_text_len=1,
                    max_voice_len=32,
                    max_style_len=32,
                )([a])
            dp = LatentTextDataset(path, 4, sampling=SamplingConfig(), duration_only=True)[0]
            self.assertEqual(dp["num_frames"], 1000)
            self.assertEqual(len(dp["latent"]), 1)
            row["num_frames"] = 999
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "num_frames"):
                LatentTextDataset(path, 4, sampling=SamplingConfig())[0]
            row["num_frames"] = 1000
            for key in ("voice_captions", "style_captions"):
                for invalid in (["valid", ""], ["valid", "   "], ["valid", 123], "valid"):
                    with self.subTest(key=key, invalid=invalid):
                        malformed = {**row, key: invalid}
                        path.write_text(json.dumps(malformed) + "\n")
                        with self.assertRaisesRegex(ValueError, key):
                            LatentTextDataset(path, 4, sampling=SamplingConfig())[0]

    def test_rows_without_captions_have_no_caption_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(torch.randn(40, 4), root / "audio.pt")
            full = {
                "text": "hello",
                "voice_captions": ["low"],
                "style_captions": ["calm"],
                "latent_path": "audio.pt",
                "num_frames": 40,
            }
            no_voice = {k: v for k, v in full.items() if k != "voice_captions"}
            no_style = {**full, "style_captions": []}
            neither = {**no_voice, "style_captions": None}
            path = root / "manifest.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in (full, no_voice, no_style, neither)))
            data = LatentTextDataset(path, 4, sampling=SamplingConfig())
            items = [data[i] for i in range(4)]
            self.assertEqual([x["voice"] for x in items], ["low", "", "low", ""])
            self.assertEqual([x["style"] for x in items], ["calm", "calm", "", ""])
            save_word_tokenizer(root / "tokenizer")
            tokenizer = PretrainedTextTokenizer.from_pretrained(
                str(root / "tokenizer"), add_bos=False, base_vocab_size=4
            )
            batch = encode_text_conditions(
                tokenizer,
                [x["text"] for x in items],
                [x["voice"] for x in items],
                [x["style"] for x in items],
                max_text_len=16,
                max_voice_len=16,
                max_style_len=16,
            )
            self.assertEqual(batch["voice_mask"].any(1).tolist(), [True, False, True, False])
            self.assertEqual(batch["style_mask"].any(1).tolist(), [True, True, False, False])

    def test_persistent_workers_receive_epoch_and_preserve_padding_masks(self):
        class Tokens:
            pad_token_id = 0

            def encode(self, text):
                return torch.tensor([1, 2])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(torch.arange(400, dtype=torch.float32).reshape(100, 4), root / "latent.pt")
            path = root / "data.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "text": "words",
                        "latent_path": "latent.pt",
                        "num_frames": 100,
                        "voice_captions": ["low"],
                        "style_captions": ["calm"],
                    }
                )
                + "\n"
            )
            data = LatentTextDataset(
                path, 4, sampling=SamplingConfig(max_prefix_frames=30, full_probability=0)
            )
            collator = TTSCollator(Tokens(), 4, max_text_len=32, max_voice_len=32, max_style_len=32)
            loader = DataLoader(
                data, batch_size=1, collate_fn=collator, num_workers=1, persistent_workers=True
            )
            starts = []
            try:
                for epoch in (0, 1, 2):
                    data.epoch = epoch
                    actual = list(loader)[0]
                    expected = collator([data[0]])
                    torch.testing.assert_close(actual["latent"], expected["latent"])
                    self.assertEqual(
                        int(actual["target_start"][0]), int(expected["target_start"][0])
                    )
                    self.assertLessEqual(int(actual["prefix_mask"].sum()), 30)
                    starts.append(int(actual["target_start"][0]))
                self.assertGreater(len(set(starts)), 1)
            finally:
                loader._iterator._shutdown_workers()


class RepeatAndTagDropoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(12)

    def test_length_repeat_reads_long_clips_again_with_independent_draws(self):
        rules = [[1500, 4], [750, 2]]
        frames = torch.tensor([10, 750, 751, 1500, 1501, 3000])
        self.assertEqual(length_repeat_counts(frames, rules).tolist(), [1, 1, 2, 2, 4, 4])
        for bad in ([[750]], [[750, 0]], [[750, 2], [750, 3]]):
            with self.assertRaises(ValueError):
                length_repeat_counts(frames, bad)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i, n in enumerate((100, 1000, 1400)):
                torch.save(torch.randn(n, 4), root / f"{i}.pt")
                rows.append(
                    {
                        "text": "[calm]<slow>hello</slow>",
                        "voice_captions": ["low"],
                        "style_captions": ["calm"],
                        "latent_path": f"{i}.pt",
                        "num_frames": n,
                    }
                )
            path = root / "manifest.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            # Mostly continuation windows, so that repeated reads visibly differ.
            sampling = SamplingConfig(full_probability=0.2)
            rules = [[1200, 4], [750, 2]]
            plain = LatentTextDataset(path, 4, sampling=sampling)
            data = LatentTextDataset(path, 4, sampling=sampling, length_repeat=rules)
            self.assertEqual((len(plain), len(data), data.num_samples), (3, 7, 3))
            self.assertEqual(data.length_repeat_counts, {1: 1, 2: 1, 4: 1})
            self.assertEqual(data.read_sample.tolist(), [0, 1, 1, 2, 2, 2, 2])
            self.assertEqual(data.read_replica.tolist(), [0, 0, 1, 0, 1, 2, 3])
            self.assertEqual(
                data.length_bucket_values().tolist(), [100, 1000, 1000, 1400, 1400, 1400, 1400]
            )

            def window(item):
                return (
                    item["num_frames"],
                    item["target_start"],
                    len(item["latent"]),
                    len(item["prefix_latent"]),
                )

            # The first read of every clip is the read of a dataset without repeats.
            for read, sample in ((0, 0), (1, 1), (3, 2)):
                self.assertEqual(window(data[read]), window(plain[sample]))
            # Later reads are the same clip with their own window draw, stable per epoch.
            windows = set()
            for epoch in range(8):
                data.epoch = epoch
                reads = [window(data[i]) for i in range(3, 7)]
                self.assertEqual(reads, [window(data[i]) for i in range(3, 7)])
                self.assertTrue(all(w[0] == 1400 for w in reads))
                windows.update(reads)
            self.assertGreater(len(windows), 8)
            # Pickling for DataLoader workers keeps the read table.
            import pickle

            clone = pickle.loads(pickle.dumps(data))
            self.assertEqual(window(clone[6]), window(data[6]))

    def test_tag_dropout_preserves_audio_captions_and_full_duration(self):
        text = "[hesitant]そういうこと、<slow>って</slow>[pause]どういうこと？"
        plain = "そういうこと、ってどういうこと？"
        self.assertEqual(strip_annotation_tags(text), plain)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(torch.randn(1000, 4), root / "audio.pt")
            row = {
                "text": text,
                "voice_captions": ["low"],
                "style_captions": ["calm"],
                "latent_path": "audio.pt",
                "num_frames": 1000,
            }
            path = root / "manifest.jsonl"
            path.write_text(json.dumps(row) + "\n")
            for duration_only in (False, True):
                original = LatentTextDataset(
                    path, 4, sampling=SamplingConfig(), duration_only=duration_only
                )[0]
                dropped = LatentTextDataset(
                    path, 4, sampling=SamplingConfig(), duration_only=duration_only, tag_dropout=1
                )[0]
                self.assertEqual(original["text"], text)
                self.assertEqual(dropped["text"], plain)
                self.assertTrue(dropped["tag_dropped"])
                self.assertEqual(dropped["num_frames"], 1000)
                for key in ("voice", "style", "target_start"):
                    self.assertEqual(original[key], dropped[key])
                for key in ("latent", "prefix_latent", "ref_latent"):
                    torch.testing.assert_close(original[key], dropped[key])
            sampled = LatentTextDataset(path, 4, sampling=SamplingConfig(), tag_dropout=0.1)
            count = 0
            for epoch in range(500):
                sampled.epoch = epoch
                first, second = sampled[0], sampled[0]
                self.assertEqual(first["text"], second["text"])
                count += first["tag_dropped"]
            self.assertTrue(25 < count < 80, count)
            row["text"] = "[laugh]<slow></slow>"
            path.write_text(json.dumps(row) + "\n")
            empty = LatentTextDataset(path, 4, sampling=SamplingConfig(), tag_dropout=1)[0]
            self.assertEqual(empty["text"], row["text"])
            self.assertFalse(empty["tag_dropped"])
