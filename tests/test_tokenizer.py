"""The text tokenizer: control tokens after the base vocabulary and splitting of misread words."""

import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.config import ModelConfig
from irodori_tts.duration_units import bracket_token_codes
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    clear_cached_runtime,
    get_cached_runtime,
)
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.text_normalization import (
    SCOPED_ANNOTATION_TOKENS,
    normalize_text,
    strip_annotation_tags,
)
from irodori_tts.token_split import (
    SPACE_PREFIX,
    SPLIT_TOKENIZER_REPO,
    RareTokenSplitter,
    load_token_splits,
    suggest_token_splits,
)
from irodori_tts.token_split import (
    main as token_split_main,
)
from irodori_tts.tokenizer import PretrainedTextTokenizer
from tests.support import save_word_tokenizer, tiny_backbone_config, tiny_config

# Two of the listed words, each one token in the released vocabulary.
SPLITS = load_token_splits()
RARE = ("源泉徴収票", "キン肉マン")


class ControlTokenTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(12)

    make_tokenizer = staticmethod(save_word_tokenizer)

    def test_control_token_ids_encoding_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tokenizer(root)
            tokens = SCOPED_ANNOTATION_TOKENS
            tokenizer = PretrainedTextTokenizer.from_pretrained(
                str(root), add_bos=False, special_tokens=tokens, base_vocab_size=4
            )
            self.assertEqual(tokenizer.vocab_size, 18)
            for index, token in enumerate(tokens):
                self.assertEqual(tokenizer.encode(token).tolist(), [4 + index])
            ids = tokenizer.encode("<slow>hello</slow>")
            self.assertEqual(ids.tolist(), [12, 2, 13])
            self.assertEqual(tokenizer.tokenizer.decode(ids, skip_special_tokens=True), "hello")
            self.assertEqual(tokenizer.encode("hello world").tolist(), [2, 3])
            tokenizer.tokenizer.save_pretrained(root / "export")
            reloaded = PretrainedTextTokenizer.from_pretrained(
                str(root / "export"), add_bos=False, special_tokens=tokens, base_vocab_size=4
            )
            torch.testing.assert_close(reloaded.encode("<slow>hello</slow>"), ids)
            with self.assertRaisesRegex(ValueError, "token order"):
                PretrainedTextTokenizer.from_pretrained(
                    str(root / "export"),
                    add_bos=False,
                    special_tokens=tuple(reversed(tokens)),
                    base_vocab_size=4,
                )


class TokenSplitListTests(unittest.TestCase):
    def test_malformed_lines_are_errors(self):
        good = (
            "# comment\n\n源泉徴収票\t源泉|徴収|票\tany note\n"
            "GOOGLE\tGoogle\tcase swap\n"
            "SOFTWARE\tSoft|ware\tcase split\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "splits.tsv"
            path.write_text(good, encoding="utf-8")
            self.assertEqual(
                load_token_splits(path),
                {
                    "源泉徴収票": ("源泉", "徴収", "票"),
                    "GOOGLE": ("Google",),
                    "SOFTWARE": ("Soft", "ware"),
                },
            )
            for bad, message in (
                ("源泉徴収票\t源泉|徴収|票", "splits.tsv, line 6"),  # listed twice
                ("キン肉マン", "splits.tsv, line 6"),
                ("キン肉マン\tキン肉マン", "splits.tsv, line 6"),
                ("キン肉マン\tキン||肉|マン", "splits.tsv, line 6"),
                ("キン肉マン\tキン|肉", "splits.tsv, line 6"),
                ("GOOGLE\tGOOGLE", "splits.tsv, line 6"),
                ("GOOGLE\tGoogl", "splits.tsv, line 6"),
            ):
                with self.subTest(bad):
                    path.write_text(good + bad + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_token_splits(path)

    def test_cli_checks_the_list_and_inspects_words(self):
        from tokenizers import Tokenizer
        from tokenizers.models import Unigram

        backend = Tokenizer(
            Unigram(
                [
                    ("<unk>", 0.0),
                    ("GOOGLE", -9.0),
                    ("Google", -4.0),
                    ("google", -5.0),
                    ("SOFTWARE", -9.0),
                    ("Soft", -4.0),
                    ("ware", -4.0),
                    ("源泉徴収票", -9.0),
                    ("源泉", -5.0),
                    ("徴収", -5.0),
                    ("票", -5.0),
                    ("徴", -6.0),
                    ("収", -6.0),
                ],
                unk_id=0,
            )
        )
        self.assertIn(("源泉", "徴収", "票"), suggest_token_splits(backend, "源泉徴収票"))
        self.assertIn(("Google",), suggest_token_splits(backend, "GOOGLE"))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.tsv"
            path.write_text("SOFTWARE\tSoft|ware\n源泉徴収票\t源泉|徴収|票\n", encoding="utf-8")

            def run(*words, path=path):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    token_split_main(["--path", str(path), *words], backend_tokenizer=backend)
                return out.getvalue()

            self.assertIn("2 entries OK", run())
            self.assertIn("GOOGLE\tGoogle", run("GOOGLE"))
            self.assertIn("listed as SOFTWARE\tSoft|ware", run("SOFTWARE"))
            self.assertNotIn("replacement", run("GOOGLE"))
            # A word that other lines are split into cannot be added on its own.
            shown = run("徴収")
            self.assertIn("徴収\t徴|収", shown)
            self.assertIn("used in the replacement of 源泉徴収票 (源泉|徴収|票)", shown)
            # Also report replacement usage when no automatic split candidate is found.
            no_candidate = run("票")
            self.assertIn("no automatic split candidate found", no_candidate)
            self.assertIn("used in the replacement of 源泉徴収票 (源泉|徴収|票)", no_candidate)
            with self.assertRaisesRegex(ValueError, "contains another listed word"):
                RareTokenSplitter(backend, {**load_token_splits(path), "徴収": ("徴", "収")})
            with self.assertRaises(FileNotFoundError):
                run(path=Path(tmp) / "missing.tsv")
            # Chaining one listed word into another is rejected.
            with self.assertRaisesRegex(ValueError, "contains another listed word"):
                RareTokenSplitter(
                    backend,
                    {"GOOGLE": ("google",), "google": ("Google",)},
                )


class RareTokenSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The released tokenizer is read from the local Hugging Face cache only.
        cfg = ModelConfig()
        try:
            cls.plain = PretrainedTextTokenizer.from_pretrained(
                cfg.text_tokenizer_repo,
                add_bos=cfg.text_add_bos,
                local_files_only=True,
                revision=cfg.text_encoder_revision,
                special_tokens=cfg.text_special_tokens_resolved,
                base_vocab_size=cfg.text_vocab_size,
            )
        except OSError as error:
            raise unittest.SkipTest(f"{SPLIT_TOKENIZER_REPO} is not cached locally") from error
        cls.split = cls.plain.with_rare_token_split()

    def pieces(self, tokenizer, text):
        return self.plain.tokenizer.convert_ids_to_tokens(tokenizer.encode(text).tolist())[1:]

    def test_unsplit_tokenizer_is_unchanged(self):
        hf = self.plain.tokenizer
        texts = [
            f"{RARE[0]}と{RARE[1]}が好き。",
            f"[{RARE[0]}]<whisper>{RARE[1]}</whisper>だよ。",
            "セブンイレブンで買う",
            "Hello world [laughs] ok",
        ]
        for text in texts:
            with self.subTest(text):
                expected = [hf.bos_token_id, *hf.encode(text, add_special_tokens=False)]
                # Making the splitting variant leaves the original tokenizer as it was.
                self.assertEqual(self.plain.encode(text).tolist(), expected)

    def test_only_listed_words_are_split(self):
        text = f"{RARE[0]}と{RARE[1]}が好き。"
        self.assertEqual(self.pieces(self.plain, text), [RARE[0], "と", RARE[1], "が好き", "。"])
        self.assertEqual(
            self.pieces(self.split, text),
            [*SPLITS[RARE[0]], "と", *SPLITS[RARE[1]], "が好き", "。"],
        )
        for other in ("楽天市場で買う", "おめでとうございます"):
            self.assertEqual(self.pieces(self.split, other), self.pieces(self.plain, other))
        # Case-variant 1-token swap and normalized case+split entries work in both EN and JP.
        self.assertIn("Google", self.pieces(self.split, "昨日、GOOGLEの話"))
        self.assertIn("Google", self.pieces(self.split, "Search on GOOGLE."))
        soft = self.pieces(self.split, "昨日、SOFTWAREの話")
        self.assertIn("Soft", soft)
        self.assertIn("ware", soft)
        self.assertIn("▁default", self.pieces(self.split, "The DEFAULT setting"))
        # Custom splits can be supplied programmatically without modifying the bundled file.
        custom = self.plain.with_rare_token_split({RARE[0]: SPLITS[RARE[0]]})
        self.assertEqual(
            self.pieces(custom, text),
            [*SPLITS[RARE[0]], "と", RARE[1], "が好き", "。"],
        )

    def test_every_listed_word_is_one_normalized_token_that_is_split_as_listed(self):
        backend = self.plain.tokenizer.backend_tokenizer
        listed = self.split.rare_token_splitter.splits
        self.assertEqual(len(listed), len(SPLITS))
        for word, tokens in SPLITS.items():
            raw = (" " + word[1:]) if word.startswith(SPACE_PREFIX) else word
            self.assertEqual(normalize_text(raw, preserve_tags=True), raw)
            ids = listed[backend.token_to_id(word)]
            self.assertEqual(tuple(backend.id_to_token(i) for i in ids), tokens)
            # A split into another listed word would leave that word garbled.
            self.assertFalse(set(tokens) & set(SPLITS), word)

    def test_annotation_tags_keep_their_tokens(self):
        cfg = ModelConfig()
        tags = cfg.text_special_tokens_resolved
        for tag in tags:
            ids = self.split.encode(tag, add_bos=False).tolist()
            self.assertEqual(ids, [cfg.text_vocab_size + tags.index(tag)])
        text = (
            f"<fast>{RARE[0]}</fast>[{RARE[1]} {RARE[0]}]{RARE[1]}。 "
            f"[{RARE[0]}]<whisper>{RARE[0]}</whisper>"
        )
        self.assertEqual(
            self.pieces(self.split, text),
            ["<fast>", *SPLITS[RARE[0]], "</fast>"]
            + ["[", RARE[1], "▁", RARE[0], "]"]
            + [*SPLITS[RARE[1]], "。"]
            + ["▁[", RARE[0], "]"]
            + ["<whisper>", *SPLITS[RARE[0]], "</whisper>"],
        )
        # Every [...] span has the tokens of the unsplit tokenizer, also where one token
        # joins the bracket with the character before it.
        plain = self.pieces(self.plain, text)
        split = self.pieces(self.split, text)
        for pieces in (plain, split):
            self.assertEqual("".join(pieces), text.replace(" ", "▁"))

        def bracket_spans(pieces):
            spans, current = [], None
            for piece in pieces:
                if "[" in piece:
                    current = []
                if current is not None:
                    current.append(piece)
                if "]" in piece:
                    spans.append(current)
                    current = None
            return spans

        self.assertEqual(bracket_spans(split), bracket_spans(plain))
        self.assertEqual(len(bracket_spans(split)), 2)
        # An unclosed bracket is ordinary text, as for the Duration Predictor's units.
        self.assertEqual(self.pieces(self.split, f"[{RARE[0]}"), ["[", *SPLITS[RARE[0]]])

    def runtime(self, model, **key):
        codec = SimpleNamespace(
            sample_rate=50,
            decode_sample_rate=50,
            decode_hop_length=2,
            model=SimpleNamespace(hop_length=2),
            decode_latent=lambda z: z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1),
        )
        with patch(
            "irodori_tts.inference_runtime.SilentCipherWatermarker",
            return_value=SimpleNamespace(ready=False),
        ):
            return InferenceRuntime(
                key=RuntimeKey(checkpoint="model.safetensors", model_device="cpu", **key),
                model_cfg=model.cfg,
                train_cfg={
                    "max_text_len": 64,
                    "sampling": {"max_clip_frames": 200, "max_prefix_frames": 7},
                },
                model=model,
                tokenizer=self.plain,
                codec=codec,
            )

    def test_cached_runtime_switches_splitting_without_loading_again(self):
        model = SimpleNamespace(
            cfg=ModelConfig(),
            parameters=lambda: iter([torch.zeros(1)]),
        )
        loaded = []

        def from_key(key):
            loaded.append(key)
            runtime = self.runtime(model, split_rare_tokens=key.split_rare_tokens)
            runtime.key = key
            runtime.unload = lambda: None
            return runtime

        self.addCleanup(clear_cached_runtime)
        clear_cached_runtime()
        off = RuntimeKey(checkpoint="model.safetensors", model_device="cpu")
        on = replace(off, split_rare_tokens=True)
        with patch.object(InferenceRuntime, "from_key", side_effect=from_key):
            runtime, loaded_now = get_cached_runtime(on)
            self.assertTrue(loaded_now)
            for key, pieces in ((off, [RARE[0]]), (on, list(SPLITS[RARE[0]])), (off, [RARE[0]])):
                self.assertEqual(get_cached_runtime(key), (runtime, False))
                self.assertEqual(runtime.key, key)
                self.assertEqual(self.pieces(runtime.tokenizer, RARE[0]), pieces)
                self.assertIs(runtime.caption_tokenizer, self.plain)
            self.assertEqual(loaded, [on])
            # A direct switch of the shared runtime does not hide what the next key asks for,
            # in either direction (off -> set(True) -> off and on -> set(False) -> on).
            for key, direct, pieces in (
                (off, True, [RARE[0]]),
                (off, False, [RARE[0]]),
                (on, False, list(SPLITS[RARE[0]])),
                (on, True, list(SPLITS[RARE[0]])),
            ):
                self.assertEqual(get_cached_runtime(key), (runtime, False))
                runtime.set_split_rare_tokens(direct)
                self.assertIs(runtime.key.split_rare_tokens, direct)
                self.assertEqual(get_cached_runtime(key), (runtime, False))
                self.assertEqual(runtime.key, key)
                self.assertEqual(self.pieces(runtime.tokenizer, RARE[0]), pieces)
            runtime.set_split_rare_tokens(1)
            self.assertIs(runtime.key.split_rare_tokens, True)
            runtime.set_split_rare_tokens(0)
            self.assertIs(runtime.key.split_rare_tokens, False)
            self.assertEqual(loaded, [on])
            # Any other change still loads, also after a direct switch.
            runtime.set_split_rare_tokens(False)
            other = replace(on, model_precision="bf16")
            reloaded, loaded_now = get_cached_runtime(other)
            self.assertTrue(loaded_now)
            self.assertIsNot(reloaded, runtime)
            self.assertEqual(loaded, [on, other])
            self.assertEqual(get_cached_runtime(other), (reloaded, False))
            clear_cached_runtime()
            self.assertTrue(get_cached_runtime(other)[1])

    def test_inference_splits_the_reading_text_only(self):
        torch.manual_seed(0)
        released = ModelConfig()
        cfg = tiny_config(
            text_tokenizer_repo=released.text_tokenizer_repo,
            text_encoder_revision=released.text_encoder_revision,
            text_vocab_size=released.text_vocab_size,
            text_special_tokens=list(released.text_special_tokens),
            use_duration_predictor=True,
        )
        model = TextToLatentRFDiT(
            cfg,
            pretrained_backbone_config=tiny_backbone_config(cfg.text_vocab_size).to_dict(),
            load_pretrained_backbone_weights=False,
        ).eval()
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            # Built without pretrained weights, the backbones hold uninitialized memory.
            for backbone in (model.pretrained_text_backbone, model.pretrained_caption_backbone):
                for name, parameter in backbone.named_parameters():
                    if name.endswith("norm.weight"):
                        parameter.fill_(1.0)
                    else:
                        parameter.normal_(std=0.02, generator=generator)
            model.out_proj.weight.normal_(std=0.1, generator=generator)
        model.duration_predictor.set_bracket_codes(
            bracket_token_codes(self.plain.tokenizer, cfg.text_vocab_size_resolved)
        )
        default = self.runtime(model)
        self.assertIs(default.tokenizer, self.plain)
        self.assertIs(default.caption_tokenizer, self.plain)
        splitting = self.runtime(model, split_rare_tokens=True)
        self.assertIs(splitting.caption_tokenizer, self.plain)
        # The words are listed for the vocabulary of one tokenizer.
        other = replace(cfg, text_tokenizer_repo="another/tokenizer")
        stub = SimpleNamespace(cfg=other, parameters=model.parameters)
        self.assertIs(self.runtime(stub, split_rare_tokens=True).tokenizer, self.plain)

        text = f"[笑い]<whisper>{RARE[0]}</whisper>と{RARE[1]}が好き。"
        request = SamplingRequest(
            text=text,
            voice_caption=f"{RARE[0]}の応援団のような声",
            style_caption=f"{RARE[1]}を語るように",
            max_seconds=0.5,
            num_steps=2,
            seed=3,
            cfg_scale_tag=5.0,
        )

        def ids(tokenizer, value):
            return tokenizer.encode(value).tolist()

        def run(runtime, request):
            with (
                patch.object(model, "encode_conditions", wraps=model.encode_conditions) as encode,
                patch.object(
                    model, "duration_log_frames", wraps=model.duration_log_frames
                ) as predict,
            ):
                result = runtime.synthesize(request, log_fn=lambda _: None)
            self.assertGreater(result.audio.shape[-1], 0)
            self.assertTrue(torch.isfinite(result.audio).all())
            predict.assert_called_once()
            self.assertEqual(encode.call_count, 2 if request.original_text else 1)
            return predict.call_args.args[1], encode.call_args.args[0]

        for runtime, tokenizer in ((default, self.plain), (splitting, self.split)):
            with self.subTest(split=tokenizer is self.split):
                duration, sampling = run(runtime, request)
                # The Duration Predictor and the DiT read the same ids.
                self.assertEqual(duration.tolist(), [ids(tokenizer, text)])
                self.assertEqual(sampling["text_ids"].tolist(), [ids(tokenizer, text)])
                # Tag guidance compares against the same words without their tags.
                self.assertEqual(
                    sampling["untagged_ids"].tolist(),
                    [ids(tokenizer, strip_annotation_tags(text))],
                )
                # Captions describe, they are not read: always the unchanged tokenizer.
                self.assertEqual(
                    sampling["voice_ids"].tolist(),
                    [ids(self.plain, "Voice: " + request.voice_caption)],
                )
                self.assertEqual(
                    sampling["style_ids"].tolist(),
                    [ids(self.plain, "Style: " + request.style_caption)],
                )
        self.assertGreater(len(ids(self.split, text)), len(ids(self.plain, text)))

        # A continuation conditions the DiT on the whole transcript and predicts the
        # duration of the new text; both are split.
        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp) / "history.pt"
            torch.save(torch.randn(20, cfg.latent_dim), history)
            original = f"{RARE[1]}の話。"
            duration, sampling = run(
                splitting,
                replace(request, original_text=original, continuation_latent=str(history)),
            )
        self.assertEqual(duration.tolist(), [ids(self.split, text)])
        self.assertEqual(sampling["text_ids"].tolist(), [ids(self.split, original + text)])

        # The text limit counts the tokens the model receives.
        limit = len(ids(self.plain, text))
        run(default, replace(request, max_text_len=limit))
        with self.assertRaisesRegex(ValueError, f"tokens outside \\[1,{limit}\\]"):
            run(splitting, replace(request, max_text_len=limit))
