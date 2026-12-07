"""Starting weights of a run: initialization from the v4.1 weights or a checkpoint, and new control
tokens.
"""

import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch
from transformers import AutoModel

from irodori_tts.checkpoint import LoadedCheckpoint, check_model_config_compatibility
from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.initialization import initialize, read_source_model_config, read_v41_model_config
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.optim import build_optimizer
from irodori_tts.text_normalization import SCOPED_ANNOTATION_TOKENS
from irodori_tts.tokenizer import PretrainedTextTokenizer
from irodori_tts.training.checkpoint_init import (
    apply_base_initialization,
    resolve_special_token_init,
)
from tests.support import (
    TINY_SPECIAL_TOKENS,
    batch,
    make_nonzero,
    roundtrip_checkpoint,
    save_tiny_backbone,
    save_word_tokenizer,
    tiny_config,
    v41_config,
    v41_source,
    v41_target,
)


class InitializationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_initialization_source_is_a_v5_checkpoint_or_the_published_v41_layout(self):
        cfg = tiny_config()
        self.assertEqual(read_source_model_config(asdict(cfg)), (cfg, False))
        described, is_v41 = read_source_model_config(v41_config())
        self.assertTrue(is_v41)
        # The v5 view has no control tokens and says nothing about a Duration Predictor.
        duration_defaults = {
            name: getattr(ModelConfig(), name)
            for name in ("duration_hidden_dim", "duration_layers", "duration_dropout")
        }
        self.assertEqual(replace(cfg, text_special_tokens=[], **duration_defaults), described)
        # Settings that are None in a v4.1 config mean "as the text/model setting".
        unset = dict.fromkeys(
            ("caption_dim", "speaker_mlp_ratio", "caption_tokenizer_repo", "caption_add_bos")
        )
        self.assertEqual(
            read_v41_model_config(v41_config(**unset)),
            replace(described, speaker_mlp_ratio=cfg.mlp_ratio, prefix_mlp_ratio=cfg.mlp_ratio),
        )
        self.assertEqual(
            read_v41_model_config({**v41_config(), "text_special_tokens": []}), described
        )
        for change, message in (
            ({"use_speaker_condition": False}, "use_speaker_condition=False"),
            ({"use_speaker_condition": None}, "use_speaker_condition=None"),
            ({"use_caption_condition": False}, "use_caption_condition=False"),
            ({"latent_patch_size": 2}, "latent_patch_size=2"),
            ({"text_encoder_type": "scratch"}, "text_encoder_type='scratch'"),
            ({"pretrained_projector_type": "linear"}, "pretrained_projector_type='linear'"),
            ({"caption_tokenizer_repo": "other"}, "caption_tokenizer_repo='other' differs"),
            ({"caption_add_bos": False}, "caption_add_bos=False differs"),
            ({"caption_vocab_size": 7}, "caption_vocab_size=7 differs"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                read_source_model_config(v41_config(**change))
        with self.assertRaisesRegex(ValueError, "cannot have text control tokens"):
            read_source_model_config({**v41_config(), "text_special_tokens": ["<slow>"]})

        # Anything else is reported as one error that names the supported formats.
        supported = "expected a v5 checkpoint or the published v4.1 weights"
        missing = v41_config()
        del missing["speaker_layers"]
        prefix = {name: getattr(cfg, name) for name in asdict(cfg) if name.startswith("prefix_")}
        for name, raw in (
            ("unknown v4.1 key", {**v41_config(), "extra": 1}),
            ("missing v4.1 key", missing),
            ("v4.1 config with v5 fields", {**v41_config(), **prefix}),
            ("v5 config with an unknown key", {**asdict(cfg), "extra": 1}),
            ("empty", {}),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, supported):
                read_source_model_config(raw)
        with self.assertRaisesRegex(ValueError, r"expected the published v4.1.*\['extra'\]"):
            read_v41_model_config({**v41_config(), "extra": 1})
        with self.assertRaisesRegex(ValueError, r"missing keys: \['speaker_layers'\]"):
            read_v41_model_config(missing)

        # The v4.1 Duration Predictor is never carried over, whatever the caller asks for.
        source, source_config = v41_source()
        model = v41_target(tiny_config(use_duration_predictor=True))
        audit = initialize(
            model, {"model": source, "model_config": source_config}, reset_duration=False
        )
        duration = {key for key in model.state_dict() if key.startswith("duration_predictor.")}
        self.assertTrue(duration)
        self.assertLessEqual(duration, set(audit["fresh"]))
        self.assertEqual(
            set(audit["discarded"]), {k for k in source if k.startswith("duration_predictor.")}
        )
        with self.assertRaisesRegex(ValueError, "requires RF weights"):
            initialize(
                v41_target(tiny_config()),
                {
                    "model": source,
                    "model_config": {**source_config, "flow_parameterization": "meanflow"},
                },
            )

    def test_v41_weights_initialize_every_module_and_survive_export(self):
        source, source_config = v41_source()
        model = v41_target(tiny_config()).eval()
        audit = initialize(model, {"model": source, "model_config": source_config})
        # The v4.1 Duration Predictor is dropped; only the history projections are new.
        duration_keys = {key for key in source if key.startswith("duration_predictor.")}
        self.assertEqual(len(duration_keys), 15)
        self.assertEqual(set(audit["discarded"]), duration_keys)
        self.assertEqual(
            set(audit["fresh"]),
            {
                f"blocks.{index}.attention.{projection}_latent.weight"
                for index in range(model.cfg.num_layers)
                for projection in ("wk", "wv")
            },
        )
        # Every other v5 tensor is a copy of exactly one v4.1 tensor: the prefix encoder
        # starts as the reference encoder, Style as the caption encoder, the caption
        # backbone as the shared backbone, and Voice and Style K/V as the caption K/V.
        renamed = (
            ("prefix_encoder.", "speaker_encoder."),
            ("prefix_norm.", "speaker_norm."),
            ("style_encoder.", "caption_encoder."),
            ("style_norm.", "caption_norm."),
            ("pretrained_caption_backbone.", "pretrained_text_backbone."),
        )

        def source_key(key):
            for new, old in renamed:
                if key.startswith(new):
                    return old + key[len(new) :]
            for name in ("_voice.weight", "_style.weight"):
                if key.endswith(name):
                    return key[: -len(name)] + "_caption.weight"
            return key

        state = model.state_dict()
        base_rows = model.cfg.text_vocab_size
        new_rows = len(model.cfg.text_special_tokens)
        embeddings = model.condition_token_embedding_keys()
        self.assertEqual(len(embeddings), 2)
        used = set()
        for key, value in state.items():
            if key in audit["fresh"]:
                continue
            used.add(source_key(key))
            expected = source[source_key(key)]
            with self.subTest(key=key):
                if key in embeddings:
                    # Appended control-token rows start at the mean of the copied rows.
                    torch.testing.assert_close(value[:base_rows], expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        value[base_rows:], expected.mean(0).expand(new_rows, -1), rtol=0, atol=1e-7
                    )
                else:
                    torch.testing.assert_close(value, expected, rtol=0, atol=0)
        self.assertEqual(used, source.keys() - duration_keys)
        self.assertEqual(
            {entry["key"] for entry in audit["expanded"]},
            {
                name + ".backbone.embeddings.tok_embeddings.weight"
                for name in ("pretrained_text_backbone", "pretrained_caption_backbone")
            },
        )
        # Modules that start from the same v4.1 tensors do not share storage.
        for first, second in (
            (model.speaker_encoder, model.prefix_encoder),
            (model.speaker_norm, model.prefix_norm),
            (model.caption_encoder, model.style_encoder),
            (model.caption_norm, model.style_norm),
            (model.pretrained_text_backbone, model.pretrained_caption_backbone),
        ):
            for a, b in zip(first.parameters(), second.parameters(), strict=True):
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
        with torch.no_grad():
            c = model.encode_conditions(batch())
            captions = torch.cat((c.voice, c.style), 1)
            head_shape = (model.cfg.num_heads, model.cfg.model_dim // model.cfg.num_heads)
            for index, block in enumerate(model.blocks):
                attention = block.attention
                self.assertNotEqual(
                    attention.wk_voice.weight.data_ptr(), attention.wk_style.weight.data_ptr()
                )
                self.assertNotEqual(
                    attention.wv_voice.weight.data_ptr(), attention.wv_style.weight.data_ptr()
                )
                # The split projects the same K/V at migration, in the same token order:
                # the v4.1 caption K/V of [voice, style], computed from the source tensors.
                name = f"blocks.{index}.attention."
                old_k = (captions @ source[name + "wk_caption.weight"].T).unflatten(-1, head_shape)
                old_k = old_k * torch.rsqrt(old_k.square().mean(-1, keepdim=True) + 1e-5)
                old_k = old_k * source[name + "k_norm.weight"]
                old_v = (captions @ source[name + "wv_caption.weight"].T).unflatten(-1, head_shape)
                voice_k, voice_v, style_k, style_v = attention.project_context(c)[-6:-2]
                torch.testing.assert_close(torch.cat((voice_k, style_k), 1), old_k)
                torch.testing.assert_close(torch.cat((voice_v, style_v), 1), old_v)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            restored = roundtrip_checkpoint(model, path)
            for k, v in state.items():
                torch.testing.assert_close(v, restored.state_dict()[k])
        bad = dict(source)
        del bad["out_proj.weight"]
        with self.assertRaisesRegex(ValueError, "missing"):
            initialize(model, {"model": bad, "model_config": source_config})
        # A v4.1 file without a reference encoder cannot seed the prefix encoder.
        with self.assertRaisesRegex(ValueError, "use_speaker_condition"):
            initialize(
                model,
                {"model": source, "model_config": v41_config(use_speaker_condition=False)},
            )

    def test_text_and_caption_backbones_start_as_separate_copies(self):
        source, source_config = v41_source()
        model = v41_target(tiny_config())
        initialize(model, {"model": source, "model_config": source_config})
        base_rows = model.cfg.text_vocab_size
        for (name, a), b in zip(
            model.pretrained_text_backbone.named_parameters(),
            model.pretrained_caption_backbone.parameters(),
            strict=True,
        ):
            # Both backbones start as the single v4.1 backbone, in separate storage.
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertNotEqual(a.data_ptr(), b.data_ptr())
            torch.testing.assert_close(
                a[:base_rows] if name.endswith("tok_embeddings.weight") else a,
                source["pretrained_text_backbone." + name],
                rtol=0,
                atol=0,
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pretrained.safetensors"
            restored = roundtrip_checkpoint(model, path)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key])
        make_nonzero(model)
        b = batch()
        model(
            batch=b, x_t=b["latent"], t=torch.ones(2) * 0.5, latent_mask=b["latent_mask"]
        ).square().mean().backward()
        self.assertTrue(
            any(p.grad is not None for p in model.pretrained_caption_backbone.parameters())
        )
        opt = build_optimizer(model, TrainConfig(optimizer="adamw"))
        backbone_ids = {id(p) for p in model.pretrained_caption_backbone.parameters()}
        for group in opt.param_groups:
            if any(id(p) in backbone_ids for p in group["params"]):
                self.assertEqual(group["lr"], 1e-5)

    def test_base_initialization_checks_semantics_beyond_weight_shapes(self):
        state, source_config = v41_source()
        source = LoadedCheckpoint(state, source_config, None, None)

        def migrate(cfg, checkpoint=source, allow_new_tokens=True):
            target = v41_target(cfg)
            apply_base_initialization(
                target,
                model_cfg=cfg,
                base_init={"mode": "checkpoint", "checkpoint_path": "/tmp/v41.safetensors"},
                is_main_process=False,
                allow_new_tokens=allow_new_tokens,
                preloaded_checkpoint=checkpoint,
            )
            return target

        # The DP can change; prefix initialization requires the reference architecture.
        migrated = migrate(tiny_config(use_duration_predictor=True, duration_hidden_dim=32))
        torch.testing.assert_close(migrated.out_proj.weight, state["out_proj.weight"])
        self.assertEqual(
            set(migrated.initialization_audit["discarded"]),
            {key for key in state if key.startswith("duration_predictor.")},
        )
        for field, value in (("prefix_layers", 2), ("prefix_heads", 4), ("prefix_patch_size", 2)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                migrate(tiny_config(**{field: value}))
        for field, value in (
            ("text_tokenizer_repo", "different-tokenizer"),
            ("text_encoder_revision", "different-revision"),
            ("text_add_bos", False),
            ("num_heads", 2),
        ):
            expected = "tokenizer_repo" if field == "text_tokenizer_repo" else field
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, expected):
                migrate(tiny_config(**{field: value}))
        # v4.1 has no control tokens: only full RF training may start from it.
        with self.assertRaisesRegex(ValueError, "full RF training first"):
            migrate(tiny_config(), allow_new_tokens=False)


class ControlTokenInitializationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(12)

    make_tokenizer = staticmethod(save_word_tokenizer)

    def test_new_control_token_rows_initialization_gradients_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tokenizer(root)
            save_tiny_backbone(root, vocab_size=4)
            common = {
                "text_tokenizer_repo": str(root),
                "caption_tokenizer_repo": str(root),
                "text_vocab_size": 4,
                "caption_vocab_size": 4,
                "text_add_bos": False,
                "caption_add_bos": False,
            }
            cfg = tiny_config(
                text_special_tokens=list(SCOPED_ANNOTATION_TOKENS),
                **{key: value for key, value in common.items() if key.startswith("text_")},
            )
            new = TextToLatentRFDiT(cfg)
            hub_embedding = AutoModel.from_pretrained(root).get_input_embeddings().weight
            new_embedding = new.pretrained_text_backbone.backbone.get_input_embeddings().weight
            torch.testing.assert_close(new_embedding[:4], hub_embedding, rtol=0, atol=0)
            torch.testing.assert_close(
                new_embedding[4:], hub_embedding.mean(0).expand(14, -1), atol=1e-5, rtol=0
            )
            # A fine-tuned v4.1 source differs from the HF initialization. Training
            # allocates the v5 backbone without pretrained weights on this path.
            old_state, old_config = v41_source(**common)
            old_rows = old_state[
                "pretrained_text_backbone.backbone.embeddings.tok_embeddings.weight"
            ]
            self.assertFalse(torch.allclose(old_rows, hub_embedding, atol=0.01))
            saved_rows = old_rows.clone()
            new = v41_target(cfg)
            apply_base_initialization(
                new,
                model_cfg=cfg,
                base_init={"mode": "checkpoint", "checkpoint_path": str(root / "old.pt")},
                is_main_process=False,
                allow_new_tokens=True,
                preloaded_checkpoint=LoadedCheckpoint(old_state, old_config, None, None),
            )
            embedding = new.pretrained_text_backbone.backbone.get_input_embeddings().weight
            self.assertEqual(embedding.shape, (18, hub_embedding.shape[1]))
            torch.testing.assert_close(
                embedding[:4],
                saved_rows,
                rtol=0,
                atol=0,
            )
            # New rows start at the mean of the copied rows, not at the placeholder
            # values the freshly constructed backbone happened to hold.
            torch.testing.assert_close(
                embedding[4:], old_rows.mean(dim=0).expand(14, -1), rtol=0, atol=1e-7
            )
            self.assertEqual(new.initialization_audit["expanded"][0]["new_row_init"], ["mean"] * 14)
            # Chosen vocabulary rows: one token copies its row, several are averaged,
            # and tokens without an entry keep the mean of all rows.
            tokenizer = PretrainedTextTokenizer.from_pretrained(
                str(root), add_bos=False, special_tokens=cfg.text_special_tokens, base_vocab_size=4
            )
            sources = resolve_special_token_init(
                {"<whisper>": ["hello"], "</whisper>": ["hello", "world"]},
                cfg.text_special_tokens_resolved,
                tokenizer,
                4,
            )
            self.assertEqual(sources[:3], [[2], [2, 3], None])
            fresh = TextToLatentRFDiT(cfg)
            hf_rows = (
                fresh.pretrained_text_backbone.backbone.get_input_embeddings()
                .weight[:4]
                .detach()
                .clone()
            )
            apply_base_initialization(
                fresh,
                model_cfg=cfg,
                base_init=None,
                is_main_process=False,
                new_row_sources=sources,
            )
            expected = torch.cat(
                [
                    hf_rows,
                    hf_rows[2:3],
                    hf_rows[2:4].mean(0, keepdim=True),
                    hf_rows.mean(0).expand(12, -1),
                ]
            )
            for key in fresh.condition_token_embedding_keys():
                torch.testing.assert_close(fresh.state_dict()[key], expected, rtol=0, atol=0)
            self.assertEqual(len(fresh.initialization_audit["expanded"]), 2)
            for entry in fresh.initialization_audit["expanded"]:
                self.assertEqual(entry["new_row_init"], [[2], [2, 3]] + ["mean"] * 12)
            chosen = TextToLatentRFDiT(cfg)
            audit = initialize(
                chosen,
                {"model": old_state, "model_config": old_config},
                new_row_sources=sources,
            )
            for backbone in (chosen.pretrained_text_backbone, chosen.pretrained_caption_backbone):
                rows = backbone.backbone.get_input_embeddings().weight
                torch.testing.assert_close(rows[4], old_rows[2], rtol=0, atol=0)
                torch.testing.assert_close(rows[5], old_rows[2:4].mean(0), rtol=0, atol=1e-7)
                torch.testing.assert_close(rows[6], old_rows.mean(0), rtol=0, atol=1e-7)
            self.assertEqual(audit["expanded"][0]["new_row_init"][:3], [[2], [2, 3], "mean"])
            for mapping, message in (
                ({"<loud>": ["hello"]}, "not control tokens"),
                ({"<slow>": ["missing"]}, "single token"),
                ({"<slow>": ["<fast>"]}, "single token"),
                ({"<slow>": []}, "nonempty list"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    resolve_special_token_init(
                        mapping, cfg.text_special_tokens_resolved, tokenizer, 4
                    )
            torch.testing.assert_close(
                new.pretrained_caption_backbone.backbone.get_input_embeddings().weight[:4],
                embedding[:4],
                rtol=0,
                atol=0,
            )
            self.assertEqual(len(new.initialization_audit["expanded"]), 2)
            self.assertEqual(new.pretrained_text_backbone.config_dict["vocab_size"], 18)
            b = batch()
            for name in ("text", "voice", "style"):
                b[name + "_ids"] = torch.tensor([[12, 2, 13], [12, 3, 13]])
                b[name + "_mask"] = torch.ones(2, 3, dtype=torch.bool)
            new.encode_conditions(b).text[..., 0].sum().backward()
            self.assertGreater(embedding.grad[12].abs().sum().item(), 0)
            self.assertFalse(torch.equal(embedding.grad[12], embedding.grad[13]))
            with self.assertRaisesRegex(ValueError, "text_special_tokens"):
                check_model_config_compatibility(
                    root / "old.pt", read_source_model_config(old_config)[0], cfg
                )
            path = root / "model.safetensors"
            restored = roundtrip_checkpoint(new, path)
            self.assertEqual(restored.cfg.text_special_tokens, list(SCOPED_ANNOTATION_TOKENS))
            torch.testing.assert_close(
                restored.pretrained_text_backbone.backbone.get_input_embeddings().weight, embedding
            )

    def test_reordered_control_tokens_are_rejected(self):
        new = TextToLatentRFDiT(tiny_config(text_special_tokens=list(SCOPED_ANNOTATION_TOKENS)))
        reordered = TextToLatentRFDiT(
            tiny_config(text_special_tokens=list(reversed(SCOPED_ANNOTATION_TOKENS)))
        )
        with self.assertRaisesRegex(ValueError, "reorder"):
            initialize(reordered, {"model": new.state_dict(), "model_config": asdict(new.cfg)})

    def test_frozen_initialization_requires_already_trained_tokens(self):
        old = TextToLatentRFDiT(tiny_config())
        new = TextToLatentRFDiT(
            tiny_config(text_special_tokens=[*TINY_SPECIAL_TOKENS, "<fast>", "</fast>"])
        )
        with self.assertRaisesRegex(ValueError, "full RF training first"):
            apply_base_initialization(
                new,
                model_cfg=new.cfg,
                base_init={"mode": "checkpoint", "checkpoint_path": "/tmp/old-rf.pt"},
                is_main_process=False,
                preloaded_checkpoint=LoadedCheckpoint(
                    old.state_dict(), asdict(old.cfg), None, None
                ),
            )
