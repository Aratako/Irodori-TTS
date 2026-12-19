"""The command-line entry points end to end on a tiny model, offline: RF training from the
v4.1 weights, resume, Duration Predictor training, MeanFlow distillation, LoRA, Speaker
Inversion, validation and checkpoint retention, export and inference.

Slow (about two minutes): each run is a train.py subprocess. The other test modules are unit
tests.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from irodori_tts.text_normalization import SCOPED_ANNOTATION_TOKENS
from tests.support import save_tiny_backbone, save_v41_checkpoint, tiny_config


class CommandLineEndToEndTests(unittest.TestCase):
    def test_train_resume_duration_distill_export_and_infer(self):
        root_repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok = Tokenizer(
                models.WordLevel(
                    {
                        "[PAD]": 0,
                        "[UNK]": 1,
                        "hello": 2,
                        "world": 3,
                        "Voice": 4,
                        "Style": 5,
                        ":": 6,
                        "low": 7,
                        "calm": 8,
                        "[": 9,
                        "]": 10,
                    },
                    unk_token="[UNK]",
                )
            )
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            PreTrainedTokenizerFast(
                tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]"
            ).save_pretrained(root / "tokenizer")
            save_tiny_backbone(root / "tokenizer", vocab_size=11)
            rows = []
            for i, n in enumerate((30, 50, 90, 120)):
                torch.save(torch.randn(n, 4), root / f"{i}.pt")
                rows.append(
                    {
                        "text": "[calm]<slow>hello world</slow>",
                        "voice_captions": ["low"],
                        "style_captions": ["calm"],
                        "latent_path": f"{i}.pt",
                        "num_frames": n,
                        "speaker_id": "one",
                    }
                )
            # Captions are optional per row: one row has no voice caption, one no style
            # caption (written as an empty list), one neither.
            del rows[1]["voice_captions"]
            rows[2]["style_captions"] = []
            del rows[3]["voice_captions"], rows[3]["style_captions"]
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            tokenizer_changes = {
                "text_tokenizer_repo": str(root / "tokenizer"),
                "text_vocab_size": 11,
                "text_add_bos": False,
            }
            cfg = asdict(
                tiny_config(text_special_tokens=list(SCOPED_ANNOTATION_TOKENS), **tokenizer_changes)
            )
            tc = {
                "manifest_path": str(manifest),
                "batch_size": 2,
                "num_workers": 0,
                "max_steps": 1,
                "log_every": 1,
                "save_every": 1,
                "optimizer": "adamw",
                "precision": "fp32",
                "max_text_len": 32,
                "max_voice_len": 32,
                "max_style_len": 32,
                "tag_dropout": 0.1,
                "style_condition_dropout_tagged": 0.3,
                "special_token_init": {"<slow>": ["hello", "world"]},
                "length_repeat": [[30, 2]],
            }
            sampling_config = {"sampling": {"max_clip_frames": 120, "max_prefix_frames": 30}}

            def run(*args):
                result = subprocess.run(
                    [sys.executable, *args],
                    cwd=root_repo,
                    env={**os.environ, "OMP_NUM_THREADS": "2"},
                    text=True,
                    capture_output=True,
                    timeout=120,
                )
                self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
                return result

            slow = SCOPED_ANNOTATION_TOKENS.index("<slow>")
            for mode in ("rf", "duration_only", "meanflow_distill"):
                config = dict(cfg)
                train = {**tc, "train_mode": mode, "output_dir": str(root / mode)}
                if mode != "rf":
                    config["use_duration_predictor"] = True
                args = []
                if mode == "duration_only":
                    args = ["--init-checkpoint", str(root / "rf/checkpoint_final.pt")]
                    train.update(
                        valid_ratio=0.5,
                        valid_every=1,
                        duration_voice_dropout=0.7,
                        duration_style_dropout=0.8,
                    )
                    args.extend(["--duration-voice-dropout", "0.05"])
                if mode == "meanflow_distill":
                    config["flow_parameterization"] = "meanflow"
                    train.update(
                        teacher_checkpoint=str(root / "duration_only/checkpoint_final.pt"),
                        teacher_steps=1,
                        meanflow_anchor_prob=0,
                        meanflow_teacher_chunk_size=1,
                        meanflow_teacher_branch_batch_size=5,
                        meanflow_teacher_fuse_base_branch=True,
                    )
                path = root / f"{mode}.yaml"
                path.write_text(
                    yaml.safe_dump({"model": config, "train": train, **sampling_config})
                )
                trained = run("train.py", "--config", str(path), "--device", "cpu", *args)
                if mode == "rf":
                    audit = json.loads((root / mode / "initialization.json").read_text())
                    # The text and the caption backbone each grow their own embedding.
                    self.assertEqual(
                        sorted(entry["key"] for entry in audit["expanded"]),
                        [
                            name + ".backbone.embeddings.tok_embeddings.weight"
                            for name in ("pretrained_caption_backbone", "pretrained_text_backbone")
                        ],
                    )
                    for entry in audit["expanded"]:
                        self.assertEqual(entry["new_row_init"][slow], [2, 3])
                if mode != "duration_only":
                    self.assertIn("conditioning/voice_style_rate", trained.stdout)
                    self.assertIn("conditioning/style_random_drop_rate", trained.stdout)
                self.assertIn("conditioning/tag_dropped_rate", trained.stdout)
                if mode == "duration_only":
                    self.assertIn("dur_voice=", trained.stdout)
                    self.assertIn("dur_style=", trained.stdout)
                checkpoint = torch.load(
                    root / mode / "checkpoint_final.pt", map_location="cpu", weights_only=False
                )
                self.assertEqual(checkpoint["step"], 1)
                if mode == "meanflow_distill":
                    saved = checkpoint["train_config"]
                    self.assertEqual(saved["meanflow_cfg_voice_scale"], 3.0)
                    self.assertEqual(saved["meanflow_cfg_style_scale"], 5.0)
                    self.assertEqual(saved["meanflow_cfg_tag_scale"], 5.0)
                if mode == "duration_only":
                    saved = checkpoint["train_config"]
                    # An option replaces its own key and nothing else.
                    self.assertEqual(saved["duration_voice_dropout"], 0.05)
                    self.assertEqual(saved["duration_style_dropout"], 0.8)
            run(
                "train.py",
                "--config",
                str(root / "rf.yaml"),
                "--device",
                "cpu",
                "--resume",
                str(root / "rf/checkpoint_final.pt"),
                "--max-steps",
                "2",
                "--output-dir",
                str(root / "resumed"),
            )
            self.assertEqual(
                torch.load(
                    root / "resumed/checkpoint_final.pt", map_location="cpu", weights_only=False
                )["step"],
                2,
            )

            def rejected_resume(config, checkpoint):
                return subprocess.run(
                    [
                        sys.executable,
                        "train.py",
                        "--config",
                        str(config),
                        "--device",
                        "cpu",
                        "--resume",
                        str(checkpoint),
                        "--max-steps",
                        "2",
                        "--output-dir",
                        str(root / "rejected"),
                    ],
                    cwd=root_repo,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )

            # BOS changes how text and captions are tokenized but no weight shape, so a
            # resumed run must keep the setting of its checkpoint.
            bos_path = root / "rf_bos.yaml"
            bos_path.write_text(
                yaml.safe_dump(
                    {
                        "model": {**cfg, "text_add_bos": True},
                        "train": {**tc, "train_mode": "rf"},
                        **sampling_config,
                    }
                )
            )
            rejected = rejected_resume(bos_path, root / "rf/checkpoint_final.pt")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("mismatch for 'text_add_bos': checkpoint=False", rejected.stderr)
            # Full RF training initialized from released-layout v4.1 weights: the shared
            # backbone and the caption modules are split, and control tokens are appended.
            source_state, _ = save_v41_checkpoint(
                root / "v41.safetensors",
                caption_tokenizer_repo=tokenizer_changes["text_tokenizer_repo"],
                caption_vocab_size=tokenizer_changes["text_vocab_size"],
                caption_add_bos=tokenizer_changes["text_add_bos"],
                **tokenizer_changes,
            )
            run(
                "train.py",
                "--config",
                str(root / "rf.yaml"),
                "--device",
                "cpu",
                "--init-checkpoint",
                str(root / "v41.safetensors"),
                "--output-dir",
                str(root / "from_v41"),
            )
            audit = json.loads((root / "from_v41/initialization.json").read_text())
            self.assertEqual(
                sorted(audit["discarded"]),
                sorted(key for key in source_state if key.startswith("duration_predictor.")),
            )
            self.assertEqual(
                sorted(audit["fresh"]),
                sorted(
                    f"blocks.{index}.attention.{projection}_latent.weight"
                    for index in range(cfg["num_layers"])
                    for projection in ("wk", "wv")
                ),
            )
            copied = {target: source for source, target in audit["copied"]}
            self.assertEqual(
                copied["pretrained_caption_backbone.backbone.final_norm.weight"],
                "pretrained_text_backbone.backbone.final_norm.weight",
            )
            self.assertEqual(copied["style_norm.weight"], "caption_norm.weight")
            self.assertEqual(copied["prefix_norm.weight"], "speaker_norm.weight")
            self.assertEqual(
                copied["blocks.0.attention.wk_voice.weight"], "blocks.0.attention.wk_caption.weight"
            )
            self.assertEqual(len(audit["expanded"]), 2)
            for entry in audit["expanded"]:
                self.assertEqual(entry["copied_rows"], 11)
                self.assertEqual(entry["new_row_init"][slow], [2, 3])
            from_v41 = torch.load(
                root / "from_v41/checkpoint_final.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(from_v41["step"], 1)
            self.assertEqual(from_v41["model"].keys() - copied.keys(), set(audit["fresh"]))
            mf_path = root / "meanflow_distill/checkpoint_final.pt"
            run(
                "train.py",
                "--config",
                str(root / "meanflow_distill.yaml"),
                "--device",
                "cpu",
                "--resume",
                str(mf_path),
                "--max-steps",
                "2",
                "--output-dir",
                str(root / "mf_resumed"),
            )
            self.assertEqual(
                torch.load(
                    root / "mf_resumed/checkpoint_final.pt", map_location="cpu", weights_only=False
                )["step"],
                2,
            )
            # Resuming a finished run trains nothing and must not move the data position.
            finished = torch.load(
                root / "mf_resumed/checkpoint_final.pt", map_location="cpu", weights_only=False
            )
            finished["runtime_state"] = {
                **finished["runtime_state"],
                "epoch": 4,
                "sampler_epoch": 3,
            }
            torch.save(finished, root / "mf_finished.pt")
            run(
                "train.py",
                "--config",
                str(root / "meanflow_distill.yaml"),
                "--device",
                "cpu",
                "--resume",
                str(root / "mf_finished.pt"),
                "--max-steps",
                "2",
                "--output-dir",
                str(root / "mf_finished"),
            )
            position = torch.load(
                root / "mf_finished/checkpoint_final.pt", map_location="cpu", weights_only=False
            )["runtime_state"]
            self.assertEqual((position["epoch"], position["sampler_epoch"]), (4, 3))
            for key in ("epoch_step", "cumulative_target_frames"):
                self.assertEqual(position[key], finished["runtime_state"][key], key)
            # A resumed distillation reloads its teacher, which must tokenize like the student.
            teacher_path = root / "duration_only/checkpoint_final.pt"
            teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
            torch.save(
                {**teacher, "model_config": {**teacher["model_config"], "text_add_bos": True}},
                teacher_path,
            )
            rejected = rejected_resume(root / "meanflow_distill.yaml", mf_path)
            torch.save(teacher, teacher_path)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("mismatch for 'text_add_bos': checkpoint=True", rejected.stderr)
            run(
                "convert_checkpoint_to_safetensors.py",
                str(root / "meanflow_distill/checkpoint_final.pt"),
                "--output",
                str(root / "export/model.safetensors"),
            )
            self.assertTrue((root / "export/tokenizer/tokenizer_config.json").exists())
            # Exercise the shared trainer's retained features, including epoch
            # propagation to persistent workers and best-validation retention.
            retention = {
                "model": cfg,
                **sampling_config,
                "train": {
                    **tc,
                    "output_dir": str(root / "retention"),
                    "max_steps": 3,
                    "valid_ratio": 0.5,
                    "valid_every": 1,
                    "checkpoint_best_n": 1,
                    "num_workers": 2,
                    "dataloader_persistent_workers": True,
                },
            }
            retained_cfg = root / "retention.yaml"
            retained_cfg.write_text(yaml.safe_dump(retention))
            run(
                "train.py",
                "--config",
                str(retained_cfg),
                "--device",
                "cpu",
                "--init-checkpoint",
                str(root / "rf/checkpoint_final.pt"),
            )
            self.assertEqual(
                len(list((root / "retention").glob("checkpoint_best_val_loss_*.pt"))), 1
            )
            # Options and keys that train.py does not have are rejected, not ignored.
            for option in (("--fixed-target-latent-steps", "10"), ("--rf-loss-mode", "echo")):
                rejected = subprocess.run(
                    [
                        sys.executable,
                        "train.py",
                        "--config",
                        str(root / "rf.yaml"),
                        "--device",
                        "cpu",
                        *option,
                    ],
                    cwd=root_repo,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("unrecognized arguments", rejected.stderr)
            for unknown, message in (
                ({"rf_loss_mode": "echo"}, "Unknown keys in 'train' config"),
                (sampling_config, "top-level 'sampling' section"),
            ):
                unknown_path = root / "unknown_key.yaml"
                unknown_path.write_text(
                    yaml.safe_dump({"model": cfg, "train": {**tc, **unknown}, **sampling_config})
                )
                rejected = subprocess.run(
                    [sys.executable, "train.py", "--config", str(unknown_path), "--device", "cpu"],
                    cwd=root_repo,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(message, rejected.stderr)
            for name, value in (
                ("voice_probability_with_reference", 1.1),
                ("voice_condition_dropout", -0.1),
                ("style_condition_dropout", 1.1),
                ("voice_condition_dropout", float("nan")),
                ("duration_voice_dropout", float("nan")),
                ("duration_style_dropout", 1.1),
                ("tag_dropout", -0.1),
            ):
                invalid_path = root / "invalid_dropout.yaml"
                invalid_path.write_text(
                    yaml.safe_dump(
                        {
                            "model": cfg,
                            "train": {**tc, name: value},
                            **sampling_config,
                        }
                    )
                )
                rejected = subprocess.run(
                    [
                        sys.executable,
                        "train.py",
                        "--config",
                        str(invalid_path),
                        "--device",
                        "cpu",
                    ],
                    cwd=root_repo,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(name + " must be in [0, 1]", rejected.stderr)
            self.assertEqual(len(list((root / "retention").glob("checkpoint_000*.pt"))), 1)
            run(
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                "2",
                "train.py",
                "--config",
                str(root / "rf.yaml"),
                "--device",
                "cpu",
                "--max-steps",
                "2",
                "--output-dir",
                str(root / "ddp"),
                "--init-checkpoint",
                str(root / "rf/checkpoint_final.pt"),
            )
            self.assertEqual(
                torch.load(
                    root / "ddp/checkpoint_final.pt", map_location="cpu", weights_only=False
                )["step"],
                2,
            )
            for mode, settings in (
                (
                    "lora",
                    {
                        "lora_enabled": True,
                        "lora_target_modules": "diffusion_attn",
                        "lora_r": 2,
                        "lora_alpha": 2,
                    },
                ),
                ("inversion", {"speaker_inversion_enabled": True, "speaker_inversion_tokens": 2}),
            ):
                path = root / (mode + ".yaml")
                path.write_text(
                    yaml.safe_dump(
                        {
                            "model": {**cfg, "use_duration_predictor": True},
                            **sampling_config,
                            "train": {
                                **tc,
                                **settings,
                                "output_dir": str(root / mode),
                                "speaker_condition_dropout": 0,
                            },
                        }
                    )
                )
                run(
                    "train.py",
                    "--config",
                    str(path),
                    "--device",
                    "cpu",
                    "--init-checkpoint",
                    str(root / "duration_only/checkpoint_final.pt"),
                )
            self.assertTrue((root / "lora/checkpoint_final/adapter_config.json").exists())
            self.assertTrue(list((root / "inversion").glob("checkpoint_final*.safetensors")))
            run(
                "train.py",
                "--config",
                str(root / "lora.yaml"),
                "--device",
                "cpu",
                "--resume",
                str(root / "lora/checkpoint_final"),
                "--max-steps",
                "2",
                "--output-dir",
                str(root / "lora_resumed"),
            )
            run(
                "convert_checkpoint_to_safetensors.py",
                str(root / "lora_resumed/checkpoint_final"),
                "--output",
                str(root / "merged/model.safetensors"),
            )
            from irodori_tts.checkpoint import build_model, load_checkpoint

            _, merged_config, inference_config, _ = load_checkpoint(
                root / "merged/model.safetensors"
            )
            self.assertEqual(merged_config["text_special_tokens"], list(SCOPED_ANNOTATION_TOKENS))
            self.assertEqual(inference_config["sampling"]["max_clip_frames"], 120)
            self.assertNotIn("max_target_frames", inference_config["sampling"])

            from types import SimpleNamespace
            from unittest.mock import patch

            from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
            from irodori_tts.tokenizer import PretrainedTextTokenizer

            for exported in ("export/model.safetensors", "merged/model.safetensors"):
                build_model(load_checkpoint(root / exported))

            checkpoint = load_checkpoint(root / "duration_only/checkpoint_final.pt")
            model = build_model(checkpoint)
            tokenizer = PretrainedTextTokenizer.from_pretrained(
                str(root / "tokenizer"),
                add_bos=False,
                special_tokens=model.cfg.text_special_tokens_resolved,
                base_vocab_size=model.cfg.text_vocab_size,
            )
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
                runtime = InferenceRuntime(
                    key=RuntimeKey(
                        checkpoint=str(root / "rf/checkpoint_final.pt"),
                        model_device="cpu",
                        codec_device="cpu",
                        model_precision="fp32",
                    ),
                    model_cfg=model.cfg,
                    train_cfg={**checkpoint.train_config, "max_text_len": 32},
                    model=model.eval(),
                    tokenizer=tokenizer,
                    codec=codec,
                )
            request = SamplingRequest(
                text="[calm]<slow>hello world</slow>",
                voice_caption="low",
                style_caption="calm",
                seconds=1,
                num_steps=2,
                seed=4,
                trim_tail=False,
                lora_adapter=str(root / "lora_resumed/checkpoint_final"),
            )
            result = runtime.synthesize(request, log_fn=lambda _: None)
            self.assertEqual(result.audio.shape, (1, 50))
            self.assertTrue(torch.isfinite(result.audio).all())
            self.assertTrue(runtime._lora_adapter_names)
            from dataclasses import replace

            embedding = next((root / "inversion").glob("checkpoint_final*.safetensors"))
            inversion = replace(
                request,
                lora_adapter=None,
                ref_embed=str(embedding),
                voice_caption=None,
                num_candidates=2,
            )
            # One learned embedding serves every candidate; each draws its own noise.
            for options in (
                {"speaker_uncond_mode": "noise"},
                {"speaker_uncond_mode": "mask"},
                {"cfg_guidance_mode": "alternating"},
            ):
                with self.subTest(options):
                    result = runtime.synthesize(
                        replace(inversion, **options), log_fn=lambda _: None
                    )
                    self.assertEqual(len(result.audios), 2)
                    self.assertTrue(all(torch.isfinite(audio).all() for audio in result.audios))
                    self.assertEqual(result.audios[0].shape, (1, 50))
                    self.assertFalse(torch.equal(*result.audios))
            automatic = runtime.synthesize(
                replace(request, lora_adapter=None, seconds=None), log_fn=lambda _: None
            )
            self.assertGreater(automatic.audio.shape[-1], 0)
            self.assertTrue(torch.isfinite(automatic.audio).all())
