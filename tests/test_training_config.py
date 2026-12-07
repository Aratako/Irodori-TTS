"""train.py options and config files: what a run resolves them to and what it refuses at start."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

import train
from irodori_tts.config import ModelConfig, SamplingConfig, TrainConfig, dump_configs
from irodori_tts.lora import build_lora_config_kwargs
from irodori_tts.training import cli
from irodori_tts.training.checkpoints import save_checkpoint
from irodori_tts.training.config_checks import (
    MEANFLOW_RESUME_OBJECTIVE_FIELDS,
    validate_meanflow_resume_objective,
)
from irodori_tts.training.distributed import DistributedContext
from tests.support import save_v41_checkpoint, tiny_model

# Every train.py option that overrides the config, and the TrainConfig field it sets
# (a --flag / --no-flag pair is listed once).
OPTION_FIELDS = {
    "--manifest": "manifest_path",
    "--manifest-path": "manifest_path",
    "--output-dir": "output_dir",
    "--precision": "precision",
    "--tf32": "allow_tf32",
    "--compile-model": "compile_model",
    "--gradient-checkpointing": "gradient_checkpointing",
    "--train-mode": "train_mode",
    "--max-steps": "max_steps",
    "--batch-size": "batch_size",
    "--gradient-accumulation-steps": "gradient_accumulation_steps",
    "--max-text-len": "max_text_len",
    "--num-workers": "num_workers",
    "--lr": "learning_rate",
    "--pretrained-text-encoder-learning-rate": "pretrained_text_encoder_learning_rate",
    "--pretrained-text-encoder-optimizer": "pretrained_text_encoder_optimizer",
    "--weight-decay": "weight_decay",
    "--optimizer": "optimizer",
    "--adam-beta1": "adam_beta1",
    "--adam-beta2": "adam_beta2",
    "--adam-eps": "adam_eps",
    "--muon-momentum": "muon_momentum",
    "--lr-scheduler": "lr_scheduler",
    "--warmup-steps": "warmup_steps",
    "--stable-steps": "stable_steps",
    "--min-lr-scale": "min_lr_scale",
    "--ref-min-seconds": "ref_min_seconds",
    "--ref-max-seconds": "ref_max_seconds",
    "--duration-loss-weight": "duration_loss_weight",
    "--duration-speaker-dropout": "duration_speaker_dropout",
    "--duration-voice-dropout": "duration_voice_dropout",
    "--duration-style-dropout": "duration_style_dropout",
    "--duration-huber-delta": "duration_huber_delta",
    "--text-condition-dropout": "text_condition_dropout",
    "--tag-dropout": "tag_dropout",
    "--speaker-condition-dropout": "speaker_condition_dropout",
    "--speaker-inversion": "speaker_inversion_enabled",
    "--speaker-inversion-tokens": "speaker_inversion_tokens",
    "--speaker-inversion-init-std": "speaker_inversion_init_std",
    "--speaker-inversion-init-embedding": "speaker_inversion_init_embedding",
    "--log-every": "log_every",
    "--save-every": "save_every",
    "--checkpoint-best-n": "checkpoint_best_n",
    "--valid-ratio": "valid_ratio",
    "--valid-every": "valid_every",
    "--progress": "progress",
    "--progress-all": "progress_all_ranks",
    "--wandb": "wandb_enabled",
    "--wandb-project": "wandb_project",
    "--wandb-entity": "wandb_entity",
    "--wandb-run-name": "wandb_run_name",
    "--wandb-mode": "wandb_mode",
    "--lora": "lora_enabled",
    "--lora-r": "lora_r",
    "--lora-alpha": "lora_alpha",
    "--lora-dropout": "lora_dropout",
    "--lora-bias": "lora_bias",
    "--lora-target-modules": "lora_target_modules",
    "--lora-modules-to-save": "lora_modules_to_save",
    "--seed": "seed",
    "--ddp-find-unused-parameters": "ddp_find_unused_parameters",
}


# What else a run needs before train.py accepts the value the test gives to an option.
OPTION_REQUIREMENTS = {
    "--train-mode": {"model": {"use_duration_predictor": True}, "options": ["--init-checkpoint"]},
    "--speaker-inversion": {"options": ["--init-checkpoint"]},
    "--lora": {"options": ["--init-checkpoint"]},
    "--valid-ratio": {"train": {"valid_every": 5}},
    # On another device train.py falls back to fp32 whatever was asked for.
    "--precision": {"device": "cuda"},
}


RUN_OPTIONS = {"config", "device", "resume", "init_checkpoint"}


class _Resolved(Exception):
    pass


class TrainingConfigResolutionTests(unittest.TestCase):
    """What train.py makes of a config file and its options, up to writing config.json."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # train.py applies allow_tf32 to the process when the device is CUDA.
        matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        precision = torch.get_float32_matmul_precision()

        def restore_tf32():
            torch.backends.cuda.matmul.allow_tf32 = matmul
            torch.backends.cudnn.allow_tf32 = cudnn
            torch.set_float32_matmul_precision(precision)

        self.addCleanup(restore_tf32)

    def resolve(self, config, *options, resume_checkpoint=None, device="cpu", read_base=False):
        """Run train.main() on a config mapping or file; return its (ModelConfig, TrainConfig).

        A mapping gets a manifest path and an output directory unless it names them. The
        base checkpoint of the run is read only with ``read_base``.
        """
        path = config
        if isinstance(config, dict):
            train_section = {
                "manifest_path": "manifest.jsonl",
                "output_dir": str(self.root / "output"),
                **config.get("train", {}),
            }
            path = self.root / "config.yaml"
            path.write_text(yaml.safe_dump({**config, "train": train_section}))

        def resolved(path, model_cfg, train_cfg):
            raise _Resolved(model_cfg, train_cfg)

        with (
            patch.object(sys, "argv", ["train.py", "--config", str(path), *options]),
            patch.object(
                train,
                "setup_distributed",
                lambda _: DistributedContext(0, 1, 0, False, torch.device(device)),
            ),
            patch.object(torch.cuda, "is_bf16_supported", lambda: True),
            patch.object(cli, "load_torch_payload", lambda *_, **__: resume_checkpoint),
            patch.object(
                train, "load_run_base", train.load_run_base if read_base else lambda run: None
            ),
            patch.object(train, "dump_configs", resolved),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                train.main()
            except _Resolved as result:
                return result.args
        self.fail("train.main() did not reach config.json")

    def parser(self):
        def capture(parser, *args, **kwargs):
            raise _Resolved(parser)

        with (
            patch.object(argparse.ArgumentParser, "parse_args", capture),
            self.assertRaises(_Resolved) as raised,
        ):
            train.main()
        return raised.exception.args[0]

    def test_options_have_no_default_of_their_own(self):
        fields = set(TrainConfig.__dataclass_fields__)
        seen = set()
        for action in self.parser()._actions:
            if action.dest == "help":
                continue
            seen.add(action.dest)
            self.assertIn(action.dest, fields | RUN_OPTIONS, action.option_strings)
            if action.dest != "device":
                # The value comes from the config unless the option is given.
                self.assertIsNone(action.default, action.option_strings)
        self.assertLessEqual(RUN_OPTIONS, seen)
        self.assertNotIn("sampling", seen)

    def test_every_option_sets_its_train_config_field(self):
        actions = [a for a in self.parser()._actions if a.dest not in RUN_OPTIONS | {"help"}]
        options = [option for action in actions for option in action.option_strings]
        self.assertEqual({o for o in options if not o.startswith("--no-")}, set(OPTION_FIELDS))
        defaults = TrainConfig()
        for action in actions:
            for option in action.option_strings:
                negative = option.startswith("--no-")
                listed = "--" + option.removeprefix("--no-") if negative else option
                field = OPTION_FIELDS[listed]
                needs = OPTION_REQUIREMENTS.get(listed, {})
                before = getattr(defaults, field)
                train_section = dict(needs.get("train", {}))
                if isinstance(action, argparse.BooleanOptionalAction):
                    values, expected = [], not negative
                    train_section[field] = before = negative
                elif action.choices:
                    expected = next(choice for choice in action.choices if choice != before)
                    values = [expected]
                elif action.type in (int, float):
                    expected = action.type(7 if action.type is int else 0.37)
                    values = [str(expected)]
                else:
                    expected = str(self.root / "given")
                    values = [expected]
                self.assertNotEqual(before, expected, option)
                extra = [value for name in needs.get("options", []) for value in (name, "x.pt")]
                with self.subTest(option=option):
                    _, train_cfg = self.resolve(
                        {"model": needs.get("model", {}), "train": train_section},
                        option,
                        *values,
                        *extra,
                        device=needs.get("device", "cpu"),
                    )
                    self.assertEqual(getattr(train_cfg, field), expected)
                    self.assertIs(type(getattr(train_cfg, field)), type(expected))
                    # An option replaces its own key and nothing else. (train.py itself
                    # lowers the precision off CUDA and picks AdamW for Speaker Inversion.)
                    given = {field, "manifest_path", "output_dir", "precision", "optimizer"}
                    for name in set(asdict(defaults)) - given - set(train_section):
                        self.assertEqual(getattr(train_cfg, name), getattr(defaults, name), name)

    def test_abbreviated_options_are_rejected(self):
        for option in (("--max-step", "9"), ("--batch", "3"), ("--no-prog",)):
            with self.subTest(option=option), self.assertRaises(SystemExit) as raised:
                self.resolve({}, *option)
            self.assertEqual(raised.exception.code, 2)

    def test_dumped_config_is_read_back_by_the_config_option(self):
        model_cfg = ModelConfig(model_dim=64, text_special_tokens=["<slow>", "</slow>"])
        train_cfg = TrainConfig(
            sampling=SamplingConfig(max_clip_frames=120, max_prefix_frames=30),
            manifest_path="manifest.jsonl",
            output_dir=str(self.root / "output"),
            precision="fp32",
            optimizer="adamw",
            lr_scheduler="cosine",
            tag_dropout=0.25,
            style_condition_dropout_tagged=0.3,
            special_token_init={"<slow>": ["a", "b"]},
            length_repeat=[[750, 2]],
            seed=3,
        )
        path = self.root / "dumped" / "config.json"
        dump_configs(path, model_cfg, train_cfg)
        self.assertEqual(set(json.loads(path.read_text())), {"model", "train", "sampling"})
        self.assertEqual(self.resolve(path), (model_cfg, train_cfg))

    def test_wrongly_typed_config_values_are_config_errors(self):
        for section, key, value, expected in (
            ("train", "meanflow_cfg_tag_scale", None, "a number"),
            ("train", "duration_voice_dropout", None, "a number"),
            ("train", "duration_style_dropout", "high", "a number"),
            ("train", "learning_rate", "1e-4", "a number"),
            ("train", "tag_dropout", True, "a number"),
            ("train", "max_steps", 1.5, "an integer"),
            ("train", "lora_enabled", 1, "true or false"),
            ("train", "length_repeat", "750:2", "a list or null"),
            ("train", "manifest_path", None, "a string"),
            ("model", "model_dim", "64", "an integer"),
            ("sampling", "min_frames", None, "an integer"),
        ):
            message = f"'{section}.{key}' must be {expected}, got {value!r}"
            with self.subTest(key=key), self.assertRaises(ValueError) as raised:
                self.resolve({section: {key: value}})
            self.assertIn(message, str(raised.exception))
        # A whole number is a number, and null is a value of the keys that allow it.
        _, train_cfg = self.resolve(
            {"train": {"learning_rate": 1, "style_condition_dropout_tagged": None}}
        )
        self.assertEqual(train_cfg.learning_rate, 1)
        with self.assertRaisesRegex(ValueError, "Unknown keys in 'sampling' config"):
            self.resolve({"sampling": {"max_target_frames": 10}})

    def test_lora_module_options_accept_a_string_or_a_list(self):
        for target, saved, expected in (
            (["wq", "wk"], ["duration_predictor"], (["wq", "wk"], ["duration_predictor"])),
            ("wq, wk", "duration_predictor", (["wq", "wk"], ["duration_predictor"])),
            ("diffusion_attn", None, (TrainConfig().lora_target_modules, None)),
        ):
            with self.subTest(target=target):
                _, train_cfg = self.resolve(
                    {"train": {"lora_target_modules": target, "lora_modules_to_save": saved}}
                )
                self.assertEqual(train_cfg.lora_target_modules, target)
                self.assertEqual(train_cfg.lora_modules_to_save, saved)
                kwargs = build_lora_config_kwargs(train_cfg, use_duration_predictor=True)
                if isinstance(target, list) or "," in target:
                    self.assertEqual(kwargs["target_modules"], expected[0])
                self.assertEqual(kwargs.get("modules_to_save"), expected[1])
        for key, expected in (
            ("lora_target_modules", "a string or a list"),
            ("lora_modules_to_save", "a string or a list or null"),
        ):
            with self.assertRaisesRegex(ValueError, f"'train.{key}' must be {expected}, got 3"):
                self.resolve({"train": {key: 3}})

    def test_lora_settings_are_checked_only_for_a_lora_run(self):
        _, train_cfg = self.resolve({"train": {"lora_r": 0, "lora_alpha": 0, "lora_dropout": 2.0}})
        self.assertFalse(train_cfg.lora_enabled)
        for key, value in (
            ("lora_r", 0),
            ("lora_alpha", 0),
            ("lora_dropout", 2.0),
            # PEFT trains these biases but leaves them out of the saved adapter.
            ("lora_bias", "lora_only"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.resolve(
                    {"train": {"lora_enabled": True, key: value}}, "--init-checkpoint", "base.pt"
                )
        for bias in ("none", "all"):
            _, train_cfg = self.resolve(
                {"train": {"lora_enabled": True, "lora_bias": bias}}, "--init-checkpoint", "base.pt"
            )
            self.assertEqual(train_cfg.lora_bias, bias)

    def test_precision_is_read_without_regard_to_case(self):
        # The value that is checked is the value that selects autocast.
        for written in ("BF16", " bf16 ", "Bf16"):
            with self.subTest(written=written):
                _, train_cfg = self.resolve({"train": {"precision": written}}, device="cuda")
                self.assertEqual(train_cfg.precision, "bf16")
        _, train_cfg = self.resolve({"train": {"precision": "FP32"}}, device="cuda")
        self.assertEqual(train_cfg.precision, "fp32")
        with self.assertRaisesRegex(ValueError, "precision must be one of"):
            self.resolve({"train": {"precision": "fp16"}})

    def test_scheduler_must_be_asked_for(self):
        self.assertEqual(TrainConfig().lr_scheduler, "none")
        _, train_cfg = self.resolve({})
        self.assertEqual(train_cfg.lr_scheduler, "none")

    def test_resume_checkpoint_without_configs_is_rejected_when_first_read(self):
        configs = {"model_config": asdict(ModelConfig()), "train_config": asdict(TrainConfig())}
        for missing in configs:
            checkpoint = {key: value for key, value in configs.items() if key != missing}
            with (
                self.subTest(missing=missing),
                self.assertRaisesRegex(ValueError, f"Resume checkpoint has no {missing}"),
            ):
                self.resolve({}, "--resume", "checkpoint.pt", resume_checkpoint=checkpoint)
        self.resolve({}, "--resume", "checkpoint.pt", resume_checkpoint=configs)

    def test_unusable_base_checkpoint_is_refused_before_anything_is_written(self):
        def save(name, **changes):
            model = tiny_model(**changes)
            optimizer = torch.optim.AdamW(model.parameters())
            save_checkpoint(self.root / name, model, optimizer, None, 0, model.cfg, TrainConfig())
            return str(self.root / name)

        rf = save("rf.pt")
        meanflow = save("meanflow.pt", flow_parameterization="meanflow")
        v41 = self.root / "v41.safetensors"
        save_v41_checkpoint(v41)
        (self.root / "adapter").mkdir()
        lora, distill = {"lora_enabled": True}, {"train_mode": "meanflow_distill"}
        for name, train_section, options, message in (
            (
                "adapter directory",
                {},
                ["--init-checkpoint", str(self.root / "adapter")],
                "--resume",
            ),
            ("MeanFlow base for LoRA", lora, ["--init-checkpoint", meanflow], "needs an RF base"),
            (
                "v4.1 teacher",
                {**distill, "teacher_checkpoint": str(v41)},
                [],
                "MeanFlow distillation needs a v5 teacher checkpoint",
            ),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.resolve({"train": train_section}, *options, read_base=True)
            self.assertFalse((self.root / "output").exists())
        # The same runs on a base they can use get as far as writing their config.
        self.resolve({}, "--init-checkpoint", rf, read_base=True)
        self.resolve({"train": lora}, "--init-checkpoint", rf, read_base=True)
        self.resolve({"train": {**distill, "teacher_checkpoint": rf}}, read_base=True)


class MeanFlowResumeTests(unittest.TestCase):
    def test_meanflow_resume_requires_the_saved_objective(self):
        cfg = TrainConfig(train_mode="meanflow_distill", teacher_checkpoint="rf.pt")
        model = {"flow_parameterization": "meanflow"}
        validate_meanflow_resume_objective(
            cfg, resume_train_cfg=asdict(cfg), resume_model_cfg=model
        )
        for field in MEANFLOW_RESUME_OBJECTIVE_FIELDS:
            saved = asdict(cfg)
            del saved[field]
            with self.assertRaisesRegex(ValueError, f"missing objective field train.{field}"):
                validate_meanflow_resume_objective(
                    cfg, resume_train_cfg=saved, resume_model_cfg=model
                )
        changes = {
            "tag_dropout": 0.5,
            "meanflow_cfg_tag_scale": 0,
            "meanflow_cfg_min_t_voice": 0.5,
            "meanflow_cfg_voice_scale": 1.0,
            "voice_condition_dropout": 0.5,
            "style_condition_dropout_tagged": 0.3,
        }
        for field, value in changes.items():
            with self.assertRaisesRegex(ValueError, f"train.{field}="):
                validate_meanflow_resume_objective(
                    replace(cfg, **{field: value}),
                    resume_train_cfg=asdict(cfg),
                    resume_model_cfg=model,
                )
        # The same teacher file under another spelling of its path is the same objective.
        validate_meanflow_resume_objective(
            replace(cfg, teacher_checkpoint="./rf.pt"),
            resume_train_cfg=asdict(cfg),
            resume_model_cfg=model,
        )
