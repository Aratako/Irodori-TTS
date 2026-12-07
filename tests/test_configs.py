"""The YAML files in configs/: each one starts a run of its mode, and all describe one model."""

import contextlib
import io
import sys
import tempfile
import unittest
from dataclasses import asdict, fields
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

import train
from irodori_tts.checkpoint import LoadedCheckpoint
from irodori_tts.config import ModelConfig, SamplingConfig, TrainConfig
from irodori_tts.lora import LORA_TARGET_PRESETS
from irodori_tts.training import checkpoint_init
from irodori_tts.training.distributed import DistributedContext

CONFIG_DIR = Path(train.__file__).parent / "configs"
RF, DURATION, MEANFLOW, LORA, SPEAKER_INVERSION = (
    "train_v5_small.yaml",
    "train_v5_small_duration.yaml",
    "train_v5_small_meanflow.yaml",
    "train_v5_small_lora.yaml",
    "train_v5_small_speaker_inversion.yaml",
)
# Config -> the config whose model its --init-checkpoint (or teacher) holds; None: no base.
BASE_OF = {RF: None, DURATION: RF, MEANFLOW: DURATION, LORA: DURATION, SPEAKER_INVERSION: DURATION}
# Model settings that the recipes differ in; every other one is the architecture.
RECIPE_MODEL_FIELDS = {"use_duration_predictor", "flow_parameterization"}


def load(name):
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


class _Resolved(Exception):
    pass


class ReleaseConfigTests(unittest.TestCase):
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

    def start(self, name, *options, base_model=None):
        """Run train.main() on a config file up to the point where it writes config.json:
        config resolution, validation and the checks against the base checkpoint, whose
        model config is ``base_model``. Returns (ModelConfig, TrainConfig)."""

        def resolved(path, model_cfg, train_cfg):
            raise _Resolved(model_cfg, train_cfg)

        def load_base(path):
            self.assertIsNotNone(base_model, f"{name} read a base checkpoint: {path}")
            return LoadedCheckpoint({}, asdict(base_model), None, None)

        argv = ["train.py", "--config", str(CONFIG_DIR / name), "--manifest", "manifest.jsonl"]
        argv += ["--output-dir", str(self.root / "output"), *options]
        with (
            patch.object(sys, "argv", argv),
            patch.object(
                train,
                "setup_distributed",
                lambda _: DistributedContext(0, 1, 0, False, torch.device("cpu")),
            ),
            patch.object(checkpoint_init, "load_base_checkpoint", load_base),
            patch.object(train, "dump_configs", resolved),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                train.main()
            except _Resolved as result:
                return result.args
        self.fail("train.main() did not reach config.json")

    def start_with_its_base(self, name):
        base = BASE_OF[name]
        if base is None:
            return self.start(name)
        base_model = ModelConfig(**load(base)["model"])
        if name == MEANFLOW:  # The teacher is train.teacher_checkpoint of the file.
            return self.start(name, base_model=base_model)
        return self.start(name, "--init-checkpoint", "base.pt", base_model=base_model)

    def test_every_config_is_covered(self):
        self.assertEqual({path.name for path in CONFIG_DIR.glob("*.yaml")}, set(BASE_OF))
        self.assertEqual(list(CONFIG_DIR.glob("*.yml")), [])

    def test_configs_start_a_run_of_their_mode(self):
        modes = {
            RF: ("rf", False, False),
            DURATION: ("duration_only", False, False),
            MEANFLOW: ("meanflow_distill", False, False),
            LORA: ("rf", True, False),
            SPEAKER_INVERSION: ("rf", False, True),
        }
        for name, (train_mode, lora, speaker_inversion) in modes.items():
            with self.subTest(config=name):
                model_cfg, train_cfg = self.start_with_its_base(name)
                self.assertEqual(train_cfg.train_mode, train_mode)
                self.assertEqual(train_cfg.lora_enabled, lora)
                self.assertEqual(train_cfg.speaker_inversion_enabled, speaker_inversion)
                self.assertEqual(model_cfg.use_duration_predictor, name != RF)
                self.assertEqual(
                    model_cfg.flow_parameterization,
                    "meanflow" if name == MEANFLOW else "rf_velocity",
                )

    def test_lora_example_saves_a_predictor_its_base_lacks(self):
        rf_model = ModelConfig(**load(RF)["model"])
        # The examples carry the predictor of their base; the LoRA one would also carry a
        # new predictor, which lora_modules_to_save: auto saves with the adapter.
        self.start(LORA, "--init-checkpoint", "rf.pt", base_model=rf_model)
        with self.assertRaisesRegex(ValueError, "has no Duration Predictor"):
            self.start(
                LORA,
                "--init-checkpoint",
                "rf.pt",
                "--lora-modules-to-save",
                "none",
                base_model=rf_model,
            )

    def test_configs_use_only_current_settings(self):
        sections = {
            "model": {field.name for field in fields(ModelConfig)},
            "train": {field.name for field in fields(TrainConfig)} - {"sampling"},
            "sampling": {field.name for field in fields(SamplingConfig)},
        }
        for name in BASE_OF:
            with self.subTest(config=name):
                config = load(name)
                self.assertEqual(set(config), set(sections))
                for section, known in sections.items():
                    self.assertEqual(set(config[section]) - known, set(), section)

    def test_model_sections_describe_one_architecture(self):
        reference = load(RF)["model"]
        # Dimensions are spelled out rather than left to the defaults.
        self.assertEqual(
            set(reference) | {"flow_parameterization", "dropout", "norm_eps"},
            {field.name for field in fields(ModelConfig)},
        )
        for name in BASE_OF:
            with self.subTest(config=name):
                model = load(name)["model"]
                differing = {
                    key
                    for key in set(model) | set(reference)
                    if model.get(key) != reference.get(key)
                }
                self.assertLessEqual(differing, RECIPE_MODEL_FIELDS)
                # The released model: every architecture default is the released value.
                defaults = asdict(ModelConfig())
                for key, value in model.items():
                    if key not in RECIPE_MODEL_FIELDS:
                        self.assertEqual(value, defaults[key], key)

    def test_sampling_sections_agree(self):
        for name in BASE_OF:
            with self.subTest(config=name):
                self.assertEqual(load(name)["sampling"], load(RF)["sampling"])
                self.assertEqual(load(name)["sampling"], asdict(SamplingConfig()))

    def test_configs_name_no_machine_or_account(self):
        for name in BASE_OF:
            with self.subTest(config=name):
                train_section = load(name)["train"]
                self.assertFalse(train_section["wandb_enabled"])
                for key in ("wandb_project", "wandb_entity", "wandb_run_name"):
                    self.assertIsNone(train_section[key], key)
                self.assertFalse(train_section["compile_model"])
                self.assertNotIn("manifest_path", train_section)
                for key in ("output_dir", "teacher_checkpoint"):
                    if key in train_section:
                        self.assertFalse(Path(train_section[key]).is_absolute(), key)

    def test_lora_example_uses_a_preset(self):
        self.assertIn(load(LORA)["train"]["lora_target_modules"], LORA_TARGET_PRESETS)
