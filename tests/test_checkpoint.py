"""Reading checkpoints: supported config formats, type checks of the stored configs, compatibility
with a configured model.
"""

import json
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import convert_checkpoint_to_safetensors
import quantize_checkpoint
from irodori_tts.checkpoint import (
    build_export_config,
    check_model_config_compatibility,
    load_checkpoint,
)
from irodori_tts.config import ModelConfig, SamplingConfig, TrainConfig
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.initialization import load_base_checkpoint
from irodori_tts.training.checkpoints import save_checkpoint
from tests.support import roundtrip_checkpoint, tiny_config, tiny_model


class CheckpointFormatTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_packed_model_roundtrip_and_projection_storage(self):
        from irodori_tts.checkpoint import read_safetensors_metadata
        from irodori_tts.packed_weights import check_header, projection_views
        from pack_weights import export_model

        source = self.root / "model.safetensors"
        model = roundtrip_checkpoint(tiny_model(num_layers=1, mlp_ratio=2.0), source)
        device = torch.device("cpu")
        for precision, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            with self.subTest(precision=precision):
                path = self.root / f"{precision}.safetensors"
                export_model(source, path, precision, device)
                metadata = read_safetensors_metadata(path)
                check_header(metadata, "model", dtype)
                with self.assertRaisesRegex(ValueError, f"--model-precision {precision}"):
                    check_header(metadata, "model", torch.float32)
                packed = load_checkpoint(path)
                unpacked, [(qkvg, up)] = projection_views(packed, device, dtype)
                for name, tensor in model.state_dict().items():
                    expected = tensor.to(dtype) if tensor.is_floating_point() else tensor
                    torch.testing.assert_close(unpacked.state[name], expected, rtol=0, atol=0)
                wk = unpacked.state["blocks.0.attention.wk.weight"]
                w3 = unpacked.state["blocks.0.mlp.w3.weight"]
                self.assertEqual(wk.data_ptr(), qkvg.chunk(4)[1].data_ptr())
                self.assertEqual(w3.data_ptr(), up.chunk(2)[1].data_ptr())
                packed.state["_packed.0.2.weight"] = up.float()
                with self.assertRaisesRegex(ValueError, "Invalid projection"):
                    projection_views(packed, device, dtype)
                packed.state.pop("_packed.0.2.weight")
                with self.assertRaisesRegex(ValueError, "Invalid projection"):
                    projection_views(packed, device, dtype)

    def test_quantize_cli_roundtrips_torchao_and_copies_tokenizer(self):
        from irodori_tts.quantization.torchao import is_torchao_quantized_state_dict

        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())

        source = self.root / "model.safetensors"
        roundtrip_checkpoint(tiny_model(), source)
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        (tokenizer / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        output = self.root / "int8" / source.name
        argv = ["quantize_checkpoint.py", str(source), "--output", str(output), "--device", "cpu"]
        with patch.object(sys, "argv", argv):
            quantize_checkpoint.main()
            with self.assertRaises(FileExistsError):
                quantize_checkpoint.main()
        self.assertTrue(is_torchao_quantized_state_dict(load_checkpoint(output).state))
        self.assertTrue((output.parent / "tokenizer" / "tokenizer_config.json").is_file())

    def test_quantization_keeps_snapshot_name_and_tokenizer(self):
        from irodori_tts.quantization.export import export_checkpoint

        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        blob = self.root / "blob"
        source = self.root / "snapshot" / "model.safetensors"
        source.parent.mkdir()
        roundtrip_checkpoint(tiny_model(), source)
        source.rename(blob)
        try:
            source.symlink_to(blob)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        tokenizer = source.parent / "tokenizer"
        tokenizer.mkdir()
        (tokenizer / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        output = self.root / "export" / "model.safetensors"
        export_checkpoint(source, output=output, device="cpu")
        self.assertTrue(output.is_file())
        self.assertTrue((output.parent / "tokenizer" / "tokenizer_config.json").is_file())

    def test_mx_pair_checks_codec_destination_before_writing_model(self):
        source = self.root / "model.safetensors"
        codec = self.root / "weights.pth"
        source.touch()
        codec.touch()
        folder = self.root / "mxfp8"
        folder.mkdir()
        (folder / "codec.safetensors").touch()
        argv = [
            "quantize_checkpoint.py",
            str(source),
            "--quantization",
            "mxfp8",
            "--codec-repo",
            str(codec),
            "--output-dir",
            str(self.root),
        ]
        with patch.object(sys, "argv", argv), self.assertRaisesRegex(FileExistsError, "codec"):
            quantize_checkpoint.main()
        self.assertFalse((folder / "model.safetensors").exists())

    def test_other_config_formats_are_rejected_as_unsupported_by_every_entry_point(self):
        # A model config with a key that is not a v5 model config field.
        other_config = {**asdict(ModelConfig()), "unknown_field": True}
        weights = {"out_proj.bias": torch.zeros(4)}
        exported = self.root / "exported.safetensors"
        save_file(weights, str(exported), metadata={"config_json": json.dumps(other_config)})
        training = self.root / "other_format.pt"
        torch.save({"model": weights, "model_config": other_config}, training)

        def run(module, *argv):
            with patch.object(sys, "argv", [module.__name__ + ".py", *argv]):
                module.main()

        entry_points = {
            "infer.py": lambda: InferenceRuntime.from_key(
                RuntimeKey(checkpoint=str(exported), model_device="cpu")
            ),
            "infer.py on a training checkpoint": lambda: InferenceRuntime.from_key(
                RuntimeKey(checkpoint=str(training), model_device="cpu")
            ),
            "quantize_checkpoint.py": lambda: run(quantize_checkpoint, str(exported)),
            "convert_checkpoint_to_safetensors.py": lambda: run(
                convert_checkpoint_to_safetensors, str(training)
            ),
        }
        for name, entry_point in entry_points.items():
            with self.subTest(name), self.assertRaises(ValueError) as raised:
                entry_point()
            self.assertIn(
                "Unsupported model config: expected a v5 checkpoint", str(raised.exception)
            )
            self.assertIn("unknown_field", str(raised.exception))
            self.assertNotIn("release", str(raised.exception))

    def test_invalid_header_is_rejected_before_mapping_weights(self):
        path = self.root / "missing-config.safetensors"
        save_file({"weight": torch.ones(1)}, str(path))
        with (
            patch("irodori_tts.checkpoint.load_safetensors_state") as load_weights,
            self.assertRaisesRegex(ValueError, "Missing required metadata field"),
        ):
            load_checkpoint(path)
        load_weights.assert_not_called()

    def test_embedded_configs_are_type_checked_when_a_checkpoint_is_read(self):
        model_config = asdict(ModelConfig())
        weights = {"out_proj.bias": torch.zeros(4)}
        training = self.root / "typed.pt"
        exported = self.root / "typed.safetensors"

        def write(model_changes, train_config):
            stored = {**model_config, **model_changes}
            torch.save(
                {"model": weights, "model_config": stored, "train_config": train_config},
                training,
            )
            save_file(
                weights,
                str(exported),
                metadata={"config_json": json.dumps({**stored, **train_config})},
            )

        def rejected(read, path):
            with self.assertRaises(ValueError) as raised:
                read(path)
            self.assertTrue(str(raised.exception).startswith(f"{path}: "), raised.exception)
            return str(raised.exception)

        # The section of a message is where the value is stored in that file.
        sections = {training: ("model_config", "train_config"), exported: ("config_json",) * 2}
        for model_changes, message in (
            ({"text_add_bos": None}, "text_add_bos' must be true or false"),
            ({"model_dim": "512"}, "model_dim' must be an integer"),
        ):
            write(model_changes, {})
            for path, (section, _) in sections.items():
                for read in (load_checkpoint, load_base_checkpoint):
                    with self.subTest(model_changes=model_changes, path=path.name, read=read):
                        self.assertIn(f"'{section}.{message}", rejected(read, path))
        for train_config, message in (
            ({"sampling": "wide"}, "'{}.sampling' must be a mapping"),
            (
                {"sampling": {"max_clip_frames": "200"}},
                "'sampling.max_clip_frames' must be an integer",
            ),
            ({"sampling": {"max_target_frames": 10}}, "Unknown keys in 'sampling' config"),
            ({"max_voice_len": None}, "'{}.max_voice_len' must be an integer"),
            ({"max_text_len": "512"}, "'{}.max_text_len' must be an integer"),
            ({"ref_max_seconds": "30"}, "'{}.ref_max_seconds' must be a number"),
            ({"ref_max_seconds": float("nan")}, "'{}.ref_max_seconds' must be finite"),
        ):
            write({}, train_config)
            for path, (_, section) in sections.items():
                with self.subTest(train_config=train_config, path=path.name):
                    self.assertIn(message.format(section), rejected(load_checkpoint, path))
        write({}, {})
        for path in sections:
            self.assertEqual(load_checkpoint(path).model_config, model_config)
            self.assertEqual(load_base_checkpoint(path).model_config, model_config)
        # Other training settings are not inference settings and are left alone.
        torch.save(
            {"model": weights, "model_config": model_config, "train_config": {"batch_size": "8"}},
            training,
        )
        self.assertEqual(load_checkpoint(training).train_config, {"batch_size": "8"})

    def test_exporter_names_the_fault_of_a_malformed_training_checkpoint(self):
        model_config = asdict(ModelConfig())
        path = self.root / "malformed.pt"
        for state, message in (
            ({0: torch.zeros(1)}, "Model state key must be str"),
            ({"out_proj.bias": [0.0]}, "Model state 'out_proj.bias' is not a tensor"),
            ({"base_model.model.out_proj.bias": torch.zeros(1)}, "pass the adapter directory"),
        ):
            torch.save({"model": state, "model_config": model_config}, path)
            with (
                self.subTest(message=message),
                patch.object(sys, "argv", ["convert_checkpoint_to_safetensors.py", str(path)]),
                self.assertRaisesRegex(ValueError, message),
            ):
                convert_checkpoint_to_safetensors.main()

    def test_training_checkpoint_sampling_limits_come_from_its_train_config(self):
        model = torch.nn.Linear(2, 2)
        train_cfg = TrainConfig(sampling=SamplingConfig(max_clip_frames=200, max_prefix_frames=50))
        path = self.root / "checkpoint.pt"
        save_checkpoint(
            path, model, torch.optim.AdamW(model.parameters()), None, 0, ModelConfig(), train_cfg
        )
        saved = torch.load(path, map_location="cpu", weights_only=True)
        # Stored once: resume, export and inference all read the same copy.
        self.assertNotIn("sampling", saved)
        self.assertEqual(saved["train_config"]["sampling"], asdict(train_cfg.sampling))
        loaded = load_checkpoint(path)
        self.assertEqual(loaded.train_config["sampling"], asdict(train_cfg.sampling))
        exported = build_export_config(ModelConfig(), loaded.train_config)
        self.assertEqual(exported["sampling"], asdict(train_cfg.sampling))


class ModelCompatibilityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_checkpoint_must_tokenize_like_the_configured_model(self):
        cfg = tiny_config()
        check_model_config_compatibility("checkpoint.pt", cfg, replace(cfg, dropout=0.1))
        for field, value in (("text_add_bos", False), ("text_vocab_size", 31)):
            other = replace(cfg, **{field: value})
            for saved, current in ((cfg, other), (other, cfg)):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"'{field}'"):
                    check_model_config_compatibility("checkpoint.pt", saved, current)
