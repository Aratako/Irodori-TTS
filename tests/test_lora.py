"""LoRA: the modules each target preset adapts, the bases training refuses, and merging an
adapter into its base for export.

The expected module sets are spelled out here, independently of the preset expressions: a
module that is renamed or added drops out of a preset silently otherwise.
"""

import hashlib
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from convert_checkpoint_to_safetensors import _load_adapter_source, _load_merge_base
from irodori_tts.checkpoint import build_export_config, build_export_metadata
from irodori_tts.config import TrainConfig
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.lora import (
    LORA_TARGET_PRESETS,
    apply_lora,
    load_lora_adapter,
    resolve_lora_modules_to_save,
)
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.quantization.torchao import quantize_model
from irodori_tts.training.checkpoint_init import load_run_base
from irodori_tts.training.checkpoints import save_checkpoint
from irodori_tts.training.cli import RunConfig
from tests.support import (
    batch,
    make_nonzero,
    save_base,
    save_v41_checkpoint,
    tiny_backbone_config,
    tiny_config,
    tiny_model,
    tiny_t5gemma2_model,
)

# The tiny model has two diffusion blocks, one block per latent encoder and two backbone
# layers.
CONDITION_KV = [
    f"w{kind}_{condition}"
    for condition in ("text", "speaker", "voice", "style", "latent")
    for kind in "kv"
]


DIFFUSION_ATTN = [
    f"blocks.{block}.attention.{name}"
    for block in range(2)
    for name in ["wq", "wk", "wv", "wo", "gate", *CONDITION_KV]
]


DIFFUSION_CONDITION_KV = [
    f"blocks.{block}.attention.{name}" for block in range(2) for name in CONDITION_KV
]


DIFFUSION_MLP = [f"blocks.{block}.mlp.{name}" for block in range(2) for name in ("w1", "w2", "w3")]


ADALN = [
    f"blocks.{block}.{adaln}.{part}_{side}"
    for block in range(2)
    for adaln in ("attention_adaln", "mlp_adaln")
    for part in ("shift", "scale", "gate")
    for side in ("down", "up")
]


TIMESTEP = ["cond_module.0", "cond_module.2", "cond_module.4"]


MEANFLOW_TIMESTEP = ["delta_cond_module.0", "delta_cond_module.2", "delta_cond_module.4"]


IN_OUT = ["in_proj", "out_proj"]


PROJECTORS = [
    f"{encoder}_encoder.{name}"
    for encoder in ("text", "caption", "style")
    for name in ("projector", "residual_up", "residual_down")
]


def encoder_attn(encoder):
    return [f"{encoder}.blocks.0.attention.{name}" for name in ("wq", "wk", "wv", "wo", "gate")]


def encoder_mlp(encoder):
    return [f"{encoder}.blocks.0.mlp.{name}" for name in ("w1", "w2", "w3")]


def backbone(parts):
    return [
        f"pretrained_{condition}_backbone.backbone.layers.{layer}.{part}"
        for condition in ("text", "caption")
        for layer in range(2)
        for part in parts
    ]


BACKBONE_ATTN = backbone(["attn.Wqkv", "attn.Wo"])


BACKBONE_MLP = backbone(["mlp.Wi", "mlp.Wo"])


LATENT_ENCODERS = ("speaker_encoder", "prefix_encoder")


LATENT_ENCODER_IN = [f"{encoder}.in_proj" for encoder in LATENT_ENCODERS]


LATENT_ENCODER_ATTN = [name for encoder in LATENT_ENCODERS for name in encoder_attn(encoder)]


LATENT_ENCODER_MLP = [name for encoder in LATENT_ENCODERS for name in encoder_mlp(encoder)]


# Preset -> (modules on every model, further modules on a MeanFlow model).
EXPECTED = {
    "speaker_attn_mlp": (
        [
            "speaker_encoder.in_proj",
            *encoder_attn("speaker_encoder"),
            *encoder_mlp("speaker_encoder"),
        ],
        [],
    ),
    "diffusion_attn": (DIFFUSION_ATTN, []),
    "diffusion_attn_mlp": (DIFFUSION_ATTN + DIFFUSION_MLP, []),
    "pretrained_backbone_attn": (BACKBONE_ATTN, []),
    "pretrained_backbone_attn_mlp": (BACKBONE_ATTN + BACKBONE_MLP, []),
    "all_attn": (DIFFUSION_ATTN + LATENT_ENCODER_ATTN + BACKBONE_ATTN, []),
    "diffusion_full": (
        TIMESTEP + IN_OUT + DIFFUSION_ATTN + DIFFUSION_MLP + ADALN,
        MEANFLOW_TIMESTEP,
    ),
    "adaln": (ADALN, []),
    "conditioning": (
        TIMESTEP + LATENT_ENCODER_IN + PROJECTORS + DIFFUSION_CONDITION_KV,
        MEANFLOW_TIMESTEP,
    ),
    "all_attn_mlp": (
        DIFFUSION_ATTN
        + DIFFUSION_MLP
        + LATENT_ENCODER_IN
        + LATENT_ENCODER_ATTN
        + LATENT_ENCODER_MLP
        + BACKBONE_ATTN
        + BACKBONE_MLP,
        [],
    ),
    "all_linear": (
        TIMESTEP
        + IN_OUT
        + DIFFUSION_ATTN
        + DIFFUSION_MLP
        + ADALN
        + LATENT_ENCODER_IN
        + LATENT_ENCODER_ATTN
        + LATENT_ENCODER_MLP
        + PROJECTORS
        + BACKBONE_ATTN
        + BACKBONE_MLP,
        MEANFLOW_TIMESTEP,
    ),
}


def apply_preset(model, preset, modules_to_save):
    return apply_lora(
        model,
        TrainConfig(
            lora_enabled=True,
            lora_r=2,
            lora_target_modules=preset,
            lora_modules_to_save=modules_to_save,
        ),
    )


def adapted_modules(model, preset):
    """Names of the modules that PEFT wrapped with a LoRA layer."""
    adapter = apply_preset(model, preset, None)
    return {
        name.removeprefix("base_model.model.")
        for name, module in adapter.named_modules()
        if hasattr(module, "lora_A")
    }


def save_adapter(path, model, base_path, **lora_settings):
    """Wrap ``model`` (which holds the base weights) and save a trained-looking adapter."""
    cfg = model.cfg
    train_cfg = TrainConfig(**{"lora_enabled": True, "lora_r": 2, "lora_alpha": 2, **lora_settings})
    adapter = apply_lora(model, train_cfg)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in adapter.parameters():
            # lora_B starts at zero; the saved Duration Predictor and the biases that
            # lora_bias trains start as copies.
            if parameter.requires_grad:
                parameter.normal_(std=0.05, generator=generator)
    save_checkpoint(
        path,
        adapter,
        torch.optim.AdamW(adapter.parameters()),
        None,
        1,
        cfg,
        train_cfg,
        base_init={"mode": "checkpoint", "checkpoint_path": str(base_path)},
    )
    return {
        name.replace("base_model.model.", "").replace("modules_to_save.default.", ""): value
        for name, value in adapter.state_dict().items()
        if "modules_to_save" in name
    }


class LoraPresetTests(unittest.TestCase):
    def test_every_preset_is_pinned(self):
        self.assertEqual(set(EXPECTED), set(LORA_TARGET_PRESETS))
        self.assertIn(TrainConfig().lora_target_modules, LORA_TARGET_PRESETS)

    def test_presets_adapt_the_expected_modules(self):
        for flow, is_meanflow in (("rf_velocity", False), ("meanflow", True)):
            for preset, (common, meanflow_only) in EXPECTED.items():
                with self.subTest(flow=flow, preset=preset):
                    expected = common + (meanflow_only if is_meanflow else [])
                    self.assertEqual(len(expected), len(set(expected)))
                    model = tiny_model(use_duration_predictor=True, flow_parameterization=flow)
                    self.assertEqual(adapted_modules(model, preset), set(expected))

    def test_all_linear_leaves_only_the_duration_predictor(self):
        for flow in ("rf_velocity", "meanflow"):
            with self.subTest(flow=flow):
                model = tiny_model(use_duration_predictor=True, flow_parameterization=flow)
                linear = {
                    name
                    for name, module in model.named_modules()
                    if isinstance(module, torch.nn.Linear)
                }
                left = linear - adapted_modules(model, "all_linear")
                self.assertTrue(left)
                self.assertTrue(all(name.startswith("duration_predictor.") for name in left), left)

    def test_auto_saves_the_duration_predictor_in_full(self):
        self.assertEqual(
            resolve_lora_modules_to_save("auto", use_duration_predictor=True),
            ["duration_predictor"],
        )
        self.assertIsNone(resolve_lora_modules_to_save("auto", use_duration_predictor=False))
        predictor = tiny_model(use_duration_predictor=True).duration_predictor
        predictor_parameters = {name for name, _ in predictor.named_parameters()}
        for preset in LORA_TARGET_PRESETS:
            with self.subTest(preset=preset):
                adapter = apply_preset(tiny_model(use_duration_predictor=True), preset, "auto")
                trained_in_full = {
                    name.removeprefix("base_model.model.")
                    for name, parameter in adapter.named_parameters()
                    if parameter.requires_grad and ".lora_" not in name
                }
                # The predictor is trained as a whole, and no preset adapts it as well.
                self.assertEqual(
                    trained_in_full,
                    {
                        f"duration_predictor.modules_to_save.default.{name}"
                        for name in predictor_parameters
                    },
                )
                self.assertFalse(
                    [
                        name
                        for name, module in adapter.named_modules()
                        if hasattr(module, "lora_A") and "duration_predictor" in name
                    ]
                )


class LoraT5Gemma2BackboneTests(unittest.TestCase):
    def test_backbone_presets_adapt_the_layers_of_a_t5gemma2_backbone(self):
        attn = backbone([f"self_attn.{name}_proj" for name in "qkvo"])
        mlp = backbone([f"mlp.{name}_proj" for name in ("gate", "up", "down")])
        self.assertEqual(
            {
                name
                for name, module in tiny_t5gemma2_model().named_modules()
                if isinstance(module, torch.nn.Linear) and "_backbone." in name
            },
            set(attn + mlp),
        )
        for preset, expected in (
            ("pretrained_backbone_attn", attn),
            ("pretrained_backbone_attn_mlp", attn + mlp),
            ("all_attn", attn),
            ("all_attn_mlp", attn + mlp),
            ("all_linear", attn + mlp),
            ("diffusion_full", []),
        ):
            with self.subTest(preset=preset):
                adapted = adapted_modules(tiny_t5gemma2_model(), preset)
                self.assertEqual({name for name in adapted if "_backbone." in name}, set(expected))
                # Outside the backbones the preset is what it is with ModernBERT.
                self.assertEqual(
                    {name for name in adapted if "_backbone." not in name},
                    {name for name in EXPECTED[preset][0] if "_backbone." not in name},
                )


class LoraTrainableParameterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_lora_updates_only_the_adapter_weights(self):
        model = TextToLatentRFDiT(tiny_config())
        make_nonzero(model)
        wrapped = apply_lora(
            model,
            TrainConfig(
                lora_enabled=True,
                lora_r=2,
                lora_alpha=2,
                lora_target_modules="diffusion_attn",
                lora_modules_to_save=None,
            ),
        )
        b = batch()
        y = wrapped(batch=b, x_t=b["latent"], t=torch.full((2,), 0.5), latent_mask=b["latent_mask"])
        y.square().mean().backward()
        active = {name: p for name, p in wrapped.named_parameters() if p.requires_grad}
        self.assertTrue(active)
        self.assertTrue(all("lora_" in name for name in active))
        for key in ("wk_voice", "wv_voice", "wk_style", "wv_style"):
            self.assertTrue(any(f".{key}.lora_A." in name for name in active))
        self.assertTrue(
            any("wk_latent" in name and p.grad is not None for name, p in active.items())
        )

    def test_attention_presets_adapt_the_history_encoder(self):
        for preset in ("all_attn", "all_attn_mlp", "all_linear"):
            model = TextToLatentRFDiT(tiny_config())
            wrapped = apply_lora(model, TrainConfig(lora_enabled=True, lora_target_modules=preset))
            prefix = wrapped.prefix_encoder.blocks[0]
            for name in ("wq", "wk", "wv", "wo", "gate"):
                with self.subTest(preset=preset, projection=name):
                    self.assertTrue(
                        getattr(prefix.attention, name).lora_A.default.weight.requires_grad
                    )
            self.assertEqual(hasattr(prefix.mlp.w1, "lora_A"), preset != "all_attn")


class LoraInferenceTests(unittest.TestCase):
    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.version.cuda
        and find_spec("triton")
        and torch.cuda.get_device_capability()[0] >= 8,
        "requires NVIDIA Ampere or newer and Triton",
    )
    def test_graph_switches_adapter_and_restores_base_without_recapture(self):
        model = tiny_model(use_duration_predictor=True).eval()
        make_nonzero(model)
        adapter = apply_preset(
            deepcopy(model), ["blocks.0.attention.wq", "blocks.0.attention.wk_text"], "auto"
        )
        with torch.no_grad():
            for name, param in adapter.named_parameters():
                if "lora_B" in name:
                    param.fill_(0.1)
            adapter.duration_predictor.token_out_proj.bias.add_(2)
        with (
            tempfile.TemporaryDirectory() as path,
            patch("irodori_tts.inference_runtime.SilentCipherWatermarker"),
        ):
            adapter.save_pretrained(path)
            runtime = InferenceRuntime(
                key=RuntimeKey(checkpoint="unused", model_device="cuda", model_precision="bf16"),
                model_cfg=model.cfg,
                train_cfg=None,
                model=model.cuda().bfloat16(),
                tokenizer=None,
                codec=None,
            )
            inputs = batch("cuda")
            inputs["ref_latent"] = inputs["ref_latent"].bfloat16()
            mask = torch.ones(2, 8, device="cuda", dtype=torch.bool)

            def run(directory):
                req = SamplingRequest(text="test", lora_adapter=directory)
                with (
                    runtime._select_lora_adapter(
                        req, messages=[], stage_timings=[], log_fn=lambda _: None
                    ),
                    torch.inference_mode(),
                ):
                    graphs = runtime._graphs_for(req)
                    states, frames = graphs.encode(
                        inputs,
                        has_reference=True,
                        has_voice=True,
                        has_style=True,
                        duration_text=(inputs["text_ids"].cpu(), inputs["text_mask"].cpu()),
                    )
                    entry = graphs.bind(states, mask)
                    return (
                        entry,
                        frames.clone(),
                        graphs.projections[0][0].clone(),
                        graphs.context_weights["text"][0].clone(),
                    )

            base = run(None)
            with patch(
                "irodori_tts.velocity_graphs._capture", side_effect=AssertionError("recaptured")
            ):
                active = run(path)
                restored = run(None)
            self.assertIs(active[0], base[0])
            for before, changed, after in zip(base[1:], active[1:], restored[1:], strict=True):
                self.assertFalse(torch.equal(changed, before))
                self.assertTrue(torch.equal(after, before))

    @torch.no_grad()
    def test_load_adapter_on_int8_weight_only_base(self):
        # Dynamic inference never merges the adapter into the packed weight.
        adapter = apply_preset(tiny_model(), ["blocks.0.attention.wq"], None)
        layer = adapter.blocks[0].attention.wq
        layer.lora_A["default"].weight.fill_(0.1)
        layer.lora_B["default"].weight.fill_(0.1)
        model = tiny_model().eval().bfloat16()
        quantize_model(model)
        x = torch.ones(1, 2, model.cfg.model_dim, dtype=torch.bfloat16)
        base = model.blocks[0].attention.wq(x)
        with tempfile.TemporaryDirectory() as path:
            adapter.save_pretrained(path)
            loaded = load_lora_adapter(model, path, is_trainable=False, torch_device="cpu")
        self.assertFalse(torch.equal(loaded.blocks[0].attention.wq(x), base))
        with loaded.disable_adapter():
            torch.testing.assert_close(loaded.blocks[0].attention.wq(x), base)


class LoraMergeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def merge(self, adapter, base=None):
        source = _load_adapter_source(
            self.root / adapter, base_checkpoint=None if base is None else str(self.root / base)
        )
        return source.state, asdict(source.model_cfg)

    def test_meanflow_base_is_loaded_as_stored(self):
        model = tiny_model(flow_parameterization="meanflow", use_duration_predictor=True)
        base = save_base(self.root / "mf.pt", model)
        save_adapter(self.root / "adapter", model, self.root / "mf.pt", lora_modules_to_save=None)
        state, config = self.merge("adapter")
        self.assertEqual(config["flow_parameterization"], "meanflow")
        self.assertEqual(state.keys(), base.keys())
        changed = {key for key in base if not torch.equal(state[key], base[key])}
        # diffusion_attn adapts the attention projections of every block and nothing else.
        self.assertTrue(changed)
        self.assertTrue(all(key.startswith("blocks.") and ".attention." in key for key in changed))
        self.assertTrue(any(key.startswith("delta_cond_module.") for key in base))

    def test_adapter_supplies_a_duration_predictor_the_base_lacks(self):
        base_model = tiny_model()
        base = save_base(self.root / "rf.pt", base_model)
        for name, modules_to_save in (("carried", "auto"), ("not_carried", None)):
            model = tiny_model(use_duration_predictor=True)
            model.load_state_dict(base, strict=False)
            saved = save_adapter(
                self.root / name, model, self.root / "rf.pt", lora_modules_to_save=modules_to_save
            )
            if modules_to_save is None:
                # Nothing would define the predictor: it must not be left at its random init.
                with self.assertRaisesRegex(ValueError, "neither in the base nor in the adapter"):
                    self.merge(name)
                continue
            state, config = self.merge(name)
            self.assertTrue(config["use_duration_predictor"])
            duration = {key for key in state if key.startswith("duration_predictor.")}
            self.assertEqual(duration, saved.keys())
            for key in duration:
                torch.testing.assert_close(state[key], saved[key], rtol=0, atol=0)
            for key in ("out_proj.weight", "speaker_norm.weight"):
                torch.testing.assert_close(state[key], base[key], rtol=0, atol=0)

    def test_base_that_differs_from_the_trained_one_is_rejected(self):
        model = tiny_model()
        save_base(self.root / "rf.pt", model)
        save_adapter(self.root / "adapter", model, self.root / "rf.pt")
        self.merge("adapter")
        for name, changes, message in (
            ("meanflow", {"flow_parameterization": "meanflow"}, "meanflow model"),
            ("bos", {"text_add_bos": False}, "text_add_bos"),
            ("tokens", {"text_special_tokens": ["<slow>", "</slow>"]}, "text_special_tokens"),
            ("wide", {"model_dim": 40}, "model_dim"),
            ("duration", {"use_duration_predictor": True}, "has a Duration Predictor"),
        ):
            with self.subTest(base=name):
                save_base(self.root / f"{name}.pt", tiny_model(**changes))
                with self.assertRaisesRegex(ValueError, message):
                    self.merge("adapter", f"{name}.pt")
        save_v41_checkpoint(self.root / "v41.safetensors")
        with self.assertRaisesRegex(ValueError, "Unsupported model config: expected a v5"):
            self.merge("adapter", "v41.safetensors")

    def test_training_refuses_a_base_its_adapter_could_not_be_merged_into(self):
        def start(base, lora=True, modules_to_save="auto", train_mode="rf", **model):
            run = RunConfig(
                model_cfg=tiny_config(**model),
                train_cfg=TrainConfig(
                    lora_enabled=lora, lora_modules_to_save=modules_to_save, train_mode=train_mode
                ),
                init_checkpoint=str(self.root / base),
                resume=None,
                optimizer_explicit=False,
            )
            return load_run_base(run)

        save_base(self.root / "rf.pt", tiny_model())
        save_base(self.root / "duration.pt", tiny_model(use_duration_predictor=True))
        save_v41_checkpoint(self.root / "v41.safetensors")
        # The merge rejects these (see the tests above), so the run must not start.
        with self.assertRaisesRegex(ValueError, "LoRA training needs a v5 base checkpoint"):
            start("v41.safetensors", text_special_tokens=[])
        with self.assertRaisesRegex(ValueError, "Set model.use_duration_predictor: true"):
            start("duration.pt")
        # A MeanFlow base cannot be trained on at all, whatever its predictor.
        for name, predictor in (("meanflow.pt", False), ("meanflow_duration.pt", True)):
            save_base(
                self.root / name,
                tiny_model(flow_parameterization="meanflow", use_duration_predictor=predictor),
            )
            for configured in (False, True):
                with self.assertRaisesRegex(ValueError, "LoRA training needs an RF base"):
                    start(name, use_duration_predictor=configured)
        (self.root / "adapter").mkdir()
        with self.assertRaisesRegex(ValueError, "is a directory.*--resume"):
            start("adapter")
        with self.assertRaisesRegex(ValueError, "is a directory.*--resume"):
            start("adapter", lora=False)
        for modules_to_save in (None, "none", "out_proj", ["duration_predictor.token_blocks"]):
            with (
                self.subTest(modules_to_save=modules_to_save),
                self.assertRaisesRegex(ValueError, "has no Duration Predictor"),
            ):
                start("rf.pt", modules_to_save=modules_to_save, use_duration_predictor=True)
        # What the merge accepts, and full training from either base, is not affected.
        self.assertEqual(start("rf.pt").path, self.root / "rf.pt")
        start("rf.pt", modules_to_save=None)
        start("rf.pt", use_duration_predictor=True)
        start(
            "rf.pt", modules_to_save=["out_proj", "duration_predictor"], use_duration_predictor=True
        )
        start("duration.pt", use_duration_predictor=True)
        start("duration.pt", modules_to_save=None, use_duration_predictor=True)
        start("v41.safetensors", lora=False)
        start("duration.pt", lora=False)
        start("rf.pt", lora=False, modules_to_save=None, use_duration_predictor=True)

    def save_exported_base(self, name, model, dtype_of):
        state = {
            key: value.to(dtype_of(key)) if value.is_floating_point() else value
            for key, value in model.state_dict().items()
        }
        save_file(
            state,
            str(self.root / name),
            metadata=build_export_metadata(
                build_export_config(model.cfg, None), tiny_backbone_config().to_dict()
            ),
        )
        return state

    def file_digests(self, *paths):
        files = [file for path in paths for file in ([path] if path.is_file() else path.rglob("*"))]
        return {
            file: hashlib.sha256(file.read_bytes()).hexdigest() for file in files if file.is_file()
        }

    def check_merge_of_exported_base(self, dtype_of, *, adapter_adds_predictor, **lora_settings):
        """The merge is base + (lora_alpha / lora_r) * B @ A in FP32, stored in the dtypes of
        the base; ``dtype_of`` gives the floating dtype of each base tensor."""
        if isinstance(dtype_of, torch.dtype):
            single_dtype = dtype_of

            def dtype_of(key):
                return single_dtype

        base_model = tiny_model(use_duration_predictor=not adapter_adds_predictor)
        with torch.no_grad():
            base_model.out_proj.weight.normal_(std=0.1)
        base = self.save_exported_base("base.safetensors", base_model, dtype_of)
        base_float_dtypes = {value.dtype for value in base.values() if value.is_floating_point()}
        # Training copies the base into an FP32 model; the adapter is trained against that.
        model = tiny_model(use_duration_predictor=True)
        model.load_state_dict({key: value.float() for key, value in base.items()}, strict=False)
        model_keys = set(model.state_dict())
        settings = {"lora_r": 2, "lora_alpha": 2, "lora_modules_to_save": "auto", **lora_settings}
        saved = save_adapter(
            self.root / "adapter", model, self.root / "base.safetensors", **settings
        )
        scale = settings["lora_alpha"] / settings["lora_r"]
        # The wrapped model: adapter weights, and the base weights with the biases that
        # lora_bias trained.
        trained = {
            key.replace(".base_layer.", "."): value for key, value in model.state_dict().items()
        }
        trained_biases = {
            key
            for key, value in trained.items()
            if key in base and key.endswith(".bias") and not torch.equal(value, base[key].float())
        }
        digests = self.file_digests(self.root / "base.safetensors", self.root / "adapter")
        state, _ = self.merge("adapter")
        # Neither input is written to.
        self.assertEqual(
            self.file_digests(self.root / "base.safetensors", self.root / "adapter"), digests
        )
        self.assertEqual(set(state), model_keys)
        adapted = set()
        integer = set()
        for key, value in state.items():
            if not value.is_floating_point():
                integer.add(key)
                self.assertEqual(value.dtype, saved[key].dtype, key)
                torch.testing.assert_close(value, saved[key], rtol=0, atol=0, msg=key)
                if key in base:
                    self.assertEqual(value.dtype, base[key].dtype, key)
                    torch.testing.assert_close(value, base[key], rtol=0, atol=0, msg=key)
                continue
            if key in base:
                dtype = base[key].dtype
            else:
                # Only the adapter has it: the dtype of the base if that is a single one.
                dtype = next(iter(base_float_dtypes)) if len(base_float_dtypes) == 1 else None
                dtype = dtype or torch.float32
            self.assertEqual(value.dtype, dtype, key)
            if key.startswith("duration_predictor."):
                # Saved in full with the adapter, whether or not the base has one.
                expected = saved[key]
            elif key in trained_biases:
                expected = trained[key]
            else:
                expected = base[key].float()
                lora_a = trained.get(key.removesuffix(".weight") + ".lora_A.default.weight")
                if lora_a is not None:
                    lora_b = trained[key.removesuffix(".weight") + ".lora_B.default.weight"]
                    expected = expected + (lora_b @ lora_a) * scale
                    adapted.add(key)
            torch.testing.assert_close(value, expected.to(dtype), rtol=0, atol=0, msg=key)
        self.assertEqual(integer, {"duration_predictor.bracket_codes"})
        self.assertIn("blocks.0.attention.wq.weight", adapted)
        if "lora_target_modules" not in settings:
            self.assertEqual(len(adapted), 30)
        return state, base, adapted, trained_biases

    def test_bfloat16_base_is_merged_in_float32_and_stored_in_bfloat16(self):
        for adapter_adds_predictor in (False, True):
            with self.subTest(adapter_adds_predictor=adapter_adds_predictor):
                state, base, adapted, _ = self.check_merge_of_exported_base(
                    torch.bfloat16, adapter_adds_predictor=adapter_adds_predictor
                )
                # The update is not lost to rounding in the dtype of the base, and what the
                # adapter does not touch is the base bit for bit.
                for key in adapted:
                    self.assertFalse(torch.equal(state[key], base[key]), key)
                for key in base.keys() - adapted:
                    if not key.startswith("duration_predictor."):
                        torch.testing.assert_close(state[key], base[key], rtol=0, atol=0)

    def test_float32_base_is_merged_as_base_plus_update(self):
        for adapter_adds_predictor in (False, True):
            with self.subTest(adapter_adds_predictor=adapter_adds_predictor):
                self.check_merge_of_exported_base(
                    torch.float32, adapter_adds_predictor=adapter_adds_predictor
                )

    def test_update_is_scaled_by_alpha_over_rank(self):
        for rank, alpha in ((16, 32), (2, 6), (4, 1)):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(rank=rank, alpha=alpha, dtype=dtype):
                    self.check_merge_of_exported_base(
                        dtype, adapter_adds_predictor=False, lora_r=rank, lora_alpha=alpha
                    )

    def test_base_with_mixed_dtypes_keeps_the_dtype_of_each_tensor(self):
        def dtype_of(key):
            if key.startswith("blocks.0."):
                return torch.bfloat16
            if key.startswith(("pretrained_text_backbone.", "duration_predictor.")):
                return torch.float16
            return torch.float32

        for adapter_adds_predictor in (False, True):
            with self.subTest(adapter_adds_predictor=adapter_adds_predictor):
                state, base, adapted, _ = self.check_merge_of_exported_base(
                    dtype_of, adapter_adds_predictor=adapter_adds_predictor
                )
                self.assertEqual(state["blocks.0.attention.wq.weight"].dtype, torch.bfloat16)
                self.assertEqual(state["blocks.1.attention.wq.weight"].dtype, torch.float32)
                self.assertEqual(
                    state["pretrained_text_backbone.backbone.final_norm.weight"].dtype,
                    torch.float16,
                )
                # A predictor that only the adapter has stays FP32 beside a mixed base.
                self.assertEqual(
                    state["duration_predictor.token_out_proj.weight"].dtype,
                    torch.float32 if adapter_adds_predictor else torch.float16,
                )
                for key in base.keys() - adapted:
                    if not key.startswith("duration_predictor."):
                        torch.testing.assert_close(state[key], base[key], rtol=0, atol=0)

    def test_biases_trained_with_the_adapter_are_merged(self):
        for adapter_adds_predictor in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(adapter_adds_predictor=adapter_adds_predictor, dtype=dtype):
                    state, base, _, trained_biases = self.check_merge_of_exported_base(
                        dtype,
                        adapter_adds_predictor=adapter_adds_predictor,
                        lora_bias="all",
                        lora_target_modules="all_linear",
                    )
                    # Every bias outside the Duration Predictor, in adapted layers or not.
                    self.assertEqual(
                        trained_biases,
                        {
                            key
                            for key in base
                            if key.endswith(".bias") and not key.startswith("duration_predictor.")
                        },
                    )
                    self.assertIn("out_proj.bias", trained_biases)
                    self.assertIn("text_encoder.projector.bias", trained_biases)
                    for key in trained_biases:
                        self.assertFalse(torch.equal(state[key], base[key]), key)

    def test_merge_reads_a_training_checkpoint_without_changing_it(self):
        model = tiny_model()
        base = save_base(self.root / "rf.pt", model)
        save_adapter(self.root / "adapter", model, self.root / "rf.pt", lora_r=16, lora_alpha=32)
        digests = self.file_digests(self.root / "rf.pt", self.root / "adapter")
        state, _ = self.merge("adapter")
        self.assertEqual(self.file_digests(self.root / "rf.pt", self.root / "adapter"), digests)
        self.assertEqual(state.keys(), base.keys())
        self.assertTrue(any(not torch.equal(state[key], base[key]) for key in base))

    def test_base_weights_missing_or_extra_are_rejected_and_values_are_kept(self):
        source = tiny_model()
        cfg = source.cfg

        def load(state):
            return _load_merge_base(
                cfg,
                state,
                asdict(cfg),
                tiny_backbone_config().to_dict(),
                self.root / "base.pt",
                self.root / "no_adapter",
            )

        state = source.state_dict()
        # A BF16 base is widened to FP32 for the merge, which changes no value. The tensors
        # of the base are released as the model takes their values.
        consumed = {key: value.to(torch.bfloat16) for key, value in state.items()}
        loaded = load(consumed)
        self.assertEqual(consumed, {})
        for key, value in loaded.state_dict().items():
            self.assertEqual(value.dtype, state[key].dtype, key)
            torch.testing.assert_close(
                value, state[key].to(torch.bfloat16).to(value.dtype), rtol=0, atol=0
            )
        for key in ("out_proj.weight", "blocks.0.attention.wk_latent.weight"):
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, "neither in the"):
                load({name: value for name, value in state.items() if name != key})
        with self.assertRaisesRegex(ValueError, "does not have"):
            load({**state, "duration_predictor.null_speaker": torch.zeros(24)})
