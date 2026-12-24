"""The Linear layers each quantization profile selects on the model.

The expected sets are spelled out here, independently of the profile filters: a module
that is renamed or added drops out of a profile silently otherwise.
"""

import unittest

import torch

from irodori_tts.quantization.torchao import QUANTIZATION_PROFILES, quantize_model
from tests.support import tiny_model, tiny_t5gemma2_model

# The tiny model has two diffusion blocks, one block per latent encoder and two backbone
# layers.
SELF_ATTENTION = [f"attention.{name}" for name in ("wq", "wk", "wv", "wo", "gate")]
MLP = [f"mlp.{name}" for name in ("w1", "w2", "w3")]
CONDITION_KV = [
    f"attention.w{kind}_{condition}"
    for condition in ("text", "speaker", "voice", "style", "latent")
    for kind in "kv"
]
CORE = [
    *(
        f"pretrained_{condition}_backbone.backbone.layers.{layer}.{name}"
        for condition in ("text", "caption")
        for layer in range(2)
        for name in ("attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo")
    ),
    *(
        f"{encoder}_encoder.blocks.0.{name}"
        for encoder in ("speaker", "prefix")
        for name in SELF_ATTENTION + MLP
    ),
    *(
        f"blocks.{block}.{name}"
        for block in range(2)
        for name in SELF_ATTENTION + CONDITION_KV + MLP
    ),
]
# What `core` keeps in the compute precision: projectors, input/output projections, the
# timestep embeddings, AdaLN and the Duration Predictor.
KEPT_BY_CORE = (
    "text_encoder.",
    "caption_encoder.",
    "style_encoder.",
    "speaker_encoder.in_proj",
    "prefix_encoder.in_proj",
    "duration_predictor.",
    "cond_module.",
    "delta_cond_module.",
    "in_proj",
    "out_proj",
    "blocks.0.attention_adaln.",
    "blocks.0.mlp_adaln.",
    "blocks.1.attention_adaln.",
    "blocks.1.mlp_adaln.",
)


class QuantizationProfileTests(unittest.TestCase):
    def quantize(self, profile, flow):
        """(quantized module names, names of all Linear layers) of a tiny model."""
        model = tiny_model(use_duration_predictor=True, flow_parameterization=flow)
        linear = {
            name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
        }
        model = model.eval().to(torch.bfloat16)
        return set(quantize_model(model, profile=profile)), linear

    def test_every_profile_is_pinned(self):
        self.assertEqual(QUANTIZATION_PROFILES, ("core", "all-linear"))

    def test_core_quantizes_the_transformer_stacks(self):
        self.assertEqual(len(CORE), len(set(CORE)))
        for flow in ("rf_velocity", "meanflow"):
            with self.subTest(flow=flow):
                quantized, linear = self.quantize("core", flow)
                self.assertEqual(quantized, set(CORE))
                kept = linear - quantized
                self.assertEqual(
                    {name for name in kept if not name.startswith(KEPT_BY_CORE)}, set()
                )
                self.assertEqual("delta_cond_module.0" in kept, flow == "meanflow")

    def test_core_quantizes_the_layers_of_a_t5gemma2_backbone(self):
        model = tiny_t5gemma2_model(use_duration_predictor=True)
        linear = {
            name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
        }
        quantized = set(quantize_model(model.eval().to(torch.bfloat16), profile="core"))
        backbone = {
            f"pretrained_{condition}_backbone.backbone.layers.{layer}.{name}"
            for condition in ("text", "caption")
            for layer in range(2)
            for name in (
                *(f"self_attn.{projection}_proj" for projection in "qkvo"),
                *(f"mlp.{projection}_proj" for projection in ("gate", "up", "down")),
            )
        }
        self.assertEqual({name for name in quantized if "_backbone." in name}, backbone)
        # These are all the Linear layers of the backbones, and the rest is as with ModernBERT.
        self.assertEqual({name for name in linear if "_backbone." in name}, backbone)
        self.assertEqual(quantized - backbone, {name for name in CORE if "_backbone." not in name})

    def test_all_linear_quantizes_every_linear_layer(self):
        for flow in ("rf_velocity", "meanflow"):
            with self.subTest(flow=flow):
                quantized, linear = self.quantize("all-linear", flow)
                self.assertEqual(quantized, linear)
                self.assertIn("duration_predictor.token_out_proj", quantized)
                self.assertEqual("delta_cond_module.0" in quantized, flow == "meanflow")
