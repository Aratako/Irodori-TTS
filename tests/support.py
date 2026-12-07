"""Fixtures shared by the unit tests: tiny models of the current layout, a hand-built v4.1
source, a word-level tokenizer and checkpoints written the way training writes them."""

import functools
import json
import tempfile

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    ModernBertConfig,
    ModernBertModel,
    PreTrainedTokenizerFast,
    T5Gemma2Config,
)
from transformers.utils import logging as transformers_logging

from irodori_tts.checkpoint import (
    build_export_config,
    build_export_metadata,
    build_model,
    load_checkpoint,
    load_training_checkpoint,
    read_v5_model_config,
)
from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.duration_units import bracket_token_codes
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.checkpoints import save_checkpoint

# Every model construction loads the tiny backbone; keep the test output readable.
transformers_logging.disable_progress_bar()

# Base vocabulary of the tiny models; the IDs after it are TINY_SPECIAL_TOKENS.
TINY_VOCAB = ["<pad>", "<bos>", "a", "b", "c", "[", "]", "][", "▁[", "![", "x", "y", "[]"]
TINY_VOCAB += [f"t{i}" for i in range(32 - len(TINY_VOCAB))]
TINY_SPECIAL_TOKENS = ["<slow>", "</slow>", "<soft>", "</soft>"]


def tiny_backbone_config(vocab_size=len(TINY_VOCAB)):
    """A two-layer ModernBERT, the architecture of the released text/caption backbones."""
    return ModernBertConfig(
        vocab_size=vocab_size,
        hidden_size=24,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        cls_token_id=1,
        sep_token_id=1,
    )


def save_tiny_backbone(path, vocab_size=len(TINY_VOCAB)):
    """Write backbone weights that are the same in every process and for every seed."""
    rng_state = torch.get_rng_state()
    try:
        backbone = ModernBertModel(tiny_backbone_config(vocab_size))
    finally:
        # Building the backbone must not shift the random stream of the calling test.
        torch.set_rng_state(rng_state)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, parameter in backbone.named_parameters():
            if name.endswith("norm.weight"):
                parameter.fill_(1.0)
            else:
                parameter.normal_(std=0.02, generator=generator)
    backbone.save_pretrained(path)


@functools.cache
def _tiny_backbone_directory():
    directory = tempfile.TemporaryDirectory(prefix="irodori-tiny-backbone-")
    save_tiny_backbone(directory.name)
    return directory  # Removed when the process exits.


def tiny_backbone_dir():
    """Local directory used as text_tokenizer_repo; written once per process."""
    return _tiny_backbone_directory().name


def tiny_config(**changes):
    values = {
        "latent_dim": 4,
        "model_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "text_vocab_size": len(TINY_VOCAB),
        "text_special_tokens": list(TINY_SPECIAL_TOKENS),
        "text_tokenizer_repo": tiny_backbone_dir(),
        "text_encoder_revision": None,
        "text_dim": 16,
        "caption_dim": 16,
        "speaker_dim": 24,
        "speaker_layers": 1,
        "speaker_heads": 2,
        "speaker_patch_size": 4,
        "prefix_dim": 24,
        "prefix_layers": 1,
        "prefix_heads": 2,
        "timestep_embed_dim": 16,
        "adaln_rank": 8,
        "duration_hidden_dim": 16,
        "duration_layers": 1,
        "duration_dropout": 0,
    }
    values.update(changes)
    return ModelConfig(**values)


class _TinyTokenStrings:
    def convert_ids_to_tokens(self, ids):
        tokens = TINY_VOCAB + TINY_SPECIAL_TOKENS
        return [tokens[i] for i in ids]


def tiny_bracket_codes():
    return bracket_token_codes(_TinyTokenStrings(), len(TINY_VOCAB) + len(TINY_SPECIAL_TOKENS))


def tiny_model(**changes):
    """Tiny model; a Duration Predictor gets the bracket table of TINY_VOCAB."""
    model = TextToLatentRFDiT(tiny_config(**changes))
    if model.duration_predictor is not None:
        model.duration_predictor.set_bracket_codes(tiny_bracket_codes())
    return model


def tiny_t5gemma2_model(**changes):
    """Tiny model whose text and caption backbones are two-layer T5Gemma2 text encoders,
    the other backbone family the model code supports; nothing is downloaded."""
    text = {
        "vocab_size": len(TINY_VOCAB),
        "hidden_size": 24,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 12,
        "max_position_embeddings": 64,
        "sliding_window": 8,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 1,
    }
    vision = {
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "image_size": 8,
        "patch_size": 4,
    }
    verbosity = transformers_logging.get_verbosity()
    transformers_logging.set_verbosity_error()
    try:
        backbone_config = T5Gemma2Config(
            encoder={"text_config": text, "vision_config": vision, "mm_tokens_per_image": 4},
            decoder=text,
        ).to_dict()
        model = TextToLatentRFDiT(
            tiny_config(**changes),
            pretrained_backbone_config=backbone_config,
            load_pretrained_backbone_weights=False,
        )
    finally:
        transformers_logging.set_verbosity(verbosity)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        # Built without pretrained weights, the backbones hold uninitialized memory.
        for backbone in (model.pretrained_text_backbone, model.pretrained_caption_backbone):
            for parameter in backbone.parameters():
                parameter.normal_(std=0.02, generator=generator)
    if model.duration_predictor is not None:
        model.duration_predictor.set_bracket_codes(tiny_bracket_codes())
    return model


def batch(device="cpu"):
    b = {}
    for name in ("text", "voice", "style"):
        b[name + "_ids"] = torch.randint(1, 30, (2, 6), device=device)
        b[name + "_mask"] = torch.ones(2, 6, dtype=torch.bool, device=device)
    b.update(
        ref_latent=torch.randn(2, 8, 4, device=device),
        ref_mask=torch.ones(2, 8, dtype=torch.bool, device=device),
        prefix_latent=torch.randn(2, 9, 4, device=device),
        prefix_mask=torch.tensor([[1] * 9, [0] * 9], device=device, dtype=torch.bool),
        target_start=torch.tensor([60, 0], device=device),
        latent=torch.randn(2, 12, 4, device=device),
        latent_mask=torch.tensor([[1] * 12, [1] * 7 + [0] * 5], device=device, dtype=torch.bool),
        num_frames=torch.tensor([100, 30], device=device),
    )
    return b


def make_nonzero(model):
    # Initial decoder is zero; nonzero output is needed to expose conditioning bugs.
    with torch.no_grad():
        model.out_proj.weight.normal_(std=0.1)


def save_word_tokenizer(root):
    """Write a word-level tokenizer with the vocabulary [PAD], [UNK], hello, world."""
    tok = Tokenizer(
        models.WordLevel({"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}, unk_token="[UNK]")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(root)


def save_base(path, model):
    """Save ``model`` as a training checkpoint that a run can start from; returns a copy of
    its weights."""
    save_checkpoint(
        path, model, torch.optim.AdamW(model.parameters()), None, 0, model.cfg, TrainConfig()
    )
    return {key: value.clone() for key, value in model.state_dict().items()}


def roundtrip_checkpoint(model, path):
    """Exercise trainer saving, converter metadata and runtime loading offline.

    The CLI tests separately cover conversion with the bundled tokenizer.
    """
    training_path = path.with_suffix(".pt")
    save_checkpoint(
        training_path,
        model,
        torch.optim.AdamW(model.parameters()),
        None,
        0,
        model.cfg,
        TrainConfig(),
    )
    checkpoint = load_training_checkpoint(training_path)
    save_file(
        checkpoint.state,
        str(path),
        metadata=build_export_metadata(
            build_export_config(
                read_v5_model_config(checkpoint.model_config), checkpoint.train_config
            ),
            checkpoint.text_encoder_config,
        ),
    )
    return build_model(load_checkpoint(path))


# --- v4.1 source ---------------------------------------------------------------------
#
# The v4.1 -> v5 initialization tests read a checkpoint in the layout of the released
# v4.1-Small weights. It is written out by hand here: the model code cannot build it.

# Keys of the released file's config_json that describe inference, not the model.
V41_INFERENCE_CONFIG = {"max_text_len": 256, "max_caption_len": 512, "ref_max_seconds": 120.0}


def v41_config(**changes):
    """Model config of a tiny v4.1 checkpoint, with the key set of the released one."""
    repo = tiny_backbone_dir()
    config = {
        "latent_dim": 4,
        "latent_patch_size": 1,
        "model_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "mlp_ratio": 2.875,
        "text_mlp_ratio": 2.6,
        "speaker_mlp_ratio": 2.6,
        "dropout": 0.0,
        "text_vocab_size": len(TINY_VOCAB),
        "text_tokenizer_repo": repo,
        "text_encoder_revision": None,
        "text_add_bos": True,
        "text_encoder_type": "pretrained",
        "pretrained_projector_type": "residual_mlp",
        "pretrained_projector_hidden_ratio": 2.0,
        "pretrained_projector_dropout": 0.0,
        "text_dim": 16,
        "text_layers": 14,
        "text_heads": 10,
        "use_caption_condition": True,
        "use_speaker_condition": True,
        "caption_vocab_size": len(TINY_VOCAB),
        "caption_tokenizer_repo": repo,
        "caption_add_bos": True,
        "caption_dim": 16,
        "caption_layers": None,
        "caption_heads": None,
        "caption_mlp_ratio": None,
        "speaker_dim": 24,
        "speaker_layers": 1,
        "speaker_heads": 2,
        "speaker_patch_size": 4,
        "timestep_embed_dim": 16,
        "adaln_rank": 8,
        "norm_eps": 1e-05,
        "use_duration_predictor": True,
        "duration_aux_dim": 14,
        "duration_hidden_dim": 16,
        "duration_layers": 1,
        "duration_dropout": 0.1,
        "duration_attention_heads": 8,
        "duration_architecture": "token_sum_dual_adarn_zero_no_aux",
        "duration_token_init_frames": 9.0,
        "duration_speaker_fusion": "adarn_zero",
        "duration_caption_fusion": "adarn_zero",
        "duration_caption_pooling": "masked_mean",
    }
    unknown = sorted(set(changes) - set(config))
    if unknown:
        raise KeyError(f"Not a v4.1 config key: {unknown}")
    config.update(changes)
    return config


def v41_layout(config, backbone_config):
    """Name and shape of every tensor of a v4.1 checkpoint with a ModernBERT backbone."""
    dim, heads = config["model_dim"], config["num_heads"]
    text, caption, speaker = config["text_dim"], config["caption_dim"], config["speaker_dim"]
    latent = config["latent_dim"] * config["latent_patch_size"]
    hidden = backbone_config["hidden_size"]
    shapes = {}

    def linear(name, inputs, outputs, bias=False):
        shapes[name + ".weight"] = (outputs, inputs)
        if bias:
            shapes[name + ".bias"] = (outputs,)

    def self_attention(name, size, head_count):
        for projection in ("wq", "wk", "wv", "wo", "gate"):
            linear(f"{name}.{projection}", size, size)
        for norm in ("q_norm", "k_norm"):
            shapes[f"{name}.{norm}.weight"] = (head_count, size // head_count)

    def swiglu(name, size, inner):
        linear(name + ".w1", size, inner)
        linear(name + ".w2", inner, size)
        linear(name + ".w3", size, inner)

    for encoder, output in (("text_encoder", text), ("caption_encoder", caption)):
        inner = round(output * config["pretrained_projector_hidden_ratio"])
        linear(encoder + ".projector", hidden, output, bias=True)
        shapes[encoder + ".residual_norm.weight"] = (hidden,)
        linear(encoder + ".residual_up", hidden, inner, bias=True)
        linear(encoder + ".residual_down", inner, output, bias=True)
    for norm, size in (("text_norm", text), ("caption_norm", caption), ("speaker_norm", speaker)):
        shapes[norm + ".weight"] = (size,)

    # One backbone serves both the text and the single caption.
    backbone = "pretrained_text_backbone.backbone."
    shapes[backbone + "embeddings.tok_embeddings.weight"] = (backbone_config["vocab_size"], hidden)
    shapes[backbone + "embeddings.norm.weight"] = (hidden,)
    shapes[backbone + "final_norm.weight"] = (hidden,)
    for index in range(backbone_config["num_hidden_layers"]):
        layer = f"{backbone}layers.{index}."
        if index:  # The first layer normalizes its input with embeddings.norm.
            shapes[layer + "attn_norm.weight"] = (hidden,)
        linear(layer + "attn.Wqkv", hidden, 3 * hidden)
        linear(layer + "attn.Wo", hidden, hidden)
        shapes[layer + "mlp_norm.weight"] = (hidden,)
        linear(layer + "mlp.Wi", hidden, 2 * backbone_config["intermediate_size"])
        linear(layer + "mlp.Wo", backbone_config["intermediate_size"], hidden)

    linear("speaker_encoder.in_proj", latent * config["speaker_patch_size"], speaker, bias=True)
    for index in range(config["speaker_layers"]):
        block = f"speaker_encoder.blocks.{index}."
        shapes[block + "attention_norm.weight"] = (speaker,)
        self_attention(block + "attention", speaker, config["speaker_heads"])
        shapes[block + "mlp_norm.weight"] = (speaker,)
        swiglu(block + "mlp", speaker, int(speaker * config["speaker_mlp_ratio"]))

    linear("cond_module.0", config["timestep_embed_dim"], dim)
    linear("cond_module.2", dim, dim)
    linear("cond_module.4", dim, 3 * dim)
    linear("in_proj", latent, dim, bias=True)
    rank = max(1, min(config["adaln_rank"], dim))
    for index in range(config["num_layers"]):
        block = f"blocks.{index}."
        self_attention(block + "attention", dim, heads)
        for projection in ("wk", "wv"):
            linear(f"{block}attention.{projection}_text", text, dim)
            linear(f"{block}attention.{projection}_speaker", speaker, dim)
            linear(f"{block}attention.{projection}_caption", caption, dim)
        swiglu(block + "mlp", dim, int(dim * config["mlp_ratio"]))
        for adaln in ("attention_adaln", "mlp_adaln"):
            for part in ("shift", "scale", "gate"):
                linear(f"{block}{adaln}.{part}_down", dim, rank)
                linear(f"{block}{adaln}.{part}_up", rank, dim, bias=True)
    shapes["out_norm.weight"] = (dim,)
    linear("out_proj", dim, latent, bias=True)

    # token_sum_dual_adarn_zero_no_aux: 8 tensors per layer and 7 others (31 in v4.1-Small).
    duration = config["duration_hidden_dim"]
    shapes["duration_predictor.null_speaker"] = (speaker,)
    shapes["duration_predictor.null_caption"] = (caption,)
    linear("duration_predictor.token_input_proj", text, duration, bias=True)
    for index in range(config["duration_layers"]):
        block = f"duration_predictor.token_blocks.{index}."
        shapes[block + "norm.weight"] = (duration,)
        swiglu(block + "mlp", duration, duration)
        linear(block + "modulation", speaker, 3 * duration, bias=True)
        linear(block + "caption_modulation", caption, 3 * duration, bias=True)
    shapes["duration_predictor.token_out_norm.weight"] = (duration,)
    linear("duration_predictor.token_out_proj", duration, 1, bias=True)
    return shapes


def v41_source(seed=0, **config_changes):
    """(state_dict, model_config) of a tiny v4.1 checkpoint with seeded random weights."""
    config = v41_config(**config_changes)
    backbone_config = tiny_backbone_config(config["text_vocab_size"]).to_dict()
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, shape in v41_layout(config, backbone_config).items():
        value = torch.randn(shape, generator=generator) * 0.05
        state[name] = value + 1.0 if name.endswith("norm.weight") else value
    return state, config


def save_v41_checkpoint(path, seed=0, **config_changes):
    """Write the tiny v4.1 source as safetensors with the metadata of the released file."""
    state, config = v41_source(seed, **config_changes)
    backbone_config = tiny_backbone_config(config["text_vocab_size"]).to_dict()
    save_file(
        state,
        str(path),
        metadata={
            "config_json": json.dumps({**config, **V41_INFERENCE_CONFIG}),
            "text_encoder_config_json": json.dumps(backbone_config),
        },
    )
    return state, config


def v41_target(config):
    """A v5 model allocated like train.py does for --init-checkpoint <v4.1 weights>.

    The backbones hold no pretrained weights (their tensors are uninitialized) until
    the checkpoint is copied in.
    """
    return TextToLatentRFDiT(
        config,
        pretrained_backbone_config=tiny_backbone_config(config.text_vocab_size).to_dict(),
        load_pretrained_backbone_weights=False,
    )
