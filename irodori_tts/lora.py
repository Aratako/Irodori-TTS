"""LoRA fine-tuning through PEFT: target module presets, wrapping a model for training,
and loading a saved adapter directory for inference or merging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .config import TrainConfig
from .model import TextToLatentRFDiT

LORA_TRAIN_CONFIG_FIELDS = (
    "lora_enabled",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_bias",
    "lora_target_modules",
    "lora_modules_to_save",
)

# Which biases are trained beside the LoRA weights. PEFT's "lora_only" is not offered: the
# adapter it saves leaves out the biases it trained.
LORA_BIAS_MODES = ("none", "all")

LORA_ADAPTER_CONFIG_NAME = "adapter_config.json"
LORA_ADAPTER_STATE_NAMES = ("adapter_model.safetensors", "adapter_model.bin")
LORA_TRAINER_STATE_NAME = "trainer_state.pt"
LORA_METADATA_NAME = "irodori_lora_metadata.json"

# Explicit pretrained-backbone support for the published model families. Keep these
# architecture-specific rather than guessing attention/MLP layers from arbitrary HF models.
_MODERNBERT_BACKBONE_ATTN_TARGET = (
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.attn\.(Wqkv|Wo)"
)
_MODERNBERT_BACKBONE_MLP_TARGET = (
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.mlp\.(Wi|Wo)"
)
_T5GEMMA2_BACKBONE_ATTN_TARGET = (
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.self_attn\."
    r"(q_proj|k_proj|v_proj|o_proj)"
)
_T5GEMMA2_BACKBONE_MLP_TARGET = (
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.mlp\."
    r"(gate_proj|up_proj|down_proj)"
)
_PRETRAINED_BACKBONE_ATTN_TARGET = (
    rf"({_MODERNBERT_BACKBONE_ATTN_TARGET}|{_T5GEMMA2_BACKBONE_ATTN_TARGET})"
)
_PRETRAINED_BACKBONE_ATTN_MLP_TARGET = (
    rf"({_PRETRAINED_BACKBONE_ATTN_TARGET}"
    rf"|{_MODERNBERT_BACKBONE_MLP_TARGET}|{_T5GEMMA2_BACKBONE_MLP_TARGET})"
)

# Building blocks of the presets, as regular expressions over module names. Every preset
# is matched against the full module name, so a renamed module drops out of it:
# tests/test_lora.py pins the matched set of each preset.
_ENCODER_ATTN = r"attention\.(wq|wk|wv|wo|gate)"
_ENCODER_BLOCK = rf"({_ENCODER_ATTN}|mlp\.(w1|w2|w3))"
# Self-attention of a diffusion block plus the key/value projections of each condition:
# text, reference latent (speaker), voice caption, style caption and prefix latent.
_CONDITION_KV = r"wk_text|wv_text|wk_speaker|wv_speaker|w[kv]_(?:voice|style)|wk_latent|wv_latent"
_DIFFUSION_ATTN = rf"attention\.(wq|wk|wv|wo|{_CONDITION_KV}|gate)"
_DIFFUSION_MLP = r"mlp\.(w1|w2|w3)"
_ADALN_PROJECTIONS = r"(shift_down|scale_down|gate_down|shift_up|scale_up|gate_up)"
_DIFFUSION_ADALN = rf"attention_adaln\.{_ADALN_PROJECTIONS}|mlp_adaln\.{_ADALN_PROJECTIONS}"
# Timestep embedding; a MeanFlow model has a second one for the interval length.
_TIMESTEP_MODULES = r"(?:delta_)?cond_module\.(0|2|4)"
# Projectors from a pretrained backbone to the text, voice (caption) and style conditions.
_CONDITION_PROJECTORS = r"(?:text|caption|style)_encoder\.(projector|residual_up|residual_down)"

# The Duration Predictor is in no preset: `lora_modules_to_save` trains it in full.
LORA_TARGET_PRESETS: dict[str, str] = {
    # Reference (speaker) encoder.
    "speaker_attn_mlp": (
        r"^(speaker_encoder\.in_proj"
        r"|speaker_encoder\.blocks\.\d+\."
        r"(attention\.(wq|wk|wv|wo|gate)|mlp\.(w1|w2|w3)))$"
    ),
    # Every attention projection of the diffusion blocks.
    "diffusion_attn": rf"^blocks\.\d+\.{_DIFFUSION_ATTN}$",
    "diffusion_attn_mlp": rf"^blocks\.\d+\.({_DIFFUSION_ATTN}|{_DIFFUSION_MLP})$",
    # Text and caption backbones.
    "pretrained_backbone_attn": rf"^{_PRETRAINED_BACKBONE_ATTN_TARGET}$",
    "pretrained_backbone_attn_mlp": rf"^{_PRETRAINED_BACKBONE_ATTN_MLP_TARGET}$",
    # Attention of the diffusion blocks, both latent encoders and both backbones.
    "all_attn": (
        rf"^((?:speaker|prefix)_encoder\.blocks\.\d+\.{_ENCODER_ATTN}"
        rf"|blocks\.\d+\.{_DIFFUSION_ATTN}"
        rf"|{_PRETRAINED_BACKBONE_ATTN_TARGET})$"
    ),
    # The diffusion transformer: timestep embedding, input/output projections and blocks.
    "diffusion_full": (
        rf"^({_TIMESTEP_MODULES}"
        r"|in_proj"
        r"|out_proj"
        rf"|blocks\.\d+\.({_DIFFUSION_ATTN}|{_DIFFUSION_MLP}|{_DIFFUSION_ADALN}))$"
    ),
    "adaln": rf"^blocks\.\d+\.({_DIFFUSION_ADALN})$",
    # Where the conditions enter: timestep embedding, input projections of the latent
    # encoders, backbone projectors and the per-condition key/value projections.
    "conditioning": (
        rf"^({_TIMESTEP_MODULES}"
        r"|(?:speaker|prefix)_encoder\.in_proj"
        rf"|{_CONDITION_PROJECTORS}"
        rf"|blocks\.\d+\.attention\.({_CONDITION_KV}))$"
    ),
    "all_attn_mlp": (
        r"^((?:speaker|prefix)_encoder\.in_proj"
        rf"|(?:speaker|prefix)_encoder\.blocks\.\d+\.{_ENCODER_BLOCK}"
        rf"|blocks\.\d+\.({_DIFFUSION_ATTN}|{_DIFFUSION_MLP})"
        rf"|{_PRETRAINED_BACKBONE_ATTN_MLP_TARGET})$"
    ),
    # Every Linear layer outside the Duration Predictor.
    "all_linear": (
        rf"^({_TIMESTEP_MODULES}"
        r"|in_proj"
        r"|out_proj"
        r"|(?:speaker|prefix)_encoder\.in_proj"
        rf"|(?:speaker|prefix)_encoder\.blocks\.\d+\.{_ENCODER_BLOCK}"
        rf"|{_CONDITION_PROJECTORS}"
        rf"|blocks\.\d+\.({_DIFFUSION_ATTN}|{_DIFFUSION_MLP}|{_DIFFUSION_ADALN})"
        rf"|{_PRETRAINED_BACKBONE_ATTN_MLP_TARGET})$"
    ),
}


def _require_peft():
    try:
        from peft import LoraConfig, PeftModel, get_peft_model
    except ImportError as exc:
        raise RuntimeError(
            "LoRA fine-tuning requires `peft`. Install with `pip install peft` or `uv sync`."
        ) from exc
    return LoraConfig, PeftModel, get_peft_model


def _lookup_config_value(raw: TrainConfig | Mapping[str, Any] | None, field: str) -> Any:
    if raw is None:
        return getattr(TrainConfig(), field)
    if isinstance(raw, TrainConfig):
        return getattr(raw, field)
    if isinstance(raw, Mapping):
        if field in raw:
            return raw[field]
        return getattr(TrainConfig(), field)
    raise TypeError(f"Unsupported LoRA config source: {type(raw)!r}")


def train_config_uses_lora(raw: TrainConfig | Mapping[str, Any] | None) -> bool:
    return bool(_lookup_config_value(raw, "lora_enabled"))


def checkpoint_state_uses_lora(model_state: Mapping[str, torch.Tensor]) -> bool:
    """Whether a state dict was taken from a PEFT-wrapped model (adapter weights or the
    wrapper's key prefix) and so cannot be loaded into a plain model."""
    return any(key.startswith("base_model.model.") or ".lora_" in key for key in model_state)


def resolve_lora_target_modules(spec: str | Sequence[str] | None) -> str | list[str]:
    if spec is None:
        spec = TrainConfig().lora_target_modules

    if isinstance(spec, str):
        value = spec.strip()
        if not value:
            raise ValueError("lora_target_modules must not be empty.")
        preset = LORA_TARGET_PRESETS.get(value)
        if preset is not None:
            return preset
        if "," in value:
            modules = [chunk.strip() for chunk in value.split(",") if chunk.strip()]
            if not modules:
                raise ValueError(f"Invalid LoRA target_modules list: {spec!r}")
            return modules
        return value

    modules = [str(item).strip() for item in spec if str(item).strip()]
    if not modules:
        raise ValueError("LoRA target_modules sequence must not be empty.")
    return modules


def resolve_lora_modules_to_save(
    spec: str | Sequence[str] | None,
    *,
    use_duration_predictor: bool,
) -> list[str] | None:
    if spec is None:
        return None

    if isinstance(spec, str):
        value = spec.strip()
        if not value or value.lower() == "none":
            return None
        if value.lower() == "auto":
            if use_duration_predictor:
                return ["duration_predictor"]
            return None
        modules = [chunk.strip() for chunk in value.split(",") if chunk.strip()]
    else:
        modules = [str(item).strip() for item in spec if str(item).strip()]

    if not modules:
        return None
    return modules


def build_lora_config_kwargs(
    raw: TrainConfig | Mapping[str, Any],
    *,
    use_duration_predictor: bool = False,
) -> dict[str, Any]:
    bias = str(_lookup_config_value(raw, "lora_bias")).strip().lower()
    if bias not in LORA_BIAS_MODES:
        raise ValueError(
            f"Unsupported lora_bias={bias!r}. Expected one of: {', '.join(LORA_BIAS_MODES)}."
        )

    kwargs = {
        "r": int(_lookup_config_value(raw, "lora_r")),
        "lora_alpha": int(_lookup_config_value(raw, "lora_alpha")),
        "lora_dropout": float(_lookup_config_value(raw, "lora_dropout")),
        "bias": bias,
        "target_modules": resolve_lora_target_modules(
            _lookup_config_value(raw, "lora_target_modules")
        ),
    }
    modules_to_save = resolve_lora_modules_to_save(
        _lookup_config_value(raw, "lora_modules_to_save"),
        use_duration_predictor=use_duration_predictor,
    )
    if modules_to_save is not None:
        kwargs["modules_to_save"] = modules_to_save
    return kwargs


def apply_lora(
    model: TextToLatentRFDiT,
    raw: TrainConfig | Mapping[str, Any],
) -> torch.nn.Module:
    if not train_config_uses_lora(raw):
        return model

    lora_config_cls, _, get_peft_model = _require_peft()
    peft_model = get_peft_model(
        model,
        lora_config_cls(
            task_type=None,
            inference_mode=False,
            **build_lora_config_kwargs(
                raw,
                use_duration_predictor=bool(model.cfg.use_duration_predictor),
            ),
        ),
    )
    return peft_model


def is_lora_adapter_dir(path: str | Path) -> bool:
    """Whether ``path`` is a directory with a PEFT adapter config and adapter weights."""
    candidate = Path(path)
    if not candidate.is_dir():
        return False
    if not (candidate / LORA_ADAPTER_CONFIG_NAME).is_file():
        return False
    return any((candidate / name).is_file() for name in LORA_ADAPTER_STATE_NAMES)


def load_lora_adapter(
    model: TextToLatentRFDiT,
    adapter_path: str | Path,
    *,
    is_trainable: bool,
    adapter_name: str = "default",
    torch_device: str | None = None,
) -> torch.nn.Module:
    """Load the adapter directory ``adapter_path`` into ``model`` and make it the active
    adapter; returns the PEFT model.

    A plain model is wrapped. A model that is already wrapped gains the adapter under
    ``adapter_name`` unless it has one of that name, and switches to it.
    """
    _, peft_model_cls, _ = _require_peft()
    if isinstance(model, peft_model_cls):
        if adapter_name not in model.peft_config:
            model.load_adapter(
                str(adapter_path),
                adapter_name=adapter_name,
                is_trainable=is_trainable,
                torch_device=torch_device,
            )
        model.set_adapter(adapter_name)
        return model
    return peft_model_cls.from_pretrained(
        model,
        str(adapter_path),
        adapter_name=adapter_name,
        is_trainable=is_trainable,
        torch_device=torch_device,
    )


@torch.no_grad()
def apply_lora_in_place(model, name: str, originals: dict[torch.Tensor, torch.Tensor]) -> None:
    """Put a standard PEFT adapter into the storage already read by CUDA graphs."""
    from peft.tuners.lora import LoraLayer
    from peft.utils.other import ModulesToSaveWrapper

    for layer in model.modules():
        if isinstance(layer, LoraLayer) and (
            name in layer.lora_A or name in layer.lora_embedding_A
        ):
            weight = layer.get_base_layer().weight
            originals[weight] = weight.detach().clone()
            weight.add_(layer.get_delta_weight(name))
        elif isinstance(layer, ModulesToSaveWrapper) and name in layer.modules_to_save:
            # The default v5 adapter also saves a fully trained Duration Predictor.
            original = layer.original_module
            for weight in original.state_dict(keep_vars=True).values():
                originals[weight] = weight.detach().clone()
            original.load_state_dict(layer.modules_to_save[name].state_dict())


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    trainable = sum(int(param.numel()) for param in model.parameters() if param.requires_grad)
    total = sum(int(param.numel()) for param in model.parameters())
    return trainable, total
