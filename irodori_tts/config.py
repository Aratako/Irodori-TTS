import json
import types
import typing
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from .guidance import CfgGuidance

# Scoped style tags of the v5 text vocabulary, appended after the backbone vocabulary in this order.
V5_TEXT_SPECIAL_TOKENS = (
    "<whisper>",
    "</whisper>",
    "<emphasis>",
    "</emphasis>",
    "<soft>",
    "</soft>",
    "<fast>",
    "</fast>",
    "<slow>",
    "</slow>",
    "<stress>",
    "</stress>",
    "<forceful>",
    "</forceful>",
)


@dataclass
class ModelConfig:
    # Encoder of the audio preceding the generated block.
    prefix_dim: int = 768
    prefix_layers: int = 8
    prefix_heads: int = 12
    prefix_mlp_ratio: float = 2.6
    prefix_patch_size: int = 4
    flow_parameterization: str = "rf_velocity"
    latent_dim: int = 32
    model_dim: int = 1280
    num_layers: int = 12
    num_heads: int = 20
    mlp_ratio: float = 2.875
    speaker_mlp_ratio: float = 2.6
    dropout: float = 0.0
    text_vocab_size: int = 102400
    # Base vocabulary stays unchanged; these tokens are appended in this order.
    text_special_tokens: list[str] = field(default_factory=lambda: list(V5_TEXT_SPECIAL_TOKENS))
    # Pretrained backbone of the text encoder and (as an independent copy) the caption encoder.
    text_tokenizer_repo: str = "sbintuitions/modernbert-ja-310m"
    text_encoder_revision: str | None = "77675fc96a7e445e982e2ba90246b816efc74ec6"
    text_add_bos: bool = True
    pretrained_projector_hidden_ratio: float = 2.0
    pretrained_projector_dropout: float = 0.0
    text_dim: int = 512
    # Width of the voice and style caption conditions.
    caption_dim: int = 512
    speaker_dim: int = 768
    speaker_layers: int = 8
    speaker_heads: int = 12
    speaker_patch_size: int = 4
    timestep_embed_dim: int = 512
    adaln_rank: int = 192
    norm_eps: float = 1e-5
    use_duration_predictor: bool = False
    duration_hidden_dim: int = 1024
    duration_layers: int = 3
    duration_dropout: float = 0.1
    # Initial frames of a plain text token and of a [...] unit (see irodori_tts/duration_units.py).
    duration_token_init_frames: float = 8.2
    duration_bracket_init_frames: float = 13.0

    @property
    def text_special_tokens_resolved(self) -> tuple[str, ...]:
        tokens = self.text_special_tokens
        if not isinstance(tokens, (list, tuple)) or any(
            not isinstance(t, str) or not t for t in tokens
        ):
            raise ValueError("text_special_tokens must be a list of nonempty strings")
        if len(set(tokens)) != len(tokens):
            raise ValueError("text_special_tokens must not contain duplicates")
        return tuple(tokens)

    @property
    def text_vocab_size_resolved(self) -> int:
        return self.text_vocab_size + len(self.text_special_tokens_resolved)


@dataclass
class SamplingConfig:
    # Longest clip, and therefore the longest target generated in one pass.
    max_clip_frames: int = 1500
    max_prefix_frames: int = 1500
    min_frames: int = 25
    full_probability: float = 0.9
    start_probability: float = 0.1
    target_max_probability: float = 0.5
    prefix_max_probability: float = 0.5

    def __post_init__(self):
        if not 0 < self.min_frames <= self.max_clip_frames:
            raise ValueError("Require 0 < min_frames <= max_clip_frames")
        if self.max_prefix_frames < self.min_frames:
            raise ValueError("max_prefix_frames must be >= min_frames")
        for key in (
            "full_probability",
            "start_probability",
            "target_max_probability",
            "prefix_max_probability",
        ):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")


@dataclass
class TrainConfig:
    # Training window policy; set in the top-level `sampling` section of the YAML.
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    manifest_path: str = ""
    output_dir: str = "outputs/irodori_tts"
    batch_size: int = 8
    num_workers: int = 2
    dataloader_persistent_workers: bool = False
    dataloader_prefetch_factor: int = 2
    dataloader_cuda_prefetch: bool = False
    length_bucket_enabled: bool = False
    length_bucket_window_batches: int = 64
    allow_tf32: bool = False
    compile_model: bool = False
    gradient_checkpointing: bool = False
    # Keep activations (skip checkpointing) for one out of every N diffusion
    # blocks to trade memory for less recompute in backward. 0 disables the
    # skipping (every block is checkpointed); each kept block costs roughly
    # one block's activations of extra memory.
    gradient_checkpointing_store_every: int = 0
    train_mode: str = "rf"
    learning_rate: float = 1e-4
    pretrained_text_encoder_learning_rate: float = 1e-5
    pretrained_text_encoder_optimizer: str = "adamw"
    weight_decay: float = 0.01
    optimizer: str = "muon"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    muon_momentum: float = 0.95
    muon_adjust_lr_fn: str = "match_rms_adamw"
    # "none" keeps the learning rate constant; "cosine" and "wsd" decay it towards
    # min_lr_scale at max_steps and have to be asked for.
    lr_scheduler: str = "none"
    warmup_steps: int = 0
    stable_steps: int = 0
    min_lr_scale: float = 0.01
    max_steps: int = 200000
    log_every: int = 100
    save_every: int = 1000
    checkpoint_best_n: int = 0
    valid_ratio: float = 0.0
    valid_every: int = 0
    progress: bool = True
    progress_all_ranks: bool = False
    precision: str = "bf16"
    grad_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    max_text_len: int = 1024
    max_voice_len: int = 256
    max_style_len: int = 256
    voice_probability_with_reference: float = 0.25
    voice_condition_dropout: float = 0.1
    style_condition_dropout: float = 0.1
    # Style dropout for rows whose text still holds a scoped tag (<whisper> ...). The
    # style caption usually restates those tags, so a higher rate here makes the tag
    # the only carrier of that information more often. None: style_condition_dropout.
    style_condition_dropout_tagged: float | None = None
    # Initial value of text control tokens appended to a pretrained vocabulary:
    # {"<whisper>": ["▁whisper"], "</whisper>": ["</", "▁whisper"]} averages the
    # copied embedding rows of the listed vocabulary tokens. Tokens without an
    # entry start at the mean of all copied rows.
    special_token_init: dict[str, list[str]] | None = None
    # Extra reads of long clips per epoch: [[750, 2], [1500, 4]] reads clips longer
    # than 750 frames twice and clips longer than 1500 frames four times. Each read
    # draws its own window, reference, captions and dropout.
    length_repeat: list[list[int]] | None = None
    meanflow_cfg_voice_scale: float = 3.0
    meanflow_cfg_style_scale: float = 5.0
    # Teacher guidance intervals of the weak conditions (t=1 is noise), as in RF
    # inference: no voice, style or tag guidance below these t.
    meanflow_cfg_min_t_voice: float = 0.7
    meanflow_cfg_min_t_style: float = 0.7
    meanflow_cfg_min_t_tag: float = 0.7
    text_condition_dropout: float = 0.1
    tag_dropout: float = 0.1
    speaker_condition_dropout: float = 0.1
    speaker_inversion_enabled: bool = False
    speaker_inversion_tokens: int = 16
    speaker_inversion_init_std: float = 0.02
    speaker_inversion_init_embedding: str | None = None
    ref_min_seconds: float = 1.0
    ref_max_seconds: float = 120.0
    duration_loss_weight: float = 1.0
    duration_speaker_dropout: float = 0.1
    duration_voice_dropout: float = 0.1
    duration_style_dropout: float = 0.1
    duration_huber_delta: float = 0.1
    timestep_logit_mean: float = 0.0
    timestep_logit_std: float = 1.0
    timestep_min: float = 0.001
    timestep_max: float = 0.999
    teacher_checkpoint: str | None = None
    teacher_steps: int = 40
    meanflow_anchor_prob: float = 0.5
    meanflow_time_logit_mean: float = 0.4
    meanflow_time_logit_std: float = 1.0
    meanflow_adaptive_weight_power: float = 0.5
    meanflow_adaptive_weight_eps: float = 0.001
    meanflow_cfg_text_scale: float = 3.0
    meanflow_cfg_tag_scale: float = 5.0
    meanflow_cfg_speaker_scale: float = 5.0
    meanflow_cfg_min_t: float = 0.5
    meanflow_cfg_max_t: float = 1.0
    # Number of non-anchor samples rolled out together on the teacher. A
    # positive value bounds the reusable FP32 context-KV cache per chunk.
    meanflow_teacher_chunk_size: int = 8
    # Number of active condition-drop branches combined into one teacher call.
    meanflow_teacher_branch_batch_size: int = 1
    # Fuse the conditional base prediction into the first packed drop-branch
    # call. This removes one teacher forward per Euler step at the cost of one
    # additional chunk's worth of transient branch workspace.
    meanflow_teacher_fuse_base_branch: bool = False
    # Compile only the frozen teacher DiT callable. This is opt-in because
    # active-sample packing produces dynamic batch sizes.
    meanflow_compile_teacher: bool = False
    # Pair student cuda:local_rank with teacher cuda:(local_rank + offset).
    # Launch only the student ranks (offset=2 for 2+2 GPUs, 4 for 4+4 GPUs).
    meanflow_teacher_device_offset: int = 0
    wandb_enabled: bool = False
    wandb_project: str | None = "Irodori-TTS"
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    wandb_mode: str = "online"
    # DDP find_unused_parameters. Without it, DDP raises an error in the step after one in
    # which some trainable parameter took no part in the loss on some rank. With it, DDP
    # walks the autograd graph once more per step. On by default because that is the safe
    # side; turn it off when every trainable parameter gets a gradient in every step.
    ddp_find_unused_parameters: bool = True
    lora_enabled: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_bias: str = "none"
    # A preset name, a regex or a comma-separated list of module name suffixes; or a list
    # of module name suffixes.
    lora_target_modules: str | list[str] = "diffusion_attn"
    # Modules trained in full and saved with the adapter: a comma-separated string or a
    # list of names, "auto" (the Duration Predictor, if the model has one), or null.
    lora_modules_to_save: str | list[str] | None = "auto"
    seed: int = 0

    @property
    def meanflow_needs_untagged_text(self) -> bool:
        """The teacher needs tag-dropped transcripts (separate tag scale or interval)."""
        return self.meanflow_guidance.needs_tag_branch

    @property
    def meanflow_guidance(self) -> CfgGuidance:
        """The teacher guidance that MeanFlow distillation bakes into the student."""
        return CfgGuidance(
            scale_text=self.meanflow_cfg_text_scale,
            scale_speaker=self.meanflow_cfg_speaker_scale,
            scale_voice=self.meanflow_cfg_voice_scale,
            scale_style=self.meanflow_cfg_style_scale,
            scale_tag=self.meanflow_cfg_tag_scale,
            min_t=self.meanflow_cfg_min_t,
            max_t=self.meanflow_cfg_max_t,
            min_t_voice=self.meanflow_cfg_min_t_voice,
            min_t_style=self.meanflow_cfg_min_t_style,
            min_t_tag=self.meanflow_cfg_min_t_tag,
        )


def save_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def dump_configs(path: str | Path, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
    """Write the configs in the layout `train.py --config` reads."""
    train = asdict(train_cfg)
    sampling = train.pop("sampling")
    save_json(path, {"model": asdict(model_cfg), "train": train, "sampling": sampling})


def load_config_yaml(path: str | Path) -> dict[str, Any]:
    """
    Load a training config: YAML, or the config.json a run writes. Returns {} for an empty
    document.
    """
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required for --config support. Install with `pip install pyyaml`."
        ) from exc

    text = Path(path).read_text(encoding="utf-8")
    # JSON is read as JSON: YAML 1.1 takes numbers such as 1e-05 for strings.
    payload = json.loads(text) if Path(path).suffix.lower() == ".json" else yaml.safe_load(text)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return payload


_TYPE_DESCRIPTIONS = {
    float: "a number",
    int: "an integer",
    bool: "true or false",
    str: "a string",
    list: "a list",
    dict: "a mapping",
    type(None): "null",
}


def _accepted_types(annotation: object) -> tuple[type, ...]:
    """The plain types a config value of this field annotation may have; () if unchecked."""
    if isinstance(annotation, types.UnionType):
        members = [_accepted_types(member) for member in typing.get_args(annotation)]
        return () if () in members else tuple(t for member in members for t in member)
    annotation = typing.get_origin(annotation) or annotation
    return (annotation,) if annotation in _TYPE_DESCRIPTIONS else ()


def _has_type(value: object, expected: type) -> bool:
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, expected)


def check_config_value_types(target: type, values: dict[str, Any], section: str) -> None:
    """Reject values whose type does not fit the dataclass field, e.g. YAML `null` or a
    string for a number, before they fail somewhere less obvious."""
    for f in fields(target):
        accepted = _accepted_types(f.type)
        if f.name not in values or not accepted:
            continue
        value = values[f.name]
        if not any(_has_type(value, expected) for expected in accepted):
            expected = " or ".join(_TYPE_DESCRIPTIONS[t] for t in accepted)
            raise ValueError(f"Config key '{section}.{f.name}' must be {expected}, got {value!r}.")


def merge_dataclass_overrides[T](base: T, overrides: dict[str, Any] | None, section: str) -> T:
    """
    Merge mapping overrides into a dataclass instance, validating keys and value types.
    """
    if overrides is None:
        return base
    if not isinstance(overrides, dict):
        raise ValueError(f"Config section '{section}' must be a mapping.")

    allowed = {f.name for f in fields(base)}
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in '{section}' config: {unknown}")
    check_config_value_types(type(base), overrides, section)

    return replace(base, **overrides)
