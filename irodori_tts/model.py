"""The Irodori-TTS model: a diffusion Transformer that predicts flow velocities over codec
latents, conditioned on a transcript, a speaker reference, voice and style captions and the
audio that precedes the target, with an optional Duration Predictor.

Latents are sequences of frames, (B, S, latent_dim), ``codec.FRAMES_PER_SECOND`` frames per
second. Flow time runs from 1 (noise) to 0 (data).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .conditions import CONDITION_NAMES, Conditions
from .config import ModelConfig
from .duration_predictor import DurationPredictor
from .duration_units import scope_token_pairs
from .encoders import LatentEncoder, PretrainedConditionProjector, PretrainedTextBackbone
from .layers import (
    LowRankAdaLN,
    RMSNorm,
    SwiGLU,
    get_timestep_embedding,
    half_rotary,
    masked_mean,
    patch_sequence_with_mask,
)
from .speaker_inversion import SpeakerInversionEmbedding

# Projected keys and values of the condition contexts, one tuple per diffusion block
# (see JointAttention.project_context).
ContextKV = list[tuple[torch.Tensor, ...]]


class JointAttention(nn.Module):
    """Joint attention over the target latents and the text, speaker, voice, style and
    preceding-audio contexts, each with its own key/value projections.

    Target frames and preceding-audio patches share one position axis in frames (rotary,
    on half of the heads); the other contexts carry no position.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        dim, heads = cfg.model_dim, cfg.num_heads
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        if (dim // heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wk_text = nn.Linear(cfg.text_dim, dim, bias=False)
        self.wv_text = nn.Linear(cfg.text_dim, dim, bias=False)
        self.wk_speaker = nn.Linear(cfg.speaker_dim, dim, bias=False)
        self.wv_speaker = nn.Linear(cfg.speaker_dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        self.q_norm = RMSNorm((self.heads, self.head_dim), eps=cfg.norm_eps)
        self.k_norm = RMSNorm((self.heads, self.head_dim), eps=cfg.norm_eps)

        self.wk_voice = nn.Linear(cfg.caption_dim, dim, bias=False)
        self.wv_voice = nn.Linear(cfg.caption_dim, dim, bias=False)
        self.wk_style = copy.deepcopy(self.wk_voice)
        self.wv_style = copy.deepcopy(self.wv_voice)
        # wk_latent / wv_latent project the preceding audio (the prefix).
        self.wk_latent = nn.Linear(cfg.prefix_dim, dim, bias=False)
        self.wv_latent = nn.Linear(cfg.prefix_dim, dim, bias=False)

    def project_context(self, conditions: Conditions) -> tuple[torch.Tensor, ...]:
        """Projected keys/values of every context, in the order (text, speaker, voice,
        style, preceding audio). Samplers rely on entries 2 and 3 being the speaker's.

        They depend on the condition states only, not on the masks or the noisy latents,
        so a sampler can compute them once and reuse them at every step."""
        head_shape = (self.heads, self.head_dim)
        projected = []
        for name in CONDITION_NAMES:
            state = getattr(conditions, name)
            wk, wv = getattr(self, "wk_" + name), getattr(self, "wv_" + name)
            projected.append(self.k_norm(wk(state).unflatten(-1, head_shape)))
            projected.append(wv(state).unflatten(-1, head_shape))
        k = self.k_norm(self.wk_latent(conditions.prefix).unflatten(-1, head_shape))
        v = self.wv_latent(conditions.prefix).unflatten(-1, head_shape)
        return (*projected, half_rotary(k, conditions.prefix_positions), v)

    def forward(
        self,
        x: torch.Tensor,
        conditions: Conditions,
        mask: torch.Tensor,
        context_kv: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """``x`` (B, S, dim) are the target frames and ``mask`` (B, S) their validity;
        ``context_kv`` is ``project_context(conditions)`` when the caller has it."""
        b, n, d = x.shape
        positions = conditions.target_start[:, None] + torch.arange(n, device=x.device)[None]
        q = half_rotary(self.q_norm(self.wq(x).reshape(b, n, self.heads, self.head_dim)), positions)
        k = half_rotary(self.k_norm(self.wk(x).reshape(b, n, self.heads, self.head_dim)), positions)
        v = self.wv(x).reshape(b, n, self.heads, self.head_dim)
        if context_kv is None:
            context_kv = self.project_context(conditions)
        keys, values = [k], [v]
        for i in range(0, len(context_kv), 2):
            keys.append(context_kv[i])
            values.append(context_kv[i + 1])
        # Independent condition dropout leaves arbitrary holes in the key mask.
        allowed = torch.cat(
            (
                mask,
                conditions.text_mask,
                conditions.speaker_mask,
                conditions.voice_mask,
                conditions.style_mask,
                conditions.prefix_mask,
            ),
            1,
        )[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            torch.cat(keys, 1).transpose(1, 2),
            torch.cat(values, 1).transpose(1, 2),
            attn_mask=allowed,
        )
        y = y.transpose(1, 2).reshape(b, n, d) * torch.sigmoid(self.gate(x))
        return self.wo(y)


class DiffusionBlock(nn.Module):
    """Joint attention and SwiGLU MLP, each normalized and gated by the timestep embedding
    (``cond_embed``, see :class:`~irodori_tts.layers.LowRankAdaLN`)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attention = JointAttention(cfg)
        self.mlp = SwiGLU(cfg.model_dim, int(cfg.model_dim * cfg.mlp_ratio))
        adaln_rank = max(1, min(int(cfg.adaln_rank), int(cfg.model_dim)))
        self.attention_adaln = LowRankAdaLN(
            model_dim=cfg.model_dim,
            rank=adaln_rank,
            eps=cfg.norm_eps,
        )
        self.mlp_adaln = LowRankAdaLN(
            model_dim=cfg.model_dim,
            rank=adaln_rank,
            eps=cfg.norm_eps,
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cond_embed: torch.Tensor,
        conditions: Conditions,
        self_mask: torch.Tensor,
        context_kv: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        h, attention_gate = self.attention_adaln(x, cond_embed)
        attention = self.attention(h, conditions, self_mask, context_kv)
        x = x + self.dropout(attention_gate * attention)

        h, mlp_gate = self.mlp_adaln(x, cond_embed)
        x = x + self.dropout(mlp_gate * self.mlp(h))
        return x


def _timestep_mlp(cfg: ModelConfig) -> nn.Sequential:
    """Maps a timestep embedding to the (shift, scale, gate) condition of the blocks."""
    return nn.Sequential(
        nn.Linear(cfg.timestep_embed_dim, cfg.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(cfg.model_dim, cfg.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(cfg.model_dim, cfg.model_dim * 3, bias=False),
    )


def _prepend_masked_mean_token(
    state: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepend one global summary token computed as masked mean over time."""
    mask_f = mask.unsqueeze(-1).to(dtype=state.dtype)
    denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_token = (state * mask_f).sum(dim=1, keepdim=True) / denom
    has_any = mask.any(dim=1, keepdim=True)
    state = torch.cat([mean_token, state], dim=1)
    mask = torch.cat([has_any, mask], dim=1)
    return state, mask


def _expand_speaker_condition_batch(
    state: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    batch_size: int,
    speaker_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bring given speaker states (S, D) or (1 or B, S, D), and their optional mask, to
    batch size B. Without a mask every token is valid."""
    if state.ndim == 2:
        state = state.unsqueeze(0)
    if state.ndim != 3:
        raise ValueError(
            f"speaker_state must have shape (B,S,D) or (S,D), got {tuple(state.shape)}"
        )
    if int(state.shape[-1]) != int(speaker_dim):
        raise ValueError(
            f"speaker_state last dim must be {int(speaker_dim)}, got {int(state.shape[-1])}"
        )
    if state.shape[0] == 1 and batch_size != 1:
        state = state.expand(batch_size, -1, -1)
    elif int(state.shape[0]) != int(batch_size):
        raise ValueError(
            f"speaker_state batch mismatch: expected {int(batch_size)}, got {int(state.shape[0])}"
        )

    if mask is None:
        mask = torch.ones(state.shape[:2], dtype=torch.bool, device=state.device)
    else:
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.ndim != 2:
            raise ValueError(f"speaker_mask must have shape (B,S) or (S,), got {tuple(mask.shape)}")
        if mask.shape[0] == 1 and batch_size != 1:
            mask = mask.expand(batch_size, -1)
        elif int(mask.shape[0]) != int(batch_size):
            raise ValueError(
                f"speaker_mask batch mismatch: expected {int(batch_size)}, got {int(mask.shape[0])}"
            )
        if int(mask.shape[1]) != int(state.shape[1]):
            raise ValueError(
                f"speaker_mask token mismatch: state={tuple(state.shape)} mask={tuple(mask.shape)}"
            )
        mask = mask.to(device=state.device, dtype=torch.bool)
    return state, mask


class TextToLatentRFDiT(nn.Module):
    """
    Text, reference, voice/style caption and preceding-audio conditioned flow model over
    DACVAE latent sequences, with an optional Duration Predictor.

    The parts, in the order a prediction uses them:

    - :meth:`encode_conditions` turns a collated batch (token IDs, reference latents,
      preceding latents) into :class:`~irodori_tts.conditions.Conditions`.
    - :meth:`velocity` predicts the flow velocity of noisy latents x_t, (B, S, latent_dim),
      for encoded conditions. With ``flow_parameterization="meanflow"`` it predicts the
      average velocity over an interval instead.
    - :meth:`duration_log_frames` runs the Duration Predictor on encoded conditions.

    :meth:`forward` combines them for training (see there).
    """

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        pretrained_backbone_config: dict[str, object] | None = None,
        load_pretrained_backbone_weights: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self._train_mode = "rf"
        if cfg.prefix_patch_size < 1:
            raise ValueError("prefix_patch_size must be positive")
        if cfg.prefix_dim % cfg.prefix_heads or (cfg.prefix_dim // cfg.prefix_heads) % 2:
            raise ValueError("Prefix head dimension must be even")
        self.pretrained_text_backbone = PretrainedTextBackbone(
            cfg.text_tokenizer_repo,
            revision=cfg.text_encoder_revision,
            config_dict=pretrained_backbone_config,
            load_pretrained_weights=load_pretrained_backbone_weights,
        )
        if cfg.text_special_tokens_resolved:
            self._add_special_token_embeddings(mean_resizing=load_pretrained_backbone_weights)
        self.text_encoder = self._condition_projector(cfg.text_dim)
        # caption_encoder and caption_norm belong to the Voice caption (the Style caption
        # has style_encoder and style_norm); the names are kept for checkpoint compatibility.
        self.caption_encoder = self._condition_projector(cfg.caption_dim)
        self.caption_norm = RMSNorm(cfg.caption_dim, eps=cfg.norm_eps)
        self.speaker_encoder = LatentEncoder(
            in_dim=cfg.latent_dim * cfg.speaker_patch_size,
            dim=cfg.speaker_dim,
            layers=cfg.speaker_layers,
            heads=cfg.speaker_heads,
            mlp_ratio=cfg.speaker_mlp_ratio,
            norm_eps=cfg.norm_eps,
            dropout=cfg.dropout,
        )
        self.text_norm = RMSNorm(cfg.text_dim, eps=cfg.norm_eps)
        self.speaker_norm = RMSNorm(cfg.speaker_dim, eps=cfg.norm_eps)
        self.duration_predictor = None
        if cfg.use_duration_predictor:
            self.duration_predictor = DurationPredictor(
                text_dim=cfg.text_dim,
                hidden_dim=cfg.duration_hidden_dim,
                layers=cfg.duration_layers,
                dropout=cfg.duration_dropout,
                speaker_dim=cfg.speaker_dim,
                caption_dim=cfg.caption_dim,
                norm_eps=cfg.norm_eps,
                token_init_frames=cfg.duration_token_init_frames,
                scope_pairs=scope_token_pairs(
                    cfg.text_special_tokens_resolved, cfg.text_vocab_size
                ),
                bracket_vocab_size=cfg.text_vocab_size_resolved,
                bracket_init_frames=cfg.duration_bracket_init_frames,
            )

        self.cond_module = _timestep_mlp(cfg)
        self.delta_cond_module = None
        flow_parameterization = str(cfg.flow_parameterization).strip().lower()
        if flow_parameterization not in {"rf_velocity", "meanflow"}:
            raise ValueError(
                "flow_parameterization must be 'rf_velocity' or 'meanflow', "
                f"got {cfg.flow_parameterization!r}."
            )
        self.cfg.flow_parameterization = flow_parameterization
        if flow_parameterization == "meanflow":
            self._add_meanflow_delta_condition()

        self.in_proj = nn.Linear(cfg.latent_dim, cfg.model_dim)
        self.blocks = nn.ModuleList(DiffusionBlock(cfg) for _ in range(cfg.num_layers))
        self.gradient_checkpointing = False
        self.gradient_checkpointing_store_every = 0
        self.out_norm = RMSNorm(cfg.model_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(cfg.model_dim, cfg.latent_dim)
        # Echo/JAX training initializes decoder out projection to zero for stable early training.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Captions have their own backbone, and style its own projector and norm. They are
        # independent parameters that start as copies; initialization from the published
        # v4.1 weights replaces these values with the v4.1 ones, not with hub weights.
        self.pretrained_caption_backbone = copy.deepcopy(self.pretrained_text_backbone)
        self.style_encoder = copy.deepcopy(self.caption_encoder)
        self.style_norm = copy.deepcopy(self.caption_norm)
        self.prefix_encoder = LatentEncoder(
            in_dim=cfg.latent_dim * cfg.prefix_patch_size,
            dim=cfg.prefix_dim,
            layers=cfg.prefix_layers,
            heads=cfg.prefix_heads,
            mlp_ratio=cfg.prefix_mlp_ratio,
            norm_eps=cfg.norm_eps,
            dropout=cfg.dropout,
        )
        self.prefix_norm = RMSNorm(cfg.prefix_dim, eps=cfg.norm_eps)

    def _add_special_token_embeddings(self, *, mean_resizing: bool) -> None:
        """Grow the text backbone's input embeddings by the configured special tokens,
        unless its vocabulary already includes them."""
        cfg = self.cfg
        backbone = self.pretrained_text_backbone.backbone
        size = backbone.get_input_embeddings().num_embeddings
        self.source_vocab_size = size
        if size not in (cfg.text_vocab_size, cfg.text_vocab_size_resolved):
            raise ValueError("Backbone vocabulary does not match base/special-token config")
        if size != cfg.text_vocab_size_resolved:
            # A checkpoint-only backbone has no source weights yet. Its
            # added rows are initialized when the checkpoint is migrated.
            backbone.resize_token_embeddings(
                cfg.text_vocab_size_resolved,
                mean_resizing=mean_resizing,
            )
        self.pretrained_text_backbone.config_dict = backbone.config.to_dict()

    def _condition_projector(self, output_dim: int) -> PretrainedConditionProjector:
        cfg = self.cfg
        return PretrainedConditionProjector(
            self.pretrained_text_backbone.hidden_size,
            output_dim,
            hidden_ratio=cfg.pretrained_projector_hidden_ratio,
            dropout=cfg.pretrained_projector_dropout,
            norm_eps=cfg.norm_eps,
        )

    def _add_meanflow_delta_condition(self) -> None:
        if self.delta_cond_module is not None:
            return
        module = _timestep_mlp(self.cfg)
        nn.init.zeros_(module[-1].weight)
        self.delta_cond_module = module

    def enable_meanflow_parameterization(self) -> None:
        """Convert a loaded RF model into a zero-initialized MeanFlow student."""
        if self.delta_cond_module is None:
            reference = next(self.cond_module.parameters())
            self._add_meanflow_delta_condition()
            self.delta_cond_module.to(device=reference.device, dtype=reference.dtype)
        self.cfg.flow_parameterization = "meanflow"

    def set_gradient_checkpointing(self, enabled: bool, store_every: int = 0) -> None:
        """
        Enable/disable activation checkpointing on the diffusion blocks.

        ``store_every`` keeps activations (skips checkpointing) for one out of
        every N blocks, trading memory for skipping their forward
        recomputation in backward. 0 checkpoints every block.
        """
        if int(store_every) < 0:
            raise ValueError(f"gradient checkpointing store_every must be >= 0, got {store_every}")
        self.gradient_checkpointing = bool(enabled)
        self.gradient_checkpointing_store_every = int(store_every)
        self.pretrained_text_backbone.set_gradient_checkpointing(enabled)
        self.pretrained_caption_backbone.set_gradient_checkpointing(enabled)

    def enable_speaker_inversion(
        self,
        *,
        num_tokens: int,
        init_std: float,
        init_embedding: torch.Tensor | None = None,
    ) -> SpeakerInversionEmbedding:
        """Add learned speaker tokens that replace the encoded reference for every row."""
        module = SpeakerInversionEmbedding(
            num_tokens=int(num_tokens),
            speaker_dim=int(self.cfg.speaker_dim),
            init_std=float(init_std),
            init_embedding=init_embedding,
        )
        self.speaker_inversion = module
        return module

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def condition_token_embedding_keys(self) -> set[str]:
        """Only input word embeddings may grow when control tokens are appended."""
        weights = {
            id(backbone.backbone.get_input_embeddings().weight)
            for backbone in (self.pretrained_text_backbone, self.pretrained_caption_backbone)
        }
        return {name for name, parameter in self.named_parameters() if id(parameter) in weights}

    def set_train_mode(self, train_mode: str) -> None:
        """Tell the model which ``train_mode`` of the training config it is trained in
        (``rf``, ``duration_only`` or ``meanflow_distill``). :meth:`train` reads it, so it
        takes effect at the next ``train()`` call."""
        self._train_mode = train_mode

    def train(self, mode=True):
        """Outside plain RF training (see :meth:`set_train_mode`), keep the child modules
        without trainable parameters in eval mode: dropout must not perturb frozen parts."""
        super().train(mode)
        if mode and self._train_mode != "rf":
            for module in self.children():
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        return self

    # ------------------------------------------------------------------ conditions

    @staticmethod
    def _encode_tokens(
        projector: PretrainedConditionProjector,
        backbone: PretrainedTextBackbone,
        ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # Encode the present input, then drop its output mask. This avoids
        # all-masked pretrained attention and keeps CFG caches reusable.
        safe_mask = mask.clone()
        safe_mask[:, 0] |= ~safe_mask.any(1)
        state = projector(backbone, ids, safe_mask)
        return state * mask[:, :, None]

    def encode_text(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Transcript states (B, S, text_dim) for token IDs and their mask, both (B, S)."""
        return self.text_norm(
            self._encode_tokens(self.text_encoder, self.pretrained_text_backbone, ids, mask)
        )

    def encode_untagged_text(
        self,
        conditions: Conditions,
        ids: torch.Tensor,
        mask: torch.Tensor,
        rows: torch.Tensor,
    ) -> tuple[Conditions, torch.Tensor, torch.Tensor]:
        """Encode the tag-free transcripts of ``rows`` for the tag guidance branch.

        ``ids`` and ``mask`` (B, S') hold the transcripts without their tags and ``rows``
        selects the rows that have one (bool mask or indices). Returns the conditions, the
        new text states (R, S'', text_dim) and their mask (R, S''), where both text widths
        are padded to the wider one so that the branches can share one packed forward.
        """
        mask = mask[rows]
        text = self.encode_text(ids[rows], mask)
        pad = text.shape[1] - conditions.text.shape[1]
        if pad > 0:
            conditions = replace(
                conditions,
                text=F.pad(conditions.text, (0, 0, 0, pad)),
                text_mask=F.pad(conditions.text_mask, (0, pad)),
            )
        elif pad < 0:
            text, mask = F.pad(text, (0, 0, 0, -pad)), F.pad(mask, (0, -pad))
        return conditions, text, mask

    def _encode_speaker(
        self, batch: Mapping[str, torch.Tensor], text: torch.Tensor, *, has_reference: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Speaker states and mask from, in this order of precedence: states given in the
        batch, the Speaker Inversion embedding, the encoded reference latents."""
        inversion = getattr(self, "speaker_inversion", None)
        if batch.get("speaker_state_override") is not None:
            speaker, speaker_mask = _expand_speaker_condition_batch(
                batch["speaker_state_override"],
                batch.get("speaker_mask_override"),
                batch_size=text.shape[0],
                speaker_dim=self.cfg.speaker_dim,
            )
            return speaker.to(text), speaker_mask.to(device=text.device)
        if isinstance(inversion, SpeakerInversionEmbedding):
            return inversion(batch_size=text.shape[0], device=text.device, dtype=text.dtype)
        if not has_reference:
            # One masked summary token followed by the runtime's single masked patch.
            return (
                text.new_zeros(text.shape[0], 2, self.cfg.speaker_dim),
                batch["ref_mask"].new_zeros(text.shape[0], 2),
            )
        ref, speaker_mask = patch_sequence_with_mask(
            batch["ref_latent"], batch["ref_mask"], self.cfg.speaker_patch_size
        )
        speaker = self.speaker_norm(self.speaker_encoder(ref, speaker_mask))
        return _prepend_masked_mean_token(speaker, speaker_mask)

    def encode_prefix(
        self, latent: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode the audio preceding the target: latents (B, S, latent_dim), mask (B, S).

        Returns the patch states, their mask, their positions and the target start. The
        positions stay in frames: the encoder's own RoPE uses patch indices, like the
        speaker encoder, but the keys the DiT attends to carry the first frame of each
        patch, counted from the start of the preceding audio. The target starts at the
        real length of that audio, never the padded length.
        """
        target_start = mask.sum(1)
        patched, patch_mask = patch_sequence_with_mask(latent, mask, self.cfg.prefix_patch_size)
        positions = (
            torch.arange(patched.shape[1], device=latent.device) * self.cfg.prefix_patch_size
        )[None].repeat(latent.shape[0], 1)
        state = self.prefix_norm(self.prefix_encoder(patched, patch_mask))
        return state, patch_mask, positions, target_start

    def encode_conditions(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        include_prefix: bool = True,
        has_reference: bool = True,
        has_voice: bool = True,
        has_style: bool = True,
    ) -> Conditions:
        """Encode a collated batch.

        Reads ``text_ids``, ``voice_ids``, ``style_ids`` with their ``*_mask``;
        ``ref_latent`` / ``ref_mask`` (or ``speaker_state_override`` with an optional
        ``speaker_mask_override``); ``prefix_latent`` / ``prefix_mask``. Condition dropout
        is not applied here (see :meth:`Conditions.drop_rows`).

        With ``include_prefix=False`` the preceding audio is left out (one masked
        placeholder patch) and the target start is the batch's ``target_start``: the
        Duration Predictor does not use it, and the sampler encodes it separately.

        The runtime knows which conditions are absent from the entire batch before any
        device transfers. Keep their masked shapes without running the corresponding
        encoders. Training always runs all condition encoders, including for empty rows.
        """
        text = self.encode_text(batch["text_ids"], batch["text_mask"])
        if has_voice:
            voice = self._encode_tokens(
                self.caption_encoder,
                self.pretrained_caption_backbone,
                batch["voice_ids"],
                batch["voice_mask"],
            )
            voice = self.caption_norm(voice)
        else:
            voice = text.new_zeros(*batch["voice_mask"].shape, self.cfg.caption_dim)
        if has_style:
            style = self._encode_tokens(
                self.style_encoder,
                self.pretrained_caption_backbone,
                batch["style_ids"],
                batch["style_mask"],
            )
            style = self.style_norm(style)
        else:
            style = text.new_zeros(*batch["style_mask"].shape, self.cfg.caption_dim)
        return self.assemble_conditions(
            batch, text, voice, style, has_reference=has_reference, include_prefix=include_prefix
        )

    def assemble_conditions(
        self,
        batch: Mapping[str, torch.Tensor],
        text: torch.Tensor,
        voice: torch.Tensor,
        style: torch.Tensor,
        *,
        has_reference: bool,
        include_prefix: bool,
    ) -> Conditions:
        """Combine the projected token states with the reference and history."""
        speaker, speaker_mask = self._encode_speaker(batch, text, has_reference=has_reference)
        if include_prefix:
            prefix, prefix_mask, prefix_positions, target_start = self.encode_prefix(
                batch["prefix_latent"], batch["prefix_mask"]
            )
        else:
            prefix = text.new_zeros(text.shape[0], 1, self.cfg.prefix_dim)
            prefix_mask = batch["prefix_mask"].new_zeros(text.shape[0], 1)
            prefix_positions = batch["target_start"].new_zeros(text.shape[0], 1)
            target_start = batch["target_start"]
        return Conditions(
            text,
            batch["text_mask"],
            speaker,
            speaker_mask,
            voice,
            batch["voice_mask"],
            style,
            batch["style_mask"],
            prefix,
            prefix_mask,
            prefix_positions,
            target_start,
        )

    def project_context(self, conditions: Conditions) -> ContextKV:
        """Every block's projected condition keys/values, to pass to :meth:`velocity` as
        ``context_kv`` when the same conditions are evaluated repeatedly."""
        return [block.attention.project_context(conditions) for block in self.blocks]

    # ------------------------------------------------------------------ predictions

    def _timestep_condition(
        self, t: torch.Tensor, delta_t: torch.Tensor | None, dtype: torch.dtype
    ) -> torch.Tensor:
        """The blocks' (B, 1, 3 * model_dim) condition for time ``t`` and, in a MeanFlow
        model, interval length ``delta_t``."""
        t_embed = get_timestep_embedding(t, self.cfg.timestep_embed_dim).to(dtype=dtype)
        cond_embed = self.cond_module(t_embed)
        if self.delta_cond_module is not None:
            if delta_t is None:
                raise ValueError("delta_t is required for a MeanFlow forward pass.")
            if delta_t.shape != t.shape:
                raise ValueError(
                    f"delta_t must match t shape {tuple(t.shape)}, got {tuple(delta_t.shape)}"
                )
            delta_embed = get_timestep_embedding(delta_t, self.cfg.timestep_embed_dim).to(
                dtype=dtype
            )
            cond_embed = cond_embed + self.delta_cond_module(delta_embed)
        elif delta_t is not None:
            raise ValueError("delta_t was provided to an RF velocity model.")
        return cond_embed[:, None, :]

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        conditions: Conditions,
        latent_mask: torch.Tensor,
        delta_t: torch.Tensor | None = None,
        context_kv: ContextKV | None = None,
    ) -> torch.Tensor:
        """Velocity for noisy latents under encoded conditions.

        ``x_t`` (B, S, latent_dim) at flow times ``t`` (B,), ``latent_mask`` (B, S) marks
        the real frames. A MeanFlow model takes the interval length ``delta_t`` (B,) and
        returns the average velocity from ``t`` to ``t - delta_t``. ``context_kv`` is
        :meth:`project_context` of the same conditions, for repeated sampling steps.
        Returns (B, S, latent_dim), zero outside the mask.
        """
        cond_embed = self._timestep_condition(t, delta_t, x_t.dtype)

        x = self.in_proj(x_t)
        use_checkpoint = self.gradient_checkpointing and self.training and context_kv is None
        store_every = max(0, int(self.gradient_checkpointing_store_every))
        for i, block in enumerate(self.blocks):
            store_this_block = store_every > 0 and (i % store_every == store_every - 1)
            if use_checkpoint and not store_this_block:
                x = _torch_checkpoint(
                    block, x, cond_embed, conditions, latent_mask, use_reentrant=False
                )
            else:
                x = block(
                    x,
                    cond_embed,
                    conditions,
                    latent_mask,
                    None if context_kv is None else context_kv[i],
                )

        x = self.out_norm(x)
        x = self.out_proj(x)
        x = x.to(dtype=x_t.dtype)
        return x * latent_mask[:, :, None]

    def duration_log_frames(self, conditions: Conditions, text_ids: torch.Tensor) -> torch.Tensor:
        """Duration Predictor output for encoded conditions: ``log1p(frames)`` per row,
        (B,) float32. ``text_ids`` (B, S) are the token IDs behind ``conditions.text``.
        The preceding audio is not used."""
        if self.duration_predictor is None:
            raise RuntimeError("Duration predictor is disabled for this model.")
        # The duration loss never updates the condition encoders.
        prediction = self.duration_predictor(
            conditions.text.detach(),
            text_mask=conditions.text_mask,
            text_ids=text_ids,
            speaker_state=conditions.speaker.detach(),
            has_speaker=conditions.speaker_mask.any(1),
            voice_vec=masked_mean(conditions.voice, conditions.voice_mask).detach(),
            style_vec=masked_mean(conditions.style, conditions.style_mask).detach(),
        )
        return prediction.float()

    # ------------------------------------------------------------------ batch forwards

    def duration_from_batch(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``log1p(frames)`` per row for a collated batch, with its ``*_drop`` row masks
        applied. The preceding audio is not encoded."""
        conditions = self.encode_conditions(batch, include_prefix=False).drop_rows(batch)
        return self.duration_log_frames(conditions, batch["text_ids"])

    def velocity_from_batch(
        self,
        batch: Mapping[str, torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
        latent_mask: torch.Tensor,
        delta_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Velocity for a collated batch, with its ``*_drop`` row masks applied."""
        conditions = self.encode_conditions(batch).drop_rows(batch)
        return self.velocity(x_t, t, conditions, latent_mask, delta_t)

    def velocity_and_duration_from_batch(
        self,
        batch: Mapping[str, torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
        latent_mask: torch.Tensor,
        delta_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity and Duration Predictor output from one encoding of the batch.

        The two keep independent dropout profiles: ``*_drop`` for the velocity,
        ``duration_{speaker,voice,style}_drop`` for the Duration Predictor, which always
        sees the full transcript.
        """
        full = self.encode_conditions(batch)
        duration_conditions = full.drop_rows(
            batch, prefix="duration_", names=("speaker", "voice", "style")
        )
        duration = self.duration_log_frames(duration_conditions, batch["text_ids"])
        velocity = self.velocity(x_t, t, full.drop_rows(batch), latent_mask, delta_t)
        return velocity, duration

    def forward(
        self,
        batch: Mapping[str, torch.Tensor] | None = None,
        *,
        x_t: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        latent_mask: torch.Tensor | None = None,
        delta_t: torch.Tensor | None = None,
        conditions: Conditions | None = None,
        duration_only: bool = False,
        return_duration: bool = False,
    ):
        """Training entry point. DDP and ``torch.compile`` wrap only ``forward``, so the
        training operations are all reached through it:

        - ``conditions=`` (already encoded): :meth:`velocity`;
        - ``batch`` and ``duration_only=True``: :meth:`duration_from_batch`;
        - ``batch`` and ``return_duration=True``: :meth:`velocity_and_duration_from_batch`;
        - ``batch`` alone: :meth:`velocity_from_batch`.
        """
        if conditions is not None:
            if duration_only or return_duration:
                raise ValueError(
                    "conditions= selects the velocity alone; call duration_log_frames() "
                    "for the Duration Predictor."
                )
            return self.velocity(x_t, t, conditions, latent_mask, delta_t)
        if batch is None:
            raise ValueError("batch or conditions is required")
        if duration_only:
            return self.duration_from_batch(batch)
        if return_duration:
            return self.velocity_and_duration_from_batch(batch, x_t, t, latent_mask, delta_t)
        return self.velocity_from_batch(batch, x_t, t, latent_mask, delta_t)
