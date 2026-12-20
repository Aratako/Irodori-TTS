"""Condition encoders: pretrained text backbones and the latent encoder.

- :class:`PretrainedTextBackbone` wraps a Hugging Face encoder, and
  :class:`PretrainedConditionProjector` maps its states into a condition space. Together
  they encode the transcript, the voice caption and the style caption.
- :class:`LatentEncoder` is a small Transformer over patched codec latents. The model uses
  one for the speaker reference and one for the audio that precedes the target.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import prefix_key_mask_attention
from .layers import RMSNorm, SwiGLU, apply_rotary_emb, precompute_freqs_cis


class SelfAttention(nn.Module):
    """Gated multi-head self-attention with RoPE over a right-padded sequence.

    ``x`` is (B, S, dim), ``key_mask`` (B, S) marks the valid positions and must be
    prefix-contiguous (see ``attention.prefix_key_mask_attention``).
    """

    def __init__(self, dim: int, heads: int, norm_eps: float):
        super().__init__()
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
        self.wo = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)

        self.q_norm = RMSNorm((self.heads, self.head_dim), eps=norm_eps)
        self.k_norm = RMSNorm((self.heads, self.head_dim), eps=norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor | None,
        freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).reshape(bsz, seq_len, self.heads, self.head_dim)
        k = self.wk(x).reshape(bsz, seq_len, self.heads, self.head_dim)
        v = self.wv(x).reshape(bsz, seq_len, self.heads, self.head_dim)
        gate = self.gate(x)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rotary_emb(q, freqs_cis[:seq_len])
        k = apply_rotary_emb(k, freqs_cis[:seq_len])

        y = prefix_key_mask_attention(q, k, v, key_mask)
        y = y.reshape(bsz, seq_len, self.dim)
        y = y * torch.sigmoid(gate)
        return self.wo(y)


class EncoderBlock(nn.Module):
    """Pre-norm Transformer block: self-attention and SwiGLU MLP with residual dropout."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, norm_eps: float, dropout: float):
        super().__init__()
        self.attention_norm = RMSNorm(dim, eps=norm_eps)
        self.attention = SelfAttention(dim, heads, norm_eps=norm_eps)
        self.mlp_norm = RMSNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(
            self.attention(self.attention_norm(x), key_mask=mask, freqs_cis=freqs_cis)
        )
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x


class LatentEncoder(nn.Module):
    """Transformer encoder over patched codec latents.

    Input: patches (B, P, in_dim), where ``in_dim`` is latent_dim * patch_size, and their
    mask (B, P). Output: states (B, P, dim), exactly zero at masked positions. Positions
    are patch indices.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        dim: int,
        layers: int,
        heads: int,
        mlp_ratio: float,
        norm_eps: float,
        dropout: float,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim, bias=True)
        self.blocks = nn.ModuleList(
            EncoderBlock(
                dim=dim,
                heads=heads,
                mlp_ratio=mlp_ratio,
                norm_eps=norm_eps,
                dropout=dropout,
            )
            for _ in range(layers)
        )
        self.head_dim = dim // heads
        self.register_buffer(
            "_freqs_cis_cache", torch.empty(0, 0, dtype=torch.complex64), persistent=False
        )

    def _rope_freqs(self, seq_len: int, device: torch.device) -> torch.Tensor:
        cache = self._freqs_cis_cache
        if cache.device != device or cache.shape[0] < seq_len:
            cache = precompute_freqs_cis(self.head_dim, seq_len).to(device)
            self._freqs_cis_cache = cache
        return cache[:seq_len]

    def forward(self, latent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(latent)
        x = x / 6.0
        # Keep masked positions strictly zero across residual/MLP paths.
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)
        x = x * mask_f
        freqs = self._rope_freqs(x.shape[1], x.device)
        for block in self.blocks:
            x = block(x, mask=mask, freqs_cis=freqs)
            x = x * mask_f
        return x * mask_f


class PretrainedTextBackbone(nn.Module):
    """Hugging Face encoder backbone for the transcript or for the captions.

    ``forward(input_ids, mask)`` returns the last hidden states (B, S, hidden_size), zeroed
    at masked positions. For an encoder-decoder model only the encoder is kept. With
    ``config_dict`` the architecture comes from that dictionary instead of the hub, and
    with ``load_pretrained_weights=False`` the weights are left for a checkpoint to fill.
    """

    def __init__(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        config_dict: dict[str, object] | None = None,
        load_pretrained_weights: bool = True,
    ):
        super().__init__()
        try:
            from transformers import AutoConfig, AutoModel
            from transformers.initialization import no_init_weights
        except ImportError as exc:
            raise RuntimeError("transformers is required for the pretrained text encoder.") from exc

        if config_dict is None:
            config = AutoConfig.from_pretrained(
                repo_id,
                trust_remote_code=False,
                revision=revision,
            )
        else:
            raw_config = dict(config_dict)
            model_type = raw_config.pop("model_type", None)
            if not isinstance(model_type, str) or not model_type:
                raise ValueError("Embedded pretrained text encoder config has no model_type.")
            config = AutoConfig.for_model(model_type, **raw_config)
        if str(getattr(config, "model_type", "")).lower() == "t5gemma2":
            # Loading AutoModel would materialize the decoder and vision tower before
            # discarding them. Load only the bidirectional text encoder weights.
            try:
                from transformers.models.t5gemma2.modeling_t5gemma2 import (
                    T5Gemma2TextEncoder,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "The installed transformers version does not expose T5Gemma2TextEncoder."
                ) from exc
            if load_pretrained_weights:
                backbone = T5Gemma2TextEncoder.from_pretrained(
                    repo_id,
                    config=config.encoder.text_config,
                    eoi_token_index=config.eoi_token_index,
                    trust_remote_code=False,
                    low_cpu_mem_usage=True,
                    revision=revision,
                    key_mapping={r"^model\.encoder\.(.*)": r"\1"},
                )
            else:
                with no_init_weights():
                    backbone = T5Gemma2TextEncoder(
                        config.encoder.text_config,
                        eoi_token_index=config.eoi_token_index,
                    )
        else:
            if load_pretrained_weights:
                loaded_model = AutoModel.from_pretrained(
                    repo_id,
                    config=config,
                    trust_remote_code=False,
                    low_cpu_mem_usage=True,
                    revision=revision,
                )
            else:
                with no_init_weights():
                    loaded_model = AutoModel.from_config(
                        config,
                        trust_remote_code=False,
                    )
            if bool(getattr(config, "is_encoder_decoder", False)):
                get_encoder = getattr(loaded_model, "get_encoder", None)
                if get_encoder is None:
                    raise ValueError(
                        f"Encoder-decoder model does not expose get_encoder(): {repo_id}"
                    )
                encoder = get_encoder()
                backbone = getattr(encoder, "text_model", encoder)
            else:
                backbone = loaded_model

        hidden_size = _pretrained_hidden_size(backbone.config)
        # Keep the backbone weights in fp32. Hugging Face checkpoints load in
        # bf16 by default, which would make optimizer states/updates run in pure
        # bf16 (no fp32 master weights) and round away sub-ulp updates; autocast
        # still executes the forward pass in bf16.
        backbone = backbone.float()
        # Register only the selected backbone. In the encoder-decoder case this
        # drops the decoder immediately after loading.
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.repo_id = str(repo_id)
        self.revision = revision
        self.config_dict = config.to_dict()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(True)

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=mask,
            return_dict=True,
        )
        state = outputs.last_hidden_state
        return state * mask.unsqueeze(-1).to(dtype=state.dtype)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        method_name = (
            "gradient_checkpointing_enable" if enabled else "gradient_checkpointing_disable"
        )
        method = getattr(self.backbone, method_name, None)
        if callable(method):
            method()


def _pretrained_hidden_size(config: object) -> int:
    candidates = (
        config,
        getattr(config, "text_config", None),
        getattr(config, "encoder", None),
        getattr(getattr(config, "encoder", None), "text_config", None),
    )
    for candidate in candidates:
        hidden_size = getattr(candidate, "hidden_size", None)
        if hidden_size is not None:
            return int(hidden_size)
    raise ValueError(f"Could not determine pretrained encoder hidden size from {config!r}.")


class PretrainedConditionProjector(nn.Module):
    """Trainable projection from a pretrained backbone into a condition space.

    A Linear mapping plus a zero-initialized residual MLP, so training starts exactly at
    the Linear mapping. ``forward(backbone, input_ids, mask)`` runs the backbone and returns
    (B, S, output_dim), zeroed at masked positions.
    """

    def __init__(
        self,
        backbone_dim: int,
        output_dim: int,
        *,
        hidden_ratio: float = 2.0,
        dropout: float = 0.0,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        if hidden_ratio <= 0:
            raise ValueError(f"projector hidden_ratio must be > 0, got {hidden_ratio}.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"projector dropout must be in [0, 1], got {dropout}.")

        self.projector = nn.Linear(backbone_dim, output_dim, bias=True)
        if backbone_dim == output_dim:
            nn.init.eye_(self.projector.weight)
        else:
            nn.init.xavier_uniform_(self.projector.weight)
        nn.init.zeros_(self.projector.bias)

        hidden_dim = max(1, int(round(output_dim * float(hidden_ratio))))
        self.residual_norm = RMSNorm(backbone_dim, eps=norm_eps)
        self.residual_up = nn.Linear(backbone_dim, hidden_dim, bias=True)
        self.residual_down = nn.Linear(hidden_dim, output_dim, bias=True)
        self.residual_dropout = nn.Dropout(float(dropout))
        nn.init.zeros_(self.residual_down.weight)
        nn.init.zeros_(self.residual_down.bias)

    def forward(
        self,
        backbone: PretrainedTextBackbone,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.project(backbone(input_ids, mask), mask)

    def project(self, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Project encoded tokens, including rows from a joint caption pass."""
        if (
            not torch.is_autocast_enabled(state.device.type)
            and state.dtype != self.projector.weight.dtype
        ):
            state = state.to(dtype=self.projector.weight.dtype)
        projected = self.projector(state)
        residual = self.residual_norm(state)
        residual = F.silu(self.residual_up(residual))
        residual = self.residual_dropout(residual)
        projected = projected + self.residual_down(residual)
        return projected * mask.unsqueeze(-1).to(dtype=projected.dtype)
