"""LFM decoder: an iSTFT decoder for DACVAE latents, used by the fast-decoder codec.

The layout follows the decoder of Liquid Codec (LiquidAI/Liquid-Codec): the latent is
repeated up to the STFT frame rate, a stack of gated short-convolution and
windowed-attention layers runs at that rate, and a linear head predicts log-magnitude
and phase for an inverse STFT. Unlike Liquid Codec, which is causal for streaming, the
convolutions are centred and the attention window is symmetric.

With the released settings: 25 Hz latents of 32 dims -> x3 -> 75 Hz -> iSTFT (n_fft 1280,
hop 320) -> 24 kHz audio, 960 output samples per latent frame.

The layers are adapted from the Liquid Codec and LFM implementations in Hugging Face
Transformers (Copyright The HuggingFace Team, Apache License 2.0).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

DECODER_BLOCK = 32


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        if x.is_cuda and torch.version.cuda is not None and x.dtype == torch.float32:
            return F.rms_norm(x, self.weight.shape, self.weight, self.eps)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class GatedMLP(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ShortConv(nn.Module):
    """Gated short convolution with a centred depthwise kernel."""

    def __init__(self, dim: int, kernel_size: int = 7):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for a centred convolution.")
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.conv = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False
        )
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        b, c, h = self.in_proj(x).transpose(1, 2).chunk(3, dim=1)
        return self.out_proj((c * self.conv(b * h)).transpose(1, 2))


def _apply_rope(x, cos, sin):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class WindowAttention(nn.Module):
    """Grouped-query attention over a symmetric local window, with rotary
    positions, RMS-normalized queries/keys and a sigmoid gate per head."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        if dim % num_heads or num_heads % num_kv_heads:
            raise ValueError("dim must divide by num_heads, num_heads by num_kv_heads.")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2:
            raise ValueError("head dim must be even for rotary positions.")
        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)
        self.g_proj = nn.Linear(dim, num_heads, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cos, sin, mask):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim))
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        groups = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        if mask.ndim == 3:
            # Each query block reads only the surrounding local window. Unfold
            # makes overlapping key/value views without copying every window.
            span = mask.shape[-1]
            halo = (span - DECODER_BLOCK) // 2

            def windows(tensor):
                padded = F.pad(tensor[0], (0, 0, halo, halo))
                return padded.unfold(1, span, DECODER_BLOCK).permute(1, 0, 3, 2)

            queries = q[0].unflatten(1, (-1, DECODER_BLOCK)).transpose(0, 1)
            out = F.scaled_dot_product_attention(
                queries, windows(k), windows(v), attn_mask=mask[:, None]
            )
            out = out.transpose(0, 1).reshape_as(q)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2) * torch.sigmoid(self.g_proj(x)).unsqueeze(-1)
        return self.o_proj(out.reshape(B, T, -1))


class LFMBlock(nn.Module):
    """Operator (short conv or attention) and feed-forward, each between a
    pre-norm and a post-norm ("sandwich" norm)."""

    def __init__(self, dim, ffn_dim, is_attention, num_heads, num_kv_heads, kernel_size):
        super().__init__()
        self.is_attention = is_attention
        if is_attention:
            self.self_attn = WindowAttention(dim, num_heads, num_kv_heads)
        else:
            self.conv = ShortConv(dim, kernel_size)
        self.feed_forward = GatedMLP(dim, ffn_dim)
        self.operator_norm = RMSNorm(dim)
        self.post_operator_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)
        self.post_ffn_norm = RMSNorm(dim)

    def forward(self, x, cos, sin, mask):
        h = self.operator_norm(x)
        h = self.self_attn(h, cos, sin, mask) if self.is_attention else self.conv(h)
        x = x + self.post_operator_norm(h)
        return x + self.post_ffn_norm(self.feed_forward(self.ffn_norm(x)))


class LFMDecoder(nn.Module):
    """Latents (B, latent_dim, T) -> audio (B, 1, T * upsample * hop_length).

    Parameters
    ----------
    latent_dim : width of the input latents.
    dim : width of the stack (Liquid Codec: 512).
    ffn_dim : feed-forward width; 4.5 * dim when None (Liquid Codec's ratio).
    num_layers, attention_layers : depth, and which layer indices are attention
        (the others are short convolutions).
    window : attention half-width in STFT frames; each frame attends to
        2 * window + 1 frames.
    upsample : STFT frames per latent frame (nearest-neighbour repetition).
    max_log_magnitude : upper clamp on the predicted log-magnitude before exp().
        A full-scale sine has log-magnitude log(n_fft / 4) ~= 5.8 with the
        default n_fft.
    output_gain : constant factor on the output waveform, part of the settings
        stored with the weights. The released decoder has 0.92, which brings
        its output to the loudness of the audio that was encoded.

    The output has no limiter: a sample can exceed 1.0 where the encoded audio
    peaked near full scale.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        dim: int = 256,
        ffn_dim: int = None,
        num_layers: int = 8,
        attention_layers: list = (2, 4, 6),
        num_heads: int = 8,
        num_kv_heads: int = 2,
        window: int = 30,
        kernel_size: int = 7,
        upsample: int = 3,
        n_fft: int = 1280,
        hop_length: int = 320,
        sample_rate: int = 24000,
        rope_theta: float = 1_000_000.0,
        max_log_magnitude: float = 8.0,
        output_gain: float = 1.0,
    ):
        super().__init__()
        ffn_dim = int(ffn_dim) if ffn_dim else int(dim * 4.5)
        attention_layers = [int(i) for i in attention_layers]
        if (n_fft - hop_length) % 2:
            raise ValueError("n_fft - hop_length must be even.")
        self.window = int(window)
        # A gap isolates the convolutions, attention and overlap-add of adjacent clips.
        self.gap_frames = math.ceil(
            max(window, kernel_size // 2, math.ceil(n_fft / hop_length)) / upsample
        )
        self.upsample = int(upsample)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.sample_rate = int(sample_rate)
        self.max_log_magnitude = float(max_log_magnitude)
        self.output_gain = float(output_gain)

        self.in_proj = nn.Linear(latent_dim, dim)
        self.layers = nn.ModuleList(
            LFMBlock(dim, ffn_dim, i in attention_layers, num_heads, num_kv_heads, kernel_size)
            for i in range(num_layers)
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, n_fft + 2)

        head_dim = dim // num_heads
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("stft_window", torch.hann_window(n_fft), persistent=False)

    @property
    def samples_per_frame(self) -> int:
        """Output samples per latent frame."""
        return self.upsample * self.hop_length

    def decode_frames(
        self,
        z: torch.Tensor,
        *,
        lengths: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode (B, latent_dim, T) in one pass, optionally ignoring right padding.

        For padded rows, lengths[i] is the number of valid latent frames. For a packed
        row, positions restarts at zero per clip and marks gaps with -1. The packed
        width is a multiple of DECODER_BLOCK. Only valid samples are defined.
        """
        z = z.to(self.in_proj.weight.dtype)
        x = self.in_proj(z.transpose(1, 2)).repeat_interleave(self.upsample, dim=1)
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)
        if positions is not None:
            pos = positions.repeat_interleave(self.upsample) * self.upsample + pos % self.upsample
        freqs = pos[:, None].float() * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        valid = None
        if positions is not None:
            valid = pos[None, :] >= 0
            halo = math.ceil(self.window / 8) * 8
            span = DECODER_BLOCK + 2 * halo
            nearby = torch.arange(span, device=x.device) - halo
            local = (
                torch.arange(DECODER_BLOCK, device=x.device)[:, None] - nearby
            ).abs() <= self.window
            keys = F.pad(valid[0], (halo, halo)).unfold(0, span, DECODER_BLOCK)
            mask = local & keys[:, None, :]
        else:
            mask = (pos[:, None] - pos[None, :]).abs() <= self.window
            if lengths is not None:
                valid = pos[None, :] < lengths[:, None] * self.upsample
                mask = mask & valid[:, None, None, :]
        if valid is not None:
            x = x.masked_fill(~valid[:, :, None], 0)
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
            # A padded query can attend to real values. Clear it before the next
            # centred convolution. The bias-free gated convolutions preserve zeros.
            if valid is not None and layer.is_attention:
                x = x.masked_fill(~valid[:, :, None], 0)

        # The inverse STFT runs in float32 whatever the precision of the layers.
        log_mag, phase = self.head(self.norm(x)).transpose(1, 2).float().chunk(2, dim=1)
        spec = torch.polar(log_mag.clamp(max=self.max_log_magnitude).exp(), phase)
        audio = self._istft(spec, valid)
        return audio if self.output_gain == 1.0 else audio * self.output_gain

    @property
    def receptive_field(self) -> int:
        """Latent frames on each side that can influence an output frame."""
        stft_frames = sum(
            self.window if layer.is_attention else layer.conv.conv.kernel_size[0] // 2
            for layer in self.layers
        )
        # One more STFT frame for the overlap-add of the iSTFT.
        return math.ceil((stft_frames + self.n_fft // self.hop_length) / self.upsample)

    def forward(self, z: torch.Tensor, chunk_frames: int = 1500) -> torch.Tensor:
        """Latents (B, latent_dim, T) -> audio (B, 1, T * samples_per_frame), float32.

        The attention mask of one pass has (frames x frames) entries, so latents longer
        than ``chunk_frames`` are decoded in chunks. Each chunk gets ``receptive_field``
        frames of context on both sides, which makes the result the one of a single pass.
        """
        T = z.shape[-1]
        if T <= chunk_frames:
            return self.decode_frames(z)
        ctx, spf = self.receptive_field, self.samples_per_frame
        pieces = []
        for start in range(0, T, chunk_frames):
            stop = min(T, start + chunk_frames)
            left, right = max(0, start - ctx), min(T, stop + ctx)
            audio = self.decode_frames(z[..., left:right])
            pieces.append(audio[..., (start - left) * spf : (stop - left) * spf])
        return torch.cat(pieces, dim=-1)

    def _istft(self, spec: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        """Inverse STFT with "same" framing: frame i covers output samples
        [i * hop, (i + 1) * hop) at its centre, so T frames give T * hop samples."""
        T = spec.shape[-1]
        window = self.stft_window.float()
        frames = torch.fft.irfft(spec, self.n_fft, dim=1) * window[None, :, None]
        size = (T - 1) * self.hop_length + self.n_fft
        fold = {
            "output_size": (1, size),
            "kernel_size": (1, self.n_fft),
            "stride": (1, self.hop_length),
        }
        weights = window.square().expand(1, T, -1).transpose(1, 2)
        if valid is not None:
            # Padded windows contribute neither signal nor weight at a clip's right edge.
            frames = frames * valid[:, None, :]
            weights = weights * valid[:, None, :]
        audio = F.fold(frames, **fold)[:, 0, 0]
        envelope = F.fold(weights, **fold)[:, 0, 0]
        if valid is not None:
            envelope.masked_fill_(envelope == 0, 1)
        trim = (self.n_fft - self.hop_length) // 2
        return (audio[:, trim : size - trim] / envelope[:, trim : size - trim]).unsqueeze(1)
