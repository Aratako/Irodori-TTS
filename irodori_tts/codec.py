"""The DACVAE audio codec: waveform <-> latent frames, and helpers for stored latents.

A codec can be a DACVAE ``weights.pth``, a packed ``.safetensors`` file or a fast-decoder
file, which holds the same DACVAE encoder with an LFM decoder (``lfm_decoder.py``) in place
of the DACVAE one. Both produce and read the same latents; the fast decoder writes audio
at its own, lower sample rate."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torchaudio
from huggingface_hub import hf_hub_download
from torch.nn.utils.weight_norm import WeightNorm

from .audio_io import load_audio
from .devices import supports_triton_kernels

_CODEC_DEFAULT = object()

# Latent frames per second of audio.
FRAMES_PER_SECOND = 25

# The ``format`` entry of a fast-decoder weights file.
FAST_DECODER_FORMAT = "semantic-dacvae-fast-decoder"


def coerce_latent_shape(latent: torch.Tensor, latent_dim: int) -> torch.Tensor:
    """
    Normalize a stored latent to (T, D): T frames of ``latent_dim`` values.
    Accepts common layouts: (T, D), (D, T), (1, T, D), (1, D, T).
    """
    if latent.ndim == 3 and latent.shape[0] == 1:
        latent = latent[0]
    if latent.ndim != 2:
        raise ValueError(f"Unsupported latent shape: {tuple(latent.shape)}")

    if latent.shape[1] == latent_dim:
        return latent
    if latent.shape[0] == latent_dim:
        return latent.transpose(0, 1).contiguous()
    raise ValueError(
        f"Could not infer latent layout for shape={tuple(latent.shape)} and latent_dim={latent_dim}"
    )


def _read_fast_decoder_file(location: str) -> dict | None:
    """The contents of a fast-decoder weights file, or None if ``location`` is not one
    (a DACVAE weights file, or something ``DACVAE.load`` should report on)."""
    try:
        payload = torch.load(location, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        return None
    if isinstance(payload, dict) and payload.get("format") == FAST_DECODER_FORMAT:
        return payload
    return None


def _build_fast_decoder_model(dacvae_cls: type, payload: dict) -> torch.nn.Module:
    """A DACVAE with the encoder of ``payload`` and its LFM decoder in place of the DACVAE
    decoder, so that ``model.encode`` and ``model.decode`` work as for a DACVAE."""
    from .lfm_decoder import LFMDecoder

    version, kind = payload.get("version"), payload["decoder"].get("type")
    if version != 1 or kind != "lfm":
        raise ValueError(
            f"Unsupported fast-decoder codec file (version={version!r}, decoder type={kind!r}); "
            "update Irodori-TTS."
        )
    model = dacvae_cls(**payload["encoder"]["kwargs"])
    # The file has no weights for the DACVAE decoder and its input projection.
    missing, unexpected = model.load_state_dict(payload["encoder"]["state_dict"], strict=False)
    not_replaced = [k for k in missing if not k.startswith(("decoder.", "quantizer.out_proj."))]
    if unexpected or not_replaced:
        raise ValueError(
            "Fast-decoder codec file does not match its encoder: "
            f"unexpected={list(unexpected)[:5]} missing={not_replaced[:5]}"
        )
    decoder = LFMDecoder(**payload["decoder"]["config"])
    decoder.load_state_dict(payload["decoder"]["state_dict"])
    frame_rate = model.sample_rate / model.hop_length
    if decoder.sample_rate / decoder.samples_per_frame != frame_rate:
        raise ValueError(
            "Fast-decoder codec file: the decoder's frame rate differs from the encoder's."
        )
    # The LFM decoder reads the latent itself.
    model.quantizer.out_proj = torch.nn.Identity()
    model.decoder = decoder
    return model


@dataclass
class DACVAECodec:
    """A loaded DACVAE model with the settings to encode and decode with it.

    Audio is mono; a latent has ``latent_dim`` values per frame. The encoder reads audio at
    ``sample_rate`` Hz, one frame per ``model.hop_length`` samples. The decoder writes audio
    at ``decode_sample_rate`` Hz, ``decode_hop_length`` samples per frame; these are the
    encoder's values unless the codec has a decoder with a rate of its own.
    """

    model: torch.nn.Module
    sample_rate: int
    latent_dim: int
    device: torch.device
    dtype: torch.dtype
    deterministic_encode: bool
    deterministic_decode: bool
    normalize_db: float | None
    decode_sample_rate: int | None = None
    decode_hop_length: int | None = None

    def __post_init__(self) -> None:
        if self.decode_sample_rate is None:
            self.decode_sample_rate = int(self.sample_rate)
        if self.decode_hop_length is None:
            self.decode_hop_length = int(self.model.hop_length)

    def park_weights(self) -> None:
        """Keep execution settings intact while returning the idle codec weights to RAM."""
        self.model.cpu()
        # Legacy weight_norm also caches a computed tensor outside parameters and buffers.
        for layer in self.model.modules():
            for hook in layer._forward_pre_hooks.values():
                if isinstance(hook, WeightNorm):
                    setattr(layer, hook.name, getattr(layer, hook.name).detach().cpu())

    @classmethod
    def load(
        cls,
        repo_id: str = "Aratako/Semantic-DACVAE-Japanese-32dim",
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        deterministic_encode: bool = True,
        deterministic_decode: bool = True,
        normalize_db: float | None = -16.0,
        decoder_fp16_accum: bool = False,
        mx_precision: str | None = None,
    ) -> DACVAECodec:
        # Prefer installed package; fallback to local clone at ../dacvae.
        try:
            from dacvae import DACVAE
        except ImportError:
            local_repo = Path(__file__).resolve().parents[2] / "dacvae"
            if local_repo.exists():
                sys.path.insert(0, str(local_repo))
            from dacvae import DACVAE

        location = str(repo_id).strip()
        if mx_precision is not None and not location.endswith(".safetensors"):
            raise ValueError(f"{mx_precision} codec inference requires a packed codec.safetensors")
        if location.startswith("hf://"):
            location = location[len("hf://") :]
        if (
            not Path(location).exists()
            and "/" in location
            and not location.endswith((".pth", ".safetensors"))
        ):
            try:
                location = hf_hub_download(repo_id=location, filename="weights.pth")
                print(f"[codec] dacvae: hf://{repo_id} -> {location}", flush=True)
            except Exception:
                # Let DACVAE.load surface a clearer error if this is not a valid path/repo.
                pass

        decoder_fp16_accum = decoder_fp16_accum and dtype == torch.float16 and mx_precision is None
        packed = location.endswith(".safetensors")
        fast_decoder = None if packed else _read_fast_decoder_file(location)
        if packed:
            if not supports_triton_kernels(torch.device(device)):
                raise RuntimeError(
                    "Packed codec inference requires compatible Triton kernels. "
                    "Use the original weights.pth on this device."
                )
            from .packed_weights import load_codec

            model = load_codec(
                DACVAE,
                location,
                dtype,
                device,
                decoder_fp16_accum=decoder_fp16_accum,
                mx_precision=mx_precision,
            )
        elif fast_decoder is None:
            model = DACVAE.load(location)
            if dtype in (torch.float16, torch.bfloat16) and supports_triton_kernels(
                torch.device(device)
            ):
                from .dacvae_f16 import prepare_codec

                prepare_codec(model.eval(), decoder_fp16_accum=decoder_fp16_accum)
        else:
            model = _build_fast_decoder_model(DACVAE, fast_decoder)
        model = model.eval().to(device)
        if dtype is not None and not packed:
            # Reduced precision costs the LFM decoder far more accuracy than the DACVAE
            # decoder, and it is small: it stays in float32.
            float32_decoder = model.decoder if fast_decoder is not None else None
            if float32_decoder is not None:
                model.decoder = torch.nn.Identity()
            model = model.to(dtype=dtype)
            if float32_decoder is not None:
                model.decoder = float32_decoder

        decoder = getattr(model, "decoder", None)
        if decoder is not None and hasattr(decoder, "alpha"):
            decoder.alpha = 0.0
            if hasattr(decoder, "wm_model"):
                # Irodori checkpoints were trained without the DACVAE watermark branch.
                # Keep decode output mono while skipping that encode/decode path.
                def _watermark_passthrough(
                    x: torch.Tensor,
                    message: torch.Tensor | None = None,
                    _decoder=decoder,
                ) -> torch.Tensor:
                    del message
                    return _decoder.wm_model.encoder_block.forward_no_conv(x)

                decoder.watermark = _watermark_passthrough

        if deterministic_decode:
            cls._configure_deterministic_decode(model=model, device=device)

        model_dtype = next(model.parameters()).dtype
        # Infer latent dimension by encoding a tiny random signal.
        dummy = torch.zeros(1, 1, 2048, device=device, dtype=model_dtype)
        with torch.inference_mode(), torch.cuda.device_of(dummy):
            z = model.encode(dummy)  # (B, D, T)
        return cls(
            model=model,
            sample_rate=int(model.sample_rate),
            decode_sample_rate=int(getattr(model.decoder, "sample_rate", model.sample_rate)),
            decode_hop_length=int(getattr(model.decoder, "samples_per_frame", model.hop_length)),
            latent_dim=int(z.shape[1]),
            device=dummy.device,
            dtype=model_dtype,
            deterministic_encode=bool(deterministic_encode),
            deterministic_decode=bool(deterministic_decode),
            normalize_db=None if normalize_db is None else float(normalize_db),
        )

    @staticmethod
    def _configure_deterministic_decode(model: torch.nn.Module, device: str | torch.device) -> None:
        decoder = getattr(model, "decoder", None)
        wm_model = getattr(decoder, "wm_model", None)
        msg_processor = getattr(wm_model, "msg_processor", None)
        if msg_processor is None:
            return
        nbits = int(msg_processor.nbits)
        message_device = torch.device(device)

        def _fixed_message(batch_size: int) -> torch.Tensor:
            return torch.zeros((batch_size, nbits), dtype=torch.float32, device=message_device)

        wm_model.random_message = _fixed_message

    @staticmethod
    def _normalize_loudness(
        wav: torch.Tensor, sample_rate: int, target_db: float | None
    ) -> torch.Tensor:
        if target_db is None:
            return wav
        wav_device = wav.device
        wav = wav.to(dtype=torch.float32)
        if wav.ndim == 2:
            if wav.shape[0] == 1:
                wav = wav[0]
            elif wav.shape[1] == 1:
                wav = wav[:, 0]
            else:
                wav = wav.mean(dim=0)
        if wav.ndim != 1:
            raise ValueError(
                "normalize_loudness expects a mono waveform with shape (T,) "
                f"or singleton-channel (1, T)/(T, 1), got {tuple(wav.shape)}"
            )

        try:
            from audiotools import AudioSignal
        except Exception as exc:
            raise RuntimeError(
                "audiotools is required when normalize_db is set. "
                "Install audiotools or disable normalize_db."
            ) from exc

        signal = AudioSignal(wav.unsqueeze(0).unsqueeze(0), int(sample_rate))
        signal.normalize(float(target_db))
        signal.ensure_max_of_audio()
        normalized = signal.audio_data
        if not isinstance(normalized, torch.Tensor):
            normalized = torch.as_tensor(normalized)
        normalized = normalized.to(dtype=torch.float32, device=wav_device)
        normalized = normalized.squeeze()
        if normalized.ndim != 1:
            raise RuntimeError(
                "audiotools normalization returned an unexpected waveform shape "
                f"{tuple(normalized.shape)}"
            )
        return normalized

    @torch.inference_mode()
    def encode_waveform(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        *,
        normalize_db: float | None | object = _CODEC_DEFAULT,
        ensure_max: bool | None = None,
    ) -> torch.Tensor:
        """
        Input:
          waveform: (B, C, T) or (C, T)
          normalize_db: Optional target loudness (LUFS-like dB) applied before encode
          ensure_max: If True and normalize_db is None, scale down only when abs peak exceeds 1.0
        Output:
          latent: (B, T_latent, D_latent)
        """
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 3:
            raise ValueError(f"Expected waveform ndim=3, got shape={tuple(waveform.shape)}")

        if waveform.shape[1] != 1:
            waveform = waveform.mean(dim=1, keepdim=True)
        if sample_rate != self.sample_rate:
            if self.dtype == torch.half:
                from scipy.signal import resample_poly

                data = resample_poly(
                    waveform.detach().cpu().numpy(), self.sample_rate, sample_rate, axis=-1
                )
                waveform = torch.from_numpy(data)
            else:
                waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)

        if normalize_db is _CODEC_DEFAULT:
            effective_normalize_db = self.normalize_db
        elif normalize_db is None:
            effective_normalize_db = None
        else:
            effective_normalize_db = float(normalize_db)
        # audiotools normalization already applies ensure_max_of_audio(), so codec-side
        # peak scaling is only needed when normalization is disabled.
        effective_ensure_max = (
            effective_normalize_db is None and bool(ensure_max) if ensure_max is not None else False
        )

        waveform = waveform.to(dtype=torch.float32)
        if effective_normalize_db is not None or effective_ensure_max:
            # Keep behavior deterministic per utterance by normalizing each waveform independently.
            processed: list[torch.Tensor] = []
            for wav in waveform.squeeze(1):
                if (
                    effective_normalize_db is not None
                    and self.dtype in (torch.float16, torch.bfloat16)
                    and supports_triton_kernels(wav.device)
                ):
                    from .dacvae_f16 import normalize_waveform

                    wav = normalize_waveform(wav, self.sample_rate, effective_normalize_db)
                elif effective_normalize_db is not None:
                    wav = self._normalize_loudness(
                        wav, sample_rate=self.sample_rate, target_db=effective_normalize_db
                    )
                wav = wav.squeeze()
                if wav.ndim != 1:
                    raise RuntimeError(
                        "Expected mono per-item waveform after preprocessing, "
                        f"got shape={tuple(wav.shape)}"
                    )
                if effective_ensure_max:
                    peak = wav.abs().max().item()
                    if math.isfinite(peak) and peak > 1.0:
                        wav = wav * (1.0 / float(peak))
                processed.append(wav)
            waveform = torch.stack(processed, dim=0).unsqueeze(1)

        waveform = waveform.to(self.device, dtype=self.dtype)
        with torch.cuda.device_of(waveform):
            return self._encode(waveform)

    def _encode(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.deterministic_encode:
            required_paths_present = (
                hasattr(self.model, "encoder")
                and hasattr(self.model, "_pad")
                and hasattr(self.model, "quantizer")
                and hasattr(self.model.quantizer, "in_proj")
            )
            if not required_paths_present:
                raise RuntimeError(
                    "deterministic_encode=True requires encoder/_pad/quantizer.in_proj on DACVAE model."
                )
            z = self.model.encoder(self.model._pad(waveform))
            mean, _scale = self.model.quantizer.in_proj(z).chunk(2, dim=1)
            encoded = mean
        else:
            encoded = self.model.encode(waveform)  # (B, D, T)
        return encoded.transpose(1, 2).contiguous()  # (B, T, D)

    @torch.inference_mode()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Input:
          latent: (B, T, D)
        Output:
          audio: (B, 1, samples)
        """
        if latent.ndim != 3:
            raise ValueError(f"Expected latent ndim=3, got shape={tuple(latent.shape)}")
        # The fast decoder stays in float32 even when the encoder uses reduced precision.
        dtype = next(self.model.decoder.parameters()).dtype
        z = latent.transpose(1, 2).contiguous().to(self.device, dtype=dtype)  # (B, D, T)
        with torch.cuda.device_of(z):
            return self.model.decode(z)

    def encode_file(self, path: str | Path) -> torch.Tensor:
        """Encode an audio file; returns the latent (1, T_latent, D_latent) on the CPU."""
        wav, sr = load_audio(path)
        wav = wav.unsqueeze(0)  # (1, C, T)
        return self.encode_waveform(wav, sr).cpu()
