"""Audio that a request brings along: the speaker reference (waveforms or stored latents,
several of them concatenated, capped in length) and the audio a continuation follows.

Latents are (frames, latent_dim) or, with a batch axis, (1, frames, latent_dim).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import torch

from .audio_io import load_audio
from .codec import DACVAECodec, coerce_latent_shape
from .request import SamplingRequest

# Encoded reference waveforms kept per runtime.
REFERENCE_CACHE_SIZE = 32


def reference_paths(req: SamplingRequest) -> tuple[list[str], list[str]]:
    """``(waveform paths, latent paths)`` of the request's speaker reference, in input
    order. At most one of the two lists has entries."""
    wav_paths = ([req.ref_wav] if req.ref_wav is not None else []) + list(req.ref_wavs or [])
    latent_paths = ([req.ref_latent] if req.ref_latent is not None else []) + list(
        req.ref_latents or []
    )
    if req.ref_wav is not None and req.ref_wavs:
        raise ValueError("ref_wav and ref_wavs cannot be used together.")
    if req.ref_latent is not None and req.ref_latents:
        raise ValueError("ref_latent and ref_latents cannot be used together.")
    if wav_paths and latent_paths:
        raise ValueError("Waveform and latent reference inputs cannot be mixed.")
    if any(not isinstance(path, str) or not path.strip() for path in wav_paths):
        raise ValueError("Reference waveform paths must be non-empty strings.")
    if any(not isinstance(path, str) or not path.strip() for path in latent_paths):
        raise ValueError("Reference latent paths must be non-empty strings.")
    return wav_paths, latent_paths


def max_reference_frames(max_ref_seconds: float, codec: DACVAECodec) -> int | None:
    """The reference cap in frames (at least one), or None if ``max_ref_seconds`` is not
    positive, which disables the cap."""
    if max_ref_seconds <= 0:
        return None
    return max(
        1,
        math.ceil(max_ref_seconds * float(codec.sample_rate) / float(int(codec.model.hop_length))),
    )


def _reached(pieces: list[torch.Tensor], max_frames: int | None) -> bool:
    return max_frames is not None and sum(int(piece.shape[1]) for piece in pieces) >= max_frames


def load_reference_latents(
    latent_paths: list[str], *, latent_dim: int, max_frames: int | None, dtype: torch.dtype
) -> tuple[torch.Tensor, list[str]]:
    """Read stored reference latents and concatenate them along time.

    Reading stops once ``max_frames`` frames are collected; the result is not trimmed to
    that length. Returns ``((1, frames, latent_dim), notes for the user)``.
    """
    pieces: list[torch.Tensor] = []
    for path in latent_paths:
        stored = torch.load(path, map_location="cpu", weights_only=True)
        piece = coerce_latent_shape(stored, latent_dim=latent_dim).unsqueeze(0)
        if piece.shape[1] == 0:
            raise ValueError(f"Reference latent is empty: {path}")
        pieces.append(piece.to(dtype=dtype))
        if _reached(pieces, max_frames):
            break
    latent = torch.cat(pieces, dim=1)
    messages = []
    if len(latent_paths) > 1:
        messages.append(
            f"info: concatenated {len(pieces)}/{len(latent_paths)} reference latents "
            f"in input order ({latent.shape[1]} steps before max-length trimming)."
        )
    return latent, messages


def encode_reference_wavs(
    codec: DACVAECodec,
    wav_paths: list[str],
    *,
    normalize_db: float | None,
    ensure_max: bool,
    max_ref_seconds: float,
    max_frames: int | None,
) -> tuple[torch.Tensor, list[str]]:
    """Encode reference waveforms one by one and concatenate their latents along time.

    A single waveform is cut to ``max_ref_seconds`` before encoding; of several, only as
    many as it takes to reach ``max_frames`` frames are encoded. Returns
    ``((1, frames, latent_dim) on the CPU, notes for the user)``.
    """
    messages: list[str] = []
    if normalize_db is not None:
        messages.append(
            f"info: reference loudness normalize enabled per clip (target_db={float(normalize_db):.2f}, includes peak safety scaling)."
        )
    elif ensure_max:
        messages.append("info: reference peak safety scaling enabled per clip (ensure_max=True).")
    pieces: list[torch.Tensor] = []
    for path in wav_paths:
        wav, sr = load_audio(path)
        if len(wav_paths) == 1 and max_ref_seconds > 0:
            max_ref_samples = max(1, int(max_ref_seconds * float(sr)))
            if wav.shape[1] > max_ref_samples:
                messages.append(
                    f"warning: reference audio exceeds max_ref_seconds ({max_ref_seconds}s). "
                    f"Trimming from {float(wav.shape[1]) / float(sr):.2f}s to {float(max_ref_samples) / float(sr):.2f}s."
                )
                wav = wav[:, :max_ref_samples]
        piece = codec.encode_waveform(
            wav.unsqueeze(0),
            sample_rate=int(sr),
            normalize_db=normalize_db,
            ensure_max=bool(ensure_max),
        ).cpu()
        if piece.shape[1] == 0:
            raise ValueError(f"Reference waveform produced an empty latent: {path}")
        pieces.append(piece)
        if _reached(pieces, max_frames):
            break
    latent = torch.cat(pieces, dim=1)
    if len(wav_paths) > 1:
        messages.append(
            f"info: encoded and concatenated {len(pieces)}/{len(wav_paths)} "
            "reference waveforms in input order "
            f"({latent.shape[1]} latent steps before max-length trimming)."
        )
    return latent, messages


class ReferenceWavCache:
    """The most recently used encoded reference waveforms, so that repeated requests with
    the same speaker do not run the codec encoder again.

    An entry is identified by the files (path, modification time, size) and by everything
    that changes the encoding. Its notes for the user are replayed on every hit.
    """

    def __init__(self, max_entries: int = REFERENCE_CACHE_SIZE) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple, tuple[torch.Tensor, list[str]]] = OrderedDict()

    def encode(
        self,
        codec: DACVAECodec,
        wav_paths: list[str],
        *,
        before_encode: Callable[[], None] | None = None,
        normalize_db: float | None,
        ensure_max: bool,
        max_ref_seconds: float,
        max_frames: int | None,
    ) -> tuple[torch.Tensor, list[str]]:
        """:func:`encode_reference_wavs`, answered from the cache when possible."""
        files = tuple(
            (str(Path(p).resolve()), (st := Path(p).stat()).st_mtime_ns, st.st_size)
            for p in wav_paths
        )
        key = (files, normalize_db, bool(ensure_max), max_ref_seconds)
        if key in self._entries:
            self._entries.move_to_end(key)
        else:
            if before_encode is not None:
                before_encode()
            self._entries[key] = encode_reference_wavs(
                codec,
                wav_paths,
                normalize_db=normalize_db,
                ensure_max=ensure_max,
                max_ref_seconds=max_ref_seconds,
                max_frames=max_frames,
            )
            if len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return self._entries[key]


def load_continuation_latent(
    req: SamplingRequest, codec: DACVAECodec, *, latent_dim: int
) -> torch.Tensor:
    """The whole audio a continuation follows, as a latent (frames, latent_dim) on the CPU;
    no frames if the request is not a continuation."""
    if req.continuation_latent:
        latent = coerce_latent_shape(
            torch.load(req.continuation_latent, map_location="cpu", weights_only=True),
            latent_dim,
        ).cpu()
    elif req.continuation_wav:
        wav, sr = load_audio(req.continuation_wav)
        latent = codec.encode_waveform(wav, sample_rate=sr)[0].cpu()
    else:
        return torch.empty(0, latent_dim)
    if len(latent) == 0:
        raise ValueError("Continuation audio is empty")
    return latent
