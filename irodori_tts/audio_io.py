"""Audio files in and out, and finding where generated audio ends."""

from __future__ import annotations

from pathlib import Path

import torch
import torchaudio


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """Read an audio file as ``(waveform (channels, samples) float32, sample rate in Hz)``."""
    try:
        return torchaudio.load(str(path))
    except RuntimeError:
        # torchaudio has no usable backend for this file; soundfile reads common formats.
        import soundfile as sf

        data, sample_rate = sf.read(str(path), dtype="float32")
        wav = torch.from_numpy(data)
        wav = wav.unsqueeze(0) if wav.ndim == 1 else wav.T
        return wav, sample_rate


def save_wav(path: str | Path, audio: torch.Tensor, sample_rate: int) -> Path:
    """Write ``audio`` (channels, samples) to ``path``, creating its directory; returns the
    path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_cpu = audio.detach().to(device="cpu", dtype=torch.float32)
    try:
        torchaudio.save(str(out_path), audio_cpu, sample_rate)
    except RuntimeError:
        import soundfile as sf

        audio_np = audio_cpu.squeeze(0).numpy() if audio_cpu.shape[0] == 1 else audio_cpu.T.numpy()
        sf.write(str(out_path), audio_np, sample_rate)
    return out_path


def find_flattening_point(
    latent: torch.Tensor,
    target_value: float = 0.0,
    window_size: int = 20,
    std_threshold: float = 0.05,
    mean_threshold: float = 0.1,
) -> int:
    """Start of the first flat window of a generated latent, taken as the end of the speech.

    The model fills the frames after the end of the speech with near-zero values. The
    result is the start of the first window of ``window_size`` frames whose standard
    deviation is below ``std_threshold`` and whose mean is within ``mean_threshold`` of
    ``target_value`` (the sequence is treated as followed by zeros), or the number of frames
    if there is no such window.

    Args:
      latent: (frames, latent_dim).
    Returns:
      A frame index in [0, frames].
    """
    if latent.ndim != 2:
        raise ValueError(f"Expected latent shape (T, D), got {tuple(latent.shape)}")
    total_frames = int(latent.shape[0])
    if total_frames <= 0 or window_size <= 0:
        return total_frames

    # Read back only the first matching index, rather than synchronizing on each window.
    padded = torch.nn.functional.pad(latent, (0, 0, 0, window_size - 1))
    windows = padded.unfold(0, window_size, 1)
    std, mean = torch.std_mean(windows, dim=(1, 2), correction=0)
    flat = (std < std_threshold) & ((mean - target_value).abs() < mean_threshold)
    starts = torch.arange(total_frames, device=latent.device)
    return int(torch.where(flat, starts, total_frames).amin())
