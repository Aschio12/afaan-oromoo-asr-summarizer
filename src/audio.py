"""Audio preprocessing and chunking utilities for Whisper ASR.

Uses Torchaudio to load broadcast audio, convert to 16 kHz mono,
normalize amplitude, and segment long clips into <=30s chunks.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchaudio

TARGET_SAMPLE_RATE = 16_000
MAX_CHUNK_SECONDS = 30.0


def load_and_resample(
    audio_path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[torch.Tensor, int]:
    """Load an audio file, convert to mono, and resample to ``target_sr`` (16 kHz).

    Returns:
        Tuple of ``(waveform_1d, sample_rate)`` where ``waveform_1d`` is float32 in [-1, 1].
    """
    try:
        waveform, sr = torchaudio.load(str(audio_path))
    except (ImportError, RuntimeError):
        # torchaudio >= 2.9 delegates decoding to the optional torchcodec package.
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T.copy())
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    waveform = waveform.squeeze(0).to(torch.float32)

    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform, target_sr


def _find_quietest_split(
    waveform: torch.Tensor,
    sample_rate: int,
    target_end: int,
    min_end: int,
    frame_ms: int = 100,
) -> int:
    """Return the sample index in ``[min_end, target_end]`` with lowest RMS energy."""
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    if target_end - min_end <= frame_len:
        return target_end
    segment = waveform[min_end:target_end]
    n_frames = segment.numel() // frame_len
    if n_frames <= 1:
        return target_end
    trimmed = segment[: n_frames * frame_len].view(n_frames, frame_len)
    rms = trimmed.pow(2).mean(dim=1).sqrt()
    best_frame = int(torch.argmin(rms).item())
    return min_end + best_frame * frame_len + frame_len // 2


def chunk_waveform(
    waveform: torch.Tensor,
    sample_rate: int = TARGET_SAMPLE_RATE,
    chunk_seconds: float = MAX_CHUNK_SECONDS,
    overlap_seconds: float = 0.5,
    snap_to_silence: bool = True,
    search_window_seconds: float = 10.0,
) -> list[torch.Tensor]:
    """Split a 1D waveform into <=30s chunks for Whisper inference.

    When ``snap_to_silence`` is True, each cut point looks back up to
    ``search_window_seconds`` for the lowest-energy 100 ms frame so chunks
    avoid cutting mid-word on continuous broadcast speech.
    """
    if waveform.ndim != 1:
        waveform = waveform.squeeze()
    chunk_samples = int(chunk_seconds * sample_rate)
    overlap_samples = int(overlap_seconds * sample_rate)
    search_samples = int(search_window_seconds * sample_rate)
    total = waveform.numel()
    if total <= chunk_samples:
        return [waveform]

    chunks: list[torch.Tensor] = []
    start = 0
    while start < total:
        target_end = min(start + chunk_samples, total)
        if target_end < total and snap_to_silence and search_samples > 0:
            min_end = max(start + chunk_samples // 2, target_end - search_samples)
            end = _find_quietest_split(waveform, sample_rate, target_end, min_end)
        else:
            end = target_end
        chunks.append(waveform[start:end])
        if end >= total:
            break
        start = max(start + 1, end - overlap_samples)
    return chunks
