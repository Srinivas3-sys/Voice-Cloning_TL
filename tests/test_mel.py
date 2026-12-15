"""CPU-only unit tests for Mel-spectrogram computation and plotting."""

from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
import pytest
from matplotlib.figure import Figure
from voice_studio.spectrogram import compute_mel_spectrogram, plot_mel_spectrogram


def _sine(
    freqs_amps: list[tuple[float, float]], *, sr: int = 16000, dur: float = 0.5
) -> np.ndarray:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    wave = np.zeros_like(t)
    for freq, amp in freqs_amps:
        wave += (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    return wave


def test_mel_spectrogram_shape_db_and_peaks() -> None:
    """Verify Mel output shape, 0 dB max, 440 Hz peak band, and two-tone ridges."""
    sr = 16000
    tone_440 = _sine([(440.0, 0.5)], sr=sr)
    mel = compute_mel_spectrogram(tone_440, sr, n_fft=2048, hop_length=512, n_mels=128)

    expected_frames = 1 + len(tone_440) // 512
    assert mel.shape == (128, expected_frames)
    assert math.isclose(float(np.max(mel)), 0.0, abs_tol=1e-5)

    mel_freqs = librosa.mel_frequencies(n_mels=128, fmin=0.0, fmax=sr / 2.0)
    strongest_band = int(np.argmax(np.mean(mel, axis=1)))
    assert abs(float(mel_freqs[strongest_band]) - 440.0) < 60.0

    mix = _sine([(440.0, 0.6), (880.0, 0.5)], sr=sr)
    mel_mix = compute_mel_spectrogram(mix, sr, n_fft=2048, hop_length=512, n_mels=128)
    band_means = np.mean(mel_mix, axis=1)
    idx_440 = int(np.argmin(np.abs(mel_freqs - 440.0)))
    idx_880 = int(np.argmin(np.abs(mel_freqs - 880.0)))
    assert idx_440 < idx_880
    valley = float(np.min(band_means[idx_440 : idx_880 + 1]))
    assert float(band_means[idx_440]) > valley + 6.0
    assert float(band_means[idx_880]) > valley + 6.0


def test_mel_spectrogram_silence_padding_and_errors() -> None:
    """Verify silence stability, <n_fft padding, and ValueError on invalid inputs."""
    silent = np.zeros(4096, dtype=np.float32)
    mel_silent = compute_mel_spectrogram(silent, 16000)
    assert np.all(np.isfinite(mel_silent)) and not np.any(np.isnan(mel_silent))

    short = _sine([(440.0, 0.5)], sr=16000, dur=0.02)
    mel_short = compute_mel_spectrogram(short, 16000, n_fft=2048, hop_length=512)
    assert mel_short.shape == (128, 5) and np.all(np.isfinite(mel_short))

    valid = _sine([(440.0, 0.4)], sr=16000, dur=0.2)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(np.zeros((2, 100), dtype=np.float32), 16000)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(np.array([], dtype=np.float32), 16000)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(np.array([0.1, np.nan], dtype=np.float32), 16000)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(np.zeros(100, dtype=np.int16), 16000)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(valid, 0)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(valid, 16000, n_fft=512, hop_length=1024)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(valid, 16000, fmax=9000.0)


def test_plot_mel_spectrogram_saves_png(tmp_path: Path) -> None:
    """Verify plot_mel_spectrogram returns a Figure and writes a valid PNG file."""
    mel = compute_mel_spectrogram(_sine([(440.0, 0.5)]), 16000)
    png_path = tmp_path / "nested" / "mel.png"
    fig = plot_mel_spectrogram(mel, 16000, hop_length=512, fmax=8000.0, out_path=png_path)

    assert isinstance(fig, Figure)
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    with pytest.raises(ValueError):
        plot_mel_spectrogram(np.zeros((10,), dtype=np.float32), 16000)
