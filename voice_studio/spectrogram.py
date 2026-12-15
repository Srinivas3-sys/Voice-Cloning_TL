"""Compute and plot log-power Mel-spectrograms for speech analysis."""

from __future__ import annotations

import math
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

__all__ = ["compute_mel_spectrogram", "plot_mel_spectrogram"]


def _pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_freq_bounds(fmin: float, fmax: float | None, sr: int) -> tuple[float, float]:
    nyquist = sr / 2.0
    if isinstance(fmin, bool) or not isinstance(fmin, (int, float)) or not math.isfinite(fmin):
        raise ValueError(f"fmin must be a finite number, got {fmin!r}.")
    if fmin < 0.0:
        raise ValueError(f"fmin must be non-negative, got {fmin!r}.")

    resolved_fmax = nyquist if fmax is None else float(fmax)
    if (
        isinstance(fmax, bool)
        or (fmax is not None and not isinstance(fmax, (int, float)))
        or not math.isfinite(resolved_fmax)
    ):
        raise ValueError(f"fmax must be a finite number, got {fmax!r}.")
    if resolved_fmax <= float(fmin):
        raise ValueError(f"fmax ({resolved_fmax}) must be greater than fmin ({fmin}).")
    if resolved_fmax > nyquist:
        raise ValueError(f"fmax ({resolved_fmax} Hz) cannot exceed Nyquist ({nyquist} Hz).")
    return float(fmin), resolved_fmax


def compute_mel_spectrogram(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Compute a log-power (dB) Mel-spectrogram for a 1-D mono floating waveform.

    Clips shorter than ``n_fft`` are right-zero-padded to ``n_fft`` samples so
    every short utterance produces at least one spectrogram frame without warnings.

    Args:
        y: 1-D floating-point mono audio sample array.
        sr: Sample rate of ``y`` in Hz.
        n_fft: FFT window size in samples.
        hop_length: Step size in samples between consecutive STFT frames (<= ``n_fft``).
        n_mels: Number of Mel frequency filterbank bands.
        fmin: Minimum frequency in Hz (>= 0).
        fmax: Maximum frequency in Hz (defaults to ``sr / 2``; must be <= ``sr / 2``).

    Returns:
        2-D float32 array of shape ``(n_mels, frames)`` scaled in dB relative to peak
        power (``max == 0.0`` for non-silent audio, constant ``-80.0`` dB for silence).

    Raises:
        ValueError: If ``y``, ``sr``, ``n_fft``, ``hop_length``, ``n_mels``, ``fmin``,
            or ``fmax`` violate shape, dtype, range, or Nyquist constraints.
    """
    if not isinstance(y, np.ndarray) or y.ndim != 1 or not np.issubdtype(y.dtype, np.floating):
        raise ValueError("y must be a 1-D floating-point NumPy array.")
    if y.size == 0:
        raise ValueError("y must be non-empty.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite samples.")

    sample_rate = _pos_int(sr, "sr")
    fft_size = _pos_int(n_fft, "n_fft")
    hop = _pos_int(hop_length, "hop_length")
    mel_bins = _pos_int(n_mels, "n_mels")
    if hop > fft_size:
        raise ValueError(f"hop_length ({hop}) must be <= n_fft ({fft_size}).")
    min_hz, max_hz = _validate_freq_bounds(fmin, fmax, sample_rate)

    audio = y.astype(np.float32, copy=False)
    if audio.shape[0] < fft_size:
        audio = np.pad(audio, (0, fft_size - audio.shape[0]))

    power = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=fft_size,
        hop_length=hop,
        n_mels=mel_bins,
        fmin=min_hz,
        fmax=max_hz,
    )
    if float(np.max(power)) <= 0.0:
        return np.full_like(power, -80.0, dtype=np.float32)
    return librosa.power_to_db(power, ref=np.max).astype(np.float32)


def plot_mel_spectrogram(
    mel_db: np.ndarray,
    sr: int,
    hop_length: int = 512,
    fmax: float | None = None,
    out_path: str | Path | None = None,
    title: str = "Mel-Spectrogram",
) -> Figure:
    """Render a headless Matplotlib Mel-spectrogram figure and optionally save as PNG.

    Args:
        mel_db: 2-D Mel-spectrogram array in dB of shape ``(n_mels, frames)``.
        sr: Audio sample rate in Hz used to label time and Mel frequency axes.
        hop_length: STFT hop size in samples between frames.
        fmax: Upper Mel frequency axis limit in Hz (defaults to ``sr / 2``).
        out_path: Optional PNG destination path; saves and closes the figure if provided.
        title: Title displayed above the spectrogram.

    Returns:
        Rendered Matplotlib ``Figure`` instance.

    Raises:
        ValueError: If ``mel_db`` is not a finite non-empty 2-D array, or ``sr``,
            ``hop_length``, or ``fmax`` are invalid.
    """
    if not isinstance(mel_db, np.ndarray) or mel_db.ndim != 2 or mel_db.size == 0:
        raise ValueError("mel_db must be a non-empty 2-D NumPy array.")
    if not np.all(np.isfinite(mel_db)):
        raise ValueError("mel_db contains non-finite values.")
    sample_rate = _pos_int(sr, "sr")
    hop = _pos_int(hop_length, "hop_length")
    _, max_hz = _validate_freq_bounds(0.0, fmax, sample_rate)

    fig = Figure(figsize=(9, 3.6), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    img = librosa.display.specshow(
        mel_db,
        sr=sample_rate,
        hop_length=hop,
        x_axis="time",
        y_axis="mel",
        fmax=max_hz,
        ax=ax,
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(f"{title} ({sample_rate} Hz, {mel_db.shape[0]} mels)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz, Mel)")
    fig.tight_layout()

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, format="png")
        plt.close(fig)
    return fig
