"""Optional spectral-gating reference denoising powered by ``noisereduce``."""

from __future__ import annotations

import math
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from voice_studio.audio import _validate_sample_rate
from voice_studio.spectrogram import compute_mel_spectrogram

__all__ = ["clean_reference", "plot_denoise_comparison"]


def clean_reference(
    y: np.ndarray,
    sr: int,
    *,
    prop_decrease: float = 0.8,
    stationary: bool = True,
) -> np.ndarray:
    """Apply optional stationary/non-stationary noise reduction to a 1-D reference clip.

    Args:
        y: 1-D floating-point mono waveform.
        sr: Sample rate in Hz (positive integer).
        prop_decrease: Fraction of estimated noise to suppress in ``[0.0, 1.0]``.
        stationary: Use stationary spectral gating when ``True`` (default).

    Returns:
        Finite 1-D ``float32`` array with the exact same length as ``y``.

    Raises:
        ValueError: If ``y``, ``sr``, ``prop_decrease``, or ``stationary`` are invalid.
    """
    if not isinstance(y, np.ndarray) or y.ndim != 1 or not np.issubdtype(y.dtype, np.floating):
        raise ValueError("y must be a 1-D floating-point NumPy array.")
    if y.size == 0:
        raise ValueError("y must be non-empty.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite samples.")
    sample_rate = _validate_sample_rate(sr, "sr")
    if not isinstance(stationary, bool):
        raise ValueError(f"stationary must be a bool, got {stationary!r}.")
    if (
        isinstance(prop_decrease, bool)
        or not isinstance(prop_decrease, (int, float))
        or not math.isfinite(prop_decrease)
        or not (0.0 <= float(prop_decrease) <= 1.0)
    ):
        raise ValueError(f"prop_decrease must be within [0.0, 1.0], got {prop_decrease!r}.")

    audio = np.asarray(y, dtype=np.float32)
    if float(np.max(np.abs(audio))) == 0.0 or float(prop_decrease) == 0.0:
        return audio.copy()

    cleaned = np.asarray(
        nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            stationary=stationary,
            prop_decrease=float(prop_decrease),
        ),
        dtype=np.float32,
    ).reshape(-1)
    if cleaned.shape[0] > audio.shape[0]:
        cleaned = cleaned[: audio.shape[0]]
    elif cleaned.shape[0] < audio.shape[0]:
        cleaned = np.pad(cleaned, (0, audio.shape[0] - cleaned.shape[0]))
    if not np.all(np.isfinite(cleaned)):
        raise ValueError("Denoised output contains non-finite samples.")
    return np.ascontiguousarray(cleaned, dtype=np.float32)


def plot_denoise_comparison(
    raw: np.ndarray,
    cleaned: np.ndarray,
    sr: int,
    *,
    out_path: str | Path | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
) -> Figure:
    """Plot raw vs. denoised Mel-spectrograms side by side with shared dB color limits.

    Args:
        raw: 1-D floating-point mono waveform before denoising.
        cleaned: 1-D floating-point mono waveform after denoising.
        sr: Shared sample rate in Hz.
        out_path: Optional PNG destination; saves and closes the figure when provided.
        n_fft: FFT window size for Mel-spectrograms.
        hop_length: STFT hop length in samples.
        n_mels: Number of Mel bands.

    Returns:
        Headless Matplotlib ``Figure`` with two aligned subplots.

    Raises:
        ValueError: If inputs fail Mel-spectrogram validation.
    """
    raw_mel = compute_mel_spectrogram(raw, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    clean_mel = compute_mel_spectrogram(
        cleaned, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    vmin = float(min(raw_mel.min(), clean_mel.min()))
    vmax = float(max(raw_mel.max(), clean_mel.max()))

    fig = Figure(figsize=(12, 4.0), dpi=120, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, mel, title in (
        (axes[0], raw_mel, "Raw Reference"),
        (axes[1], clean_mel, "Denoised Reference"),
    ):
        img = librosa.display.specshow(
            mel,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            fmax=sr / 2.0,
            vmin=vmin,
            vmax=vmax,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz, Mel)")
    fig.colorbar(img, ax=list(axes), format="%+2.0f dB")

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, format="png")
        plt.close(fig)
    return fig
