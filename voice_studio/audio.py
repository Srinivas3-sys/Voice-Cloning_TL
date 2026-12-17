"""Load WAV audio clips and plot time-domain waveforms."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

__all__ = [
    "AudioClip",
    "FFTSpectrum",
    "compute_fft_spectrum",
    "load_audio",
    "main",
    "plot_fft_spectrum",
    "plot_waveform",
]


@dataclass(frozen=True)
class AudioClip:
    """In-memory audio waveform together with basic stream metadata."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    channels: int


@dataclass(frozen=True)
class FFTSpectrum:
    """Single-sided FFT magnitude spectrum in Hz."""

    frequencies_hz: np.ndarray
    magnitudes: np.ndarray
    sample_rate: int


def _validate_sample_rate(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def load_audio(
    path: str | Path,
    *,
    target_sr: int | None = None,
    mono: bool = True,
) -> AudioClip:
    """Load an audio file into an AudioClip, optionally downmixing and resampling.

    Args:
        path: Path to the input WAV/audio file.
        target_sr: Optional target sample rate in Hz; preserves source rate when None.
        mono: Average channels into a 1-D mono array when True.

    Returns:
        Loaded AudioClip with float32 samples, sample rate, duration, and channel count.

    Raises:
        FileNotFoundError: If path does not point to an existing file.
        ValueError: If the file is unreadable, empty, non-finite, or target_sr is invalid.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    wanted_sr = _validate_sample_rate(target_sr, "target_sr") if target_sr is not None else None

    try:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    except (sf.SoundFileError, RuntimeError) as exc:
        raise ValueError(f"Not a readable audio file: {audio_path}") from exc
    if data.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Audio file contains non-finite samples: {audio_path}")
    if sr <= 0:
        raise ValueError(f"Invalid sample rate {sr} in {audio_path}")

    channels = int(data.shape[1])
    if mono:
        samples = data.mean(axis=1, dtype=np.float32) if channels > 1 else data[:, 0].copy()
    elif channels == 1:
        samples = data[:, 0].copy()
    else:
        samples = data

    out_sr = int(sr)
    if wanted_sr is not None and wanted_sr != out_sr:
        samples = np.asarray(
            librosa.resample(samples, orig_sr=out_sr, target_sr=wanted_sr, axis=0),
            dtype=np.float32,
        )
        out_sr = wanted_sr

    duration = float(samples.shape[0] / out_sr)
    return AudioClip(samples=samples, sample_rate=out_sr, duration_sec=duration, channels=channels)


def _mono_validated_samples(clip: AudioClip) -> np.ndarray:
    """Validate an AudioClip and return a finite 1-D mono float array."""
    if clip.samples.size == 0:
        raise ValueError("Cannot process an empty AudioClip.")
    if clip.samples.ndim not in (1, 2):
        raise ValueError(f"AudioClip samples must be 1-D or 2-D, got {clip.samples.ndim}-D.")
    _validate_sample_rate(clip.sample_rate, "sample_rate")
    mono = clip.samples.mean(axis=1) if clip.samples.ndim == 2 else clip.samples
    if not np.all(np.isfinite(mono)):
        raise ValueError("AudioClip contains non-finite samples.")
    return mono


def plot_waveform(
    clip: AudioClip,
    output_path: str | Path,
    *,
    title: str = "Audio Waveform",
) -> Path:
    """Save a PNG time-domain waveform plot for clip using Matplotlib's headless API.

    Args:
        clip: In-memory AudioClip to render.
        output_path: Destination PNG file path.
        title: Title prefix displayed above the plot.

    Returns:
        Path to the saved PNG file.

    Raises:
        ValueError: If clip is empty, non-finite, has unsupported rank, or invalid sample_rate.
    """
    mono_samples = _mono_validated_samples(clip)

    time_axis = np.arange(mono_samples.shape[0], dtype=np.float64) / clip.sample_rate
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(9, 3.2), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(time_axis, mono_samples, linewidth=0.8, color="#1f77b4")
    ax.set_title(f"{title} ({clip.sample_rate} Hz, {clip.duration_sec:.2f} s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    limit = max(1.05, float(np.max(np.abs(mono_samples))) * 1.05)
    ax.set_ylim(-limit, limit)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, format="png")
    return out


def compute_fft_spectrum(clip: AudioClip, *, window: bool = True) -> FFTSpectrum:
    """Compute the single-sided FFT magnitude spectrum of an AudioClip.

    Args:
        clip: In-memory AudioClip (stereo clips are averaged to mono before the FFT).
        window: Apply a Hann window before the transform when sample count exceeds 2.

    Returns:
        FFTSpectrum containing frequency bins (Hz), normalized magnitudes, and sample rate.

    Raises:
        ValueError: If clip is empty, non-finite, has unsupported rank, or invalid sample_rate.
    """
    signal = _mono_validated_samples(clip).astype(np.float64, copy=False)
    n = signal.shape[0]
    if window and n > 2:
        weights = np.hanning(n)
        signal = signal * weights
        scale = float(np.sum(weights))
    else:
        scale = float(n)

    magnitudes = np.abs(np.fft.rfft(signal)) / scale
    if n > 2:
        # Double interior bins so single-sided peaks match input sine amplitudes.
        magnitudes[1 : (-1 if n % 2 == 0 else None)] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / clip.sample_rate)
    return FFTSpectrum(frequencies_hz=freqs, magnitudes=magnitudes, sample_rate=clip.sample_rate)


def plot_fft_spectrum(
    source: AudioClip | FFTSpectrum,
    output_path: str | Path,
    *,
    title: str = "FFT Magnitude Spectrum",
    max_freq_hz: float | None = None,
) -> Path:
    """Save a PNG plot of frequency (Hz) vs. FFT magnitude.

    Args:
        source: AudioClip (converted via compute_fft_spectrum) or precomputed FFTSpectrum.
        output_path: Destination PNG file path.
        title: Title prefix displayed above the plot.
        max_freq_hz: Optional upper frequency limit in Hz (clamped to Nyquist).

    Returns:
        Path to the saved PNG file.

    Raises:
        ValueError: If spectrum arrays/sample_rate are invalid or max_freq_hz is non-positive.
    """
    spectrum = source if isinstance(source, FFTSpectrum) else compute_fft_spectrum(source)
    _validate_sample_rate(spectrum.sample_rate, "sample_rate")
    freqs, mags = spectrum.frequencies_hz, spectrum.magnitudes
    if freqs.size == 0 or freqs.ndim != 1 or mags.shape != freqs.shape:
        raise ValueError("FFTSpectrum arrays must be non-empty 1-D arrays of equal length.")
    if not (np.all(np.isfinite(freqs)) and np.all(np.isfinite(mags))):
        raise ValueError("FFTSpectrum contains non-finite values.")
    if max_freq_hz is not None and (
        isinstance(max_freq_hz, bool)
        or not isinstance(max_freq_hz, (int, float))
        or not math.isfinite(max_freq_hz)
        or max_freq_hz <= 0
    ):
        raise ValueError(f"max_freq_hz must be a positive number, got {max_freq_hz!r}.")

    nyquist = spectrum.sample_rate / 2.0
    x_max = min(float(max_freq_hz), nyquist) if max_freq_hz is not None else nyquist
    visible = freqs <= x_max

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(9, 3.2), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(freqs[visible], mags[visible], linewidth=0.9, color="#d95f02")
    ax.set_title(f"{title} ({spectrum.sample_rate} Hz, 0-{x_max:.0f} Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_xlim(0.0, x_max)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, format="png")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to inspect a WAV file and save waveform / FFT plots.

    Args:
        argv: Optional CLI argument list; uses sys.argv when None.

    Returns:
        Process exit code (0 on success).

    Raises:
        FileNotFoundError: If input_wav does not exist.
        ValueError: If the audio file or CLI numeric options are invalid.
    """
    parser = argparse.ArgumentParser(description="Load a WAV file and save DSP plots.")
    parser.add_argument("input_wav", type=Path, help="Path to the input .wav file.")
    parser.add_argument("--out", type=Path, default=Path("waveform.png"), help="Output PNG path.")
    parser.add_argument("--fft-out", type=Path, default=None, help="Optional FFT PNG path.")
    parser.add_argument("--max-freq", type=float, default=None, help="Max FFT frequency (Hz).")
    parser.add_argument("--sr", type=int, default=None, help="Optional target sample rate (Hz).")
    parser.add_argument("--title", default="Audio Waveform", help="Plot title prefix.")
    args = parser.parse_args(argv)

    clip = load_audio(args.input_wav, target_sr=args.sr, mono=True)
    saved = plot_waveform(clip, args.out, title=args.title)
    if args.fft_out is not None:
        fft_saved = plot_fft_spectrum(clip, args.fft_out, max_freq_hz=args.max_freq)
        print(f"Saved FFT -> {fft_saved}")
    print(f"Loaded {args.input_wav} ({clip.sample_rate} Hz, {clip.duration_sec:.2f}s) -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
