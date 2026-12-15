"""Load WAV audio clips and plot time-domain waveforms."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

__all__ = ["AudioClip", "load_audio", "main", "plot_waveform"]


@dataclass(frozen=True)
class AudioClip:
    """In-memory audio waveform together with basic stream metadata."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    channels: int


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
    """Load an audio file into an AudioClip, optionally downmixing and resampling."""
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


def plot_waveform(
    clip: AudioClip,
    output_path: str | Path,
    *,
    title: str = "Audio Waveform",
) -> Path:
    """Save a PNG time-domain waveform plot for clip using Matplotlib's headless API."""
    if clip.samples.size == 0:
        raise ValueError("Cannot plot an empty AudioClip.")
    if clip.samples.ndim not in (1, 2):
        raise ValueError(f"AudioClip samples must be 1-D or 2-D, got {clip.samples.ndim}-D.")
    _validate_sample_rate(clip.sample_rate, "sample_rate")

    mono_samples = clip.samples.mean(axis=1) if clip.samples.ndim == 2 else clip.samples
    if not np.all(np.isfinite(mono_samples)):
        raise ValueError("Cannot plot waveform with non-finite samples.")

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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to inspect a WAV file and save its waveform PNG."""
    parser = argparse.ArgumentParser(description="Load a WAV file and save its waveform plot.")
    parser.add_argument("input_wav", type=Path, help="Path to the input .wav file.")
    parser.add_argument("--out", type=Path, default=Path("waveform.png"), help="Output PNG path.")
    parser.add_argument("--sr", type=int, default=None, help="Optional target sample rate (Hz).")
    parser.add_argument("--title", default="Audio Waveform", help="Plot title prefix.")
    args = parser.parse_args(argv)

    clip = load_audio(args.input_wav, target_sr=args.sr, mono=True)
    saved = plot_waveform(clip, args.out, title=args.title)
    print(f"Loaded {args.input_wav} ({clip.sample_rate} Hz, {clip.duration_sec:.2f}s) -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
