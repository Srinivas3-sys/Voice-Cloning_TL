"""Side-by-side acoustic and pitch (F0) comparison for two speech clips."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from voice_studio.audio import AudioClip, load_audio
from voice_studio.spectrogram import compute_mel_spectrogram

__all__ = [
    "VoiceComparison",
    "VoiceStats",
    "compare_voices",
    "format_comparison_table",
    "plot_voice_comparison",
]


@dataclass(frozen=True)
class VoiceStats:
    """Summary acoustic and fundamental frequency (F0) metrics for one voice clip."""

    label: str
    duration_sec: float
    rms: float
    f0_median: float
    f0_mean: float
    f0_min: float
    f0_max: float
    voiced_fraction: float


@dataclass(frozen=True)
class VoiceComparison:
    """Paired waveforms, Mel-spectrograms, F0 contours, and summary statistics."""

    stats_a: VoiceStats
    stats_b: VoiceStats
    clip_a: AudioClip
    clip_b: AudioClip
    mel_a: np.ndarray
    mel_b: np.ndarray
    f0_a: np.ndarray
    f0_b: np.ndarray
    sample_rate: int
    hop_length: int


def _validate_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_label(label: str, name: str) -> str:
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return label.strip()


def _analyze_voice(
    clip: AudioClip,
    label: str,
    *,
    n_fft: int,
    hop_length: int,
    n_mels: int,
) -> tuple[VoiceStats, np.ndarray, np.ndarray]:
    mel_db = compute_mel_spectrogram(
        clip.samples,
        clip.sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    rms = float(np.sqrt(np.mean(np.square(clip.samples, dtype=np.float64))))
    if rms == 0.0:
        f0 = np.full(mel_db.shape[1], np.nan, dtype=np.float64)
        stats = VoiceStats(
            label=label,
            duration_sec=clip.duration_sec,
            rms=0.0,
            f0_median=float("nan"),
            f0_mean=float("nan"),
            f0_min=float("nan"),
            f0_max=float("nan"),
            voiced_fraction=0.0,
        )
        return stats, mel_db, f0

    audio = clip.samples
    if audio.shape[0] < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.shape[0]))
    f0, voiced_flag, _ = librosa.pyin(
        audio,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=clip.sample_rate,
        frame_length=n_fft,
        hop_length=hop_length,
    )
    f0_arr = np.asarray(f0, dtype=np.float64)
    if voiced_flag is not None and len(voiced_flag) == len(f0_arr):
        f0_arr = np.where(np.asarray(voiced_flag, dtype=bool), f0_arr, np.nan)

    finite_mask = np.isfinite(f0_arr)
    voiced_fraction = float(np.mean(finite_mask)) if f0_arr.size else 0.0
    if np.any(finite_mask):
        f0_median = float(np.nanmedian(f0_arr))
        f0_mean = float(np.nanmean(f0_arr))
        f0_min = float(np.nanmin(f0_arr))
        f0_max = float(np.nanmax(f0_arr))
    else:
        f0_median = f0_mean = f0_min = f0_max = float("nan")

    stats = VoiceStats(
        label=label,
        duration_sec=clip.duration_sec,
        rms=rms,
        f0_median=f0_median,
        f0_mean=f0_mean,
        f0_min=f0_min,
        f0_max=f0_max,
        voiced_fraction=voiced_fraction,
    )
    return stats, mel_db, f0_arr


def compare_voices(
    path_a: str | Path,
    path_b: str | Path,
    *,
    label_a: str = "slt",
    label_b: str = "bdl",
    sr: int = 16000,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 80,
) -> VoiceComparison:
    """Load two audio files at a shared sample rate and compute pitch and Mel metrics.

    Args:
        path_a: Path to the first voice WAV file.
        path_b: Path to the second voice WAV file.
        label_a: Display label for the first voice.
        label_b: Display label for the second voice.
        sr: Shared target sample rate in Hz.
        n_fft: FFT window length in samples for STFT and ``pyin``.
        hop_length: Step size in samples between frames (<= ``n_fft``).
        n_mels: Number of Mel frequency bands.

    Returns:
        ``VoiceComparison`` holding both clips, Mel-spectrograms, F0 tracks, and stats.

    Raises:
        FileNotFoundError: If either audio path does not exist.
        ValueError: If labels, DSP parameters, or either audio file are invalid.
    """
    lbl_a = _validate_label(label_a, "label_a")
    lbl_b = _validate_label(label_b, "label_b")
    sample_rate = _validate_pos_int(sr, "sr")
    fft_size = _validate_pos_int(n_fft, "n_fft")
    hop = _validate_pos_int(hop_length, "hop_length")
    mel_bins = _validate_pos_int(n_mels, "n_mels")
    if hop > fft_size:
        raise ValueError(f"hop_length ({hop}) must be <= n_fft ({fft_size}).")

    clip_a = load_audio(path_a, target_sr=sample_rate, mono=True)
    clip_b = load_audio(path_b, target_sr=sample_rate, mono=True)
    stats_a, mel_a, f0_a = _analyze_voice(
        clip_a, lbl_a, n_fft=fft_size, hop_length=hop, n_mels=mel_bins
    )
    stats_b, mel_b, f0_b = _analyze_voice(
        clip_b, lbl_b, n_fft=fft_size, hop_length=hop, n_mels=mel_bins
    )
    return VoiceComparison(
        stats_a=stats_a,
        stats_b=stats_b,
        clip_a=clip_a,
        clip_b=clip_b,
        mel_a=mel_a,
        mel_b=mel_b,
        f0_a=f0_a,
        f0_b=f0_b,
        sample_rate=sample_rate,
        hop_length=hop,
    )


def plot_voice_comparison(
    comparison: VoiceComparison,
    out_path: str | Path | None = None,
) -> Figure:
    """Plot a 3x2 grid comparing waveforms, Mel-spectrograms, and F0 contours.

    Args:
        comparison: Paired comparison output from :func:`compare_voices`.
        out_path: Optional PNG destination path; saves and closes the figure if set.

    Returns:
        Rendered Matplotlib ``Figure`` instance.

    Raises:
        ValueError: If comparison spectrograms are empty or non-2D.
    """
    if (
        comparison.mel_a.ndim != 2
        or comparison.mel_b.ndim != 2
        or comparison.mel_a.size == 0
        or comparison.mel_b.size == 0
    ):
        raise ValueError("Comparison spectrograms must be non-empty 2-D arrays.")

    sr = comparison.sample_rate
    hop = comparison.hop_length
    fmax = sr / 2.0
    max_time = max(comparison.clip_a.duration_sec, comparison.clip_b.duration_sec, 1e-3)
    peak_amp = max(
        1.05,
        float(np.max(np.abs(comparison.clip_a.samples))) * 1.05,
        float(np.max(np.abs(comparison.clip_b.samples))) * 1.05,
    )
    vmin = min(float(np.min(comparison.mel_a)), float(np.min(comparison.mel_b)))
    vmax = max(float(np.max(comparison.mel_a)), float(np.max(comparison.mel_b)))
    if vmin == vmax:
        vmin -= 1.0

    fig = Figure(figsize=(12, 8.5), dpi=120)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2, squeeze=False)
    cols = [
        (comparison.stats_a, comparison.clip_a, comparison.mel_a, comparison.f0_a),
        (comparison.stats_b, comparison.clip_b, comparison.mel_b, comparison.f0_b),
    ]
    mel_mesh = None

    for col_idx, (stats, clip, mel_db, f0) in enumerate(cols):
        f0_txt = f"{stats.f0_median:.1f} Hz" if math.isfinite(stats.f0_median) else "unvoiced"
        t_wave = np.arange(clip.samples.shape[0], dtype=np.float64) / sr

        ax_w = axes[0, col_idx]
        ax_w.plot(t_wave, clip.samples, linewidth=0.7, color="#1f77b4")
        ax_w.set_title(f"{stats.label} (median F0: {f0_txt})")
        ax_w.set_xlim(0.0, max_time)
        ax_w.set_ylim(-peak_amp, peak_amp)
        ax_w.set_ylabel("Amplitude" if col_idx == 0 else "")
        ax_w.grid(True, alpha=0.3)

        ax_m = axes[1, col_idx]
        mel_mesh = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=hop,
            x_axis="time",
            y_axis="mel",
            fmax=fmax,
            vmin=vmin,
            vmax=vmax,
            ax=ax_m,
        )
        ax_m.set_xlim(0.0, max_time)
        ax_m.set_xlabel("")
        ax_m.set_ylabel("Freq (Hz, Mel)" if col_idx == 0 else "")

        ax_f = axes[2, col_idx]
        librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=hop,
            x_axis="time",
            y_axis="mel",
            fmax=fmax,
            vmin=vmin,
            vmax=vmax,
            ax=ax_f,
        )
        f0_times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
        ax_f.plot(f0_times, f0, color="#00e5ff", linewidth=1.8, label="F0 (pyin)")
        ax_f.set_xlim(0.0, max_time)
        ax_f.set_xlabel("Time (s)")
        ax_f.set_ylabel("Freq (Hz, Mel)" if col_idx == 0 else "")
        ax_f.legend(loc="upper right", fontsize=8)

    if mel_mesh is not None:
        fig.colorbar(mel_mesh, ax=axes[1:, :].ravel().tolist(), format="%+2.0f dB")
    fig.tight_layout()

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, format="png")
        plt.close(fig)
    return fig


def format_comparison_table(stats_a: VoiceStats, stats_b: VoiceStats) -> str:
    """Format a compact terminal table comparing pitch and duration statistics.

    Args:
        stats_a: Metrics for the first voice.
        stats_b: Metrics for the second voice.

    Returns:
        Formatted multi-line plain-text table.
    """
    header = "Voice | Median F0 (Hz) | F0 Range (Hz) | Duration (s) | Voiced (%)"
    sep = "-" * len(header)
    rows = [header, sep]
    for s in (stats_a, stats_b):
        med = f"{s.f0_median:.1f}" if math.isfinite(s.f0_median) else "n/a"
        rng = (
            f"{s.f0_min:.1f}-{s.f0_max:.1f}"
            if math.isfinite(s.f0_min) and math.isfinite(s.f0_max)
            else "n/a"
        )
        rows.append(
            f"{s.label} | {med} | {rng} | {s.duration_sec:.2f} | {s.voiced_fraction * 100.0:.1f}%"
        )
    return "\n".join(rows)
