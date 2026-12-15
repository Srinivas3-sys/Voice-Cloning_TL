"""CPU-only unit tests for WAV loading and waveform plotting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from matplotlib.figure import Figure
from voice_studio.audio import AudioClip, load_audio, main, plot_waveform


def _write_sine(
    path: Path,
    *,
    sr: int = 16000,
    duration: float = 0.5,
    channels: int = 1,
    amp: float = 0.5,
) -> Path:
    t = np.linspace(0.0, duration, int(round(sr * duration)), endpoint=False, dtype=np.float32)
    mono = (amp * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    data = mono if channels == 1 else np.column_stack([mono, 0.5 * mono])
    sf.write(path, data, sr, subtype="PCM_16")
    return path


def test_load_audio_mono_and_duration(tmp_path: Path) -> None:
    """Verify loading a mono WAV returns 1-D float32 samples with accurate metadata."""
    wav = _write_sine(tmp_path / "mono.wav", sr=16000, duration=0.5, channels=1)
    clip = load_audio(wav)

    assert isinstance(clip, AudioClip)
    assert clip.sample_rate == 16000
    assert clip.channels == 1
    assert clip.samples.ndim == 1
    assert clip.samples.dtype == np.float32
    assert math.isclose(clip.duration_sec, 0.5, abs_tol=1e-3)


def test_load_audio_stereo_downmix_and_resample(tmp_path: Path) -> None:
    """Verify stereo downmixing, mono=False retention, and target_sr resampling."""
    wav = _write_sine(tmp_path / "stereo.wav", sr=16000, duration=0.5, channels=2)

    downmixed = load_audio(wav, target_sr=22050, mono=True)
    assert downmixed.channels == 2
    assert downmixed.sample_rate == 22050
    assert downmixed.samples.ndim == 1
    assert math.isclose(downmixed.duration_sec, 0.5, abs_tol=1e-3)

    stereo = load_audio(wav, target_sr=8000, mono=False)
    assert stereo.channels == 2
    assert stereo.sample_rate == 8000
    assert stereo.samples.ndim == 2
    assert stereo.samples.shape[1] == 2


def test_load_audio_validation_errors(tmp_path: Path) -> None:
    """Verify missing files, empty WAVs, and invalid target_sr raise clean errors."""
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")

    empty_wav = tmp_path / "empty.wav"
    sf.write(empty_wav, np.zeros((0, 1), dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="empty"):
        load_audio(empty_wav)

    nan_wav = tmp_path / "nan.wav"
    sf.write(nan_wav, np.array([0.1, np.nan, 0.2], dtype=np.float32), 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="non-finite"):
        load_audio(nan_wav)

    for bad_name, content in [("notes.txt", b"not audio"), ("bad.wav", b"RIFFgarbage")]:
        bad_file = tmp_path / bad_name
        bad_file.write_bytes(content)
        with pytest.raises(ValueError, match="Not a readable audio file"):
            load_audio(bad_file)

    valid_wav = _write_sine(tmp_path / "ok.wav")
    for bad_sr in (0, -16000, True):
        with pytest.raises(ValueError, match="target_sr"):
            load_audio(valid_wav, target_sr=bad_sr)


def test_plot_waveform_writes_png_and_cli_works(tmp_path: Path) -> None:
    """Verify plot_waveform and the CLI save a valid PNG file."""
    wav = _write_sine(tmp_path / "tone.wav", sr=22050, duration=0.4)
    clip = load_audio(wav)

    png_path = tmp_path / "nested" / "wave.png"
    saved = plot_waveform(clip, png_path, title="Test Tone")
    assert saved == png_path
    assert saved.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    stereo_wav = _write_sine(tmp_path / "stereo_plot.wav", sr=16000, duration=0.2, channels=2)
    stereo_png = plot_waveform(load_audio(stereo_wav, mono=False), tmp_path / "stereo.png")
    assert stereo_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    cli_png = tmp_path / "cli_wave.png"
    exit_code = main([str(wav), "--out", str(cli_png), "--sr", "16000"])
    assert exit_code == 0
    assert cli_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    bad_clips = [
        (AudioClip(np.array([], dtype=np.float32), 16000, 0.0, 1), "empty"),
        (AudioClip(np.array(0.5, dtype=np.float32), 16000, 0.0, 1), "1-D or 2-D"),
        (AudioClip(np.array([0.1, np.nan], dtype=np.float32), 16000, 0.1, 1), "non-finite"),
        (AudioClip(np.array([0.1, 0.2], dtype=np.float32), 0, 0.1, 1), "sample_rate"),
    ]
    for bad_clip, pattern in bad_clips:
        with pytest.raises(ValueError, match=pattern):
            plot_waveform(bad_clip, cli_png)


def test_plot_waveform_silent_clip_finite_ylimits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify silent (all-zeros) clips plot cleanly with no NaN and finite y-limits."""
    seen_axes = []
    orig_add_subplot = Figure.add_subplot

    def _spy(self: Figure, *args: object, **kwargs: object) -> object:
        ax = orig_add_subplot(self, *args, **kwargs)
        seen_axes.append(ax)
        return ax

    monkeypatch.setattr(Figure, "add_subplot", _spy)
    silent = AudioClip(np.zeros(1600, dtype=np.float32), 16000, 0.1, 1)
    out_png = plot_waveform(silent, tmp_path / "silent.png")

    assert out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(seen_axes) == 1
    ymin, ymax = seen_axes[0].get_ylim()
    assert math.isfinite(ymin) and math.isfinite(ymax) and ymin < 0 < ymax
    ydata = seen_axes[0].lines[0].get_ydata()
    assert np.all(np.isfinite(ydata)) and np.all(ydata == 0.0)
