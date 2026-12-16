"""CPU-only unit tests for the analyze.py Week 1 milestone CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from analyze import main


def _write_wav(path: Path, *, sr: int = 16000, channels: int = 1, dur: float = 0.4) -> Path:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    mono = (0.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    data = mono if channels == 1 else np.column_stack([mono, 0.4 * mono])
    sf.write(path, data, sr, subtype="PCM_16")
    return path


def test_analyze_cli_writes_three_plots(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify analyze.py generates waveform, FFT, and Mel PNGs and prints a summary."""
    wav = _write_wav(tmp_path / "sample.wav", sr=16000, channels=1)
    out_dir = tmp_path / "plots"

    code = main(
        [str(wav), "--out", str(out_dir), "--n-mels", "64", "--n-fft", "1024", "--hop", "256"]
    )
    assert code == 0

    for suffix in ("waveform", "spectrum", "mel"):
        png = out_dir / f"sample_{suffix}.png"
        assert png.is_file() and png.stat().st_size > 0
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    stdout = capsys.readouterr().out
    assert "duration=" in stdout and "sample_rate=16000" in stdout and "dominant_freq=" in stdout


def test_analyze_cli_handles_missing_and_invalid_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify missing or unreadable inputs exit cleanly with code 1 and an error message."""
    assert main([str(tmp_path / "does_not_exist.wav"), "--out", str(tmp_path / "out")]) == 1
    assert "Error:" in capsys.readouterr().err

    bad = tmp_path / "garbage.wav"
    bad.write_bytes(b"not a valid wav")
    assert main([str(bad), "--out", str(tmp_path / "out")]) == 1
    assert "Error:" in capsys.readouterr().err


def test_analyze_cli_stereo_and_resample(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify stereo WAVs with --mono-mix and --sr resampling produce all 3 plots."""
    wav = _write_wav(tmp_path / "stereo_clip.wav", sr=22050, channels=2)
    out_dir = tmp_path / "stereo_out"

    code = main([str(wav), "--out", str(out_dir), "--mono-mix", "--sr", "16000"])
    assert code == 0

    for suffix in ("waveform", "spectrum", "mel"):
        assert (out_dir / f"stereo_clip_{suffix}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    stdout = capsys.readouterr().out
    assert "sample_rate=16000 Hz" in stdout and "channels=2" in stdout


def test_analyze_cli_bad_numeric_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify invalid --hop/--n-fft/--n-mels flags exit with code 1 and a clear message."""
    wav = _write_wav(tmp_path / "tone.wav", sr=16000, channels=1)
    out_dir = tmp_path / "bad_flags"

    assert main([str(wav), "--out", str(out_dir), "--hop", "4096", "--n-fft", "512"]) == 1
    assert "Error:" in capsys.readouterr().err

    assert main([str(wav), "--out", str(out_dir), "--n-mels", "0"]) == 1
    assert "Error:" in capsys.readouterr().err
