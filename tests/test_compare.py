"""CPU-only unit tests for side-by-side voice comparison and compare.py CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voice_studio.compare import compare_voices, plot_voice_comparison

from compare import main, resolve_preset


def _write_wav(path: Path, freq_hz: float | None, *, sr: int = 16000, dur: float = 0.6) -> Path:
    n = int(round(sr * dur))
    if freq_hz is None:
        samples = np.zeros(n, dtype=np.float32)
    else:
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        samples = (0.5 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    sf.write(path, samples, sr, subtype="PCM_16")
    return path


def test_compare_voices_two_sines_f0_order_and_accuracy(tmp_path: Path) -> None:
    """Verify F0 median is within 5% for 120 Hz and 220 Hz sines in ascending order."""
    wav_120 = _write_wav(tmp_path / "low.wav", 120.0)
    wav_220 = _write_wav(tmp_path / "high.wav", 220.0)

    comp = compare_voices(wav_120, wav_220, label_a="low", label_b="high", sr=16000, n_mels=80)
    assert math.isclose(comp.stats_a.f0_median, 120.0, rel_tol=0.05)
    assert math.isclose(comp.stats_b.f0_median, 220.0, rel_tol=0.05)
    assert comp.stats_a.f0_median < comp.stats_b.f0_median
    assert comp.stats_a.voiced_fraction > 0.5 and comp.stats_b.voiced_fraction > 0.5


def test_compare_voices_silent_clip_no_crash(tmp_path: Path) -> None:
    """Verify a silence-only clip yields NaN F0, 0 voiced fraction, and plots cleanly."""
    wav_tone = _write_wav(tmp_path / "tone.wav", 220.0)
    wav_silent = _write_wav(tmp_path / "silent.wav", None)

    comp = compare_voices(wav_tone, wav_silent, label_a="tone", label_b="silent")
    assert comp.stats_b.voiced_fraction == 0.0
    assert math.isnan(comp.stats_b.f0_median)
    assert math.isnan(comp.stats_b.f0_mean)

    png_path = tmp_path / "silent_compare.png"
    plot_voice_comparison(comp, out_path=png_path)
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_compare_cli_writes_png_and_handles_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify compare.py writes a PNG, prints the F0 table, and returns 1 on missing file."""
    wav_a = _write_wav(tmp_path / "a.wav", 120.0)
    wav_b = _write_wav(tmp_path / "b.wav", 220.0)
    out_dir = tmp_path / "out"

    code = main([str(wav_a), str(wav_b), "--out", str(out_dir), "--label-a", "a", "--label-b", "b"])
    assert code == 0
    png = out_dir / "a_vs_b.png"
    assert png.is_file() and png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    stdout = capsys.readouterr().out
    assert "Median F0 (Hz)" in stdout and "a |" in stdout and "b |" in stdout

    assert main([str(tmp_path / "missing.wav"), str(wav_b), "--out", str(out_dir)]) == 1
    assert "Error:" in capsys.readouterr().err

    assert main([str(wav_a), str(wav_b), "--out", str(out_dir), "--n-mels", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_compare_rejects_empty_label_and_non_positive_sr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify empty labels and sr <= 0 raise ValueError and return CLI exit code 1."""
    wav_a = _write_wav(tmp_path / "a.wav", 120.0, dur=0.2)
    wav_b = _write_wav(tmp_path / "b.wav", 220.0, dur=0.2)
    out_dir = tmp_path / "bad_args"

    with pytest.raises(ValueError, match="label_a"):
        compare_voices(wav_a, wav_b, label_a="")
    with pytest.raises(ValueError, match="sr"):
        compare_voices(wav_a, wav_b, sr=0)

    assert main([str(wav_a), str(wav_b), "--out", str(out_dir), "--label-a", ""]) == 1
    assert "Error:" in capsys.readouterr().err
    assert main([str(wav_a), str(wav_b), "--out", str(out_dir), "--sr", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_compare_presets_mapping_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --preset gender/accent map to expected CMU ARCTIC speaker WAV paths."""
    arctic = tmp_path / "arctic"
    assert resolve_preset("gender", arctic) == (
        arctic / "slt" / "arctic_a0001.wav",
        arctic / "bdl" / "arctic_a0001.wav",
        "slt",
        "bdl",
    )
    assert resolve_preset("accent", arctic) == (
        arctic / "ksp" / "arctic_a0001.wav",
        arctic / "awb" / "arctic_a0001.wav",
        "ksp",
        "awb",
    )
    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_preset("invalid", arctic)

    (arctic / "ksp").mkdir(parents=True)
    (arctic / "awb").mkdir(parents=True)
    _write_wav(arctic / "ksp" / "arctic_a0001.wav", 125.0)
    _write_wav(arctic / "awb" / "arctic_a0001.wav", 145.0)
    out_dir = tmp_path / "preset_out"

    rc = main(["--preset", "accent", "--arctic-dir", str(arctic), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "ksp_vs_awb.png").is_file()
    stdout = capsys.readouterr().out
    assert "ksp |" in stdout and "awb |" in stdout
