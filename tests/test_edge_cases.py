"""Focused CPU edge-case tests added during Day 18 cleanup."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import app as app_cli
import numpy as np
import pytest
import soundfile as sf
from voice_studio.provenance import add_audible_chime, read_wav_tags, tag_wav
from voice_studio.spectrogram import compute_mel_spectrogram

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import make_samples  # noqa: E402


def _write_ref(path: Path, *, dur: float = 5.5, sr: int = 16000) -> Path:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


def test_app_cli_rejects_out_of_range_ports(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify app.py fails cleanly on invalid TCP port values without launching Gradio."""
    for bad_port in ("0", "70000", "-5"):
        assert app_cli.main(["--port", bad_port, "--fake"]) == 1
        assert "Error:" in capsys.readouterr().err


def test_provenance_edge_cases(tmp_path: Path) -> None:
    """Verify missing/unreadable WAVs and bad chime parameters raise clear errors."""
    missing = tmp_path / "missing.wav"
    with pytest.raises(FileNotFoundError):
        tag_wav(missing)
    with pytest.raises(FileNotFoundError):
        read_wav_tags(missing)

    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not-a-wav")
    with pytest.raises(ValueError, match="readable WAV"):
        tag_wav(garbage)

    audio = np.zeros(400, dtype=np.float32)
    with pytest.raises(ValueError, match="Nyquist"):
        add_audible_chime(audio, 16000, freq_hz=8000.0)
    with pytest.raises(ValueError, match="duration_sec"):
        add_audible_chime(audio, 16000, duration_sec=0.0)
    with pytest.raises(ValueError, match="bool"):
        add_audible_chime(audio, 16000, enabled="yes")  # type: ignore[arg-type]


def test_spectrogram_nyquist_and_parameter_bounds() -> None:
    """Verify compute_mel_spectrogram rejects Nyquist, fmin/fmax, hop, and non-finite errors."""
    sig = np.zeros(2048, dtype=np.float32)
    with pytest.raises(ValueError, match="Nyquist"):
        compute_mel_spectrogram(sig, 16000, fmax=9000.0)
    with pytest.raises(ValueError, match="greater than fmin"):
        compute_mel_spectrogram(sig, 16000, fmin=500.0, fmax=500.0)
    with pytest.raises(ValueError, match="hop_length"):
        compute_mel_spectrogram(sig, 16000, n_fft=512, hop_length=1024)
    bad = sig.copy()
    bad[0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        compute_mel_spectrogram(bad, 16000)


def test_make_samples_custom_single_ref_mode(tmp_path: Path) -> None:
    """Verify --ref single-clip mode writes accent='custom' row in results.csv."""
    ref = _write_ref(tmp_path / "my_voice.wav")
    out_dir = tmp_path / "single"
    assert make_samples.main(["--fake", "--ref", str(ref), "--out-dir", str(out_dir)]) == 0
    with (out_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["speaker"] == "my_voice"
    assert rows[0]["accent"] == "custom"
