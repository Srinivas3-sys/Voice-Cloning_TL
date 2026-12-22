"""CPU-only tests for curated CMU ARCTIC samples, docs/NOTES.md tags, and make_samples.py."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "docs" / "samples"
NOTES_PATH = REPO_ROOT / "docs" / "NOTES.md"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import make_samples  # noqa: E402


def _write_tone(path: Path, *, dur: float, sr: int = 16000) -> Path:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


def test_curated_samples_cover_four_speakers_within_limits() -> None:
    """Verify docs/samples holds slt, bdl, ksp, awb under 2 MB total and 5-10 s each."""
    wavs = sorted(SAMPLES_DIR.glob("*.wav"))
    assert [w.name for w in wavs] == [
        "ref_awb.wav",
        "ref_bdl.wav",
        "ref_ksp.wav",
        "ref_slt.wav",
    ]
    total_bytes = sum(p.stat().st_size for p in wavs)
    assert total_bytes < 2 * 1024 * 1024

    for wav in wavs:
        info = sf.info(wav)
        assert info.samplerate == 16000 and info.channels == 1
        assert 5.0 <= info.duration <= 10.0


def test_notes_tag_evidence_levels() -> None:
    """Verify docs/NOTES.md includes [measured], [documented], and [unverified] tags."""
    text = NOTES_PATH.read_text(encoding="utf-8")
    for tag in ("[measured]", "[documented]", "[unverified]"):
        assert tag in text


def test_make_samples_concatenates_short_utts_and_writes_accent_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify default 4-speaker --fake run concatenates <5 s clips and writes accent CSV."""
    arctic = tmp_path / "arctic"
    for spk in make_samples.DEFAULT_SPEAKERS:
        spk_dir = arctic / spk
        spk_dir.mkdir(parents=True)
        _write_tone(spk_dir / "arctic_a0001.wav", dur=3.2)
        _write_tone(spk_dir / "arctic_a0002.wav", dur=3.4)

    out_dir = tmp_path / "generated"
    rc = make_samples.main(["--fake", "--arctic-dir", str(arctic), "--out-dir", str(out_dir)])
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "fake" and len(manifest["samples"]) == 4

    with (out_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert [r["speaker"] for r in rows] == ["slt", "bdl", "ksp", "awb"]
    assert [r["accent"] for r in rows] == [
        "US female",
        "US male",
        "Indian male",
        "Scottish male",
    ]
    assert all(r["concatenated"] == "True" for r in rows)
    assert all(5.0 <= float(r["ref_duration_sec"]) <= 10.0 for r in rows)

    for row in rows:
        info = sf.info(out_dir / row["sample_file"])
        assert info.samplerate == 24000 and info.channels == 1 and info.frames > 0

    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    rc_real = make_samples.main(
        ["--real", "--arctic-dir", str(arctic), "--out-dir", str(tmp_path / "real")]
    )
    err = capsys.readouterr().err
    assert rc_real == 1 and "CPML" in err and "TTS" not in sys.modules
