"""CPU-only tests for curated demo samples, docs/NOTES.md tags, and make_samples.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "docs" / "samples"
NOTES_PATH = REPO_ROOT / "docs" / "NOTES.md"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import make_samples  # noqa: E402


def test_curated_samples_respect_count_size_and_duration_limits() -> None:
    """Verify docs/samples holds 1..4 readable WAVs under 2 MB total and <= 10 s each."""
    wavs = sorted(SAMPLES_DIR.glob("*.wav"))
    assert 1 <= len(wavs) <= 4

    total_bytes = sum(p.stat().st_size for p in wavs)
    assert total_bytes < 2 * 1024 * 1024

    for wav in wavs:
        info = sf.info(wav)
        assert info.frames > 0
        assert info.duration <= 10.0


def test_notes_tag_evidence_levels() -> None:
    """Verify docs/NOTES.md includes [measured], [documented], and [unverified] tags."""
    text = NOTES_PATH.read_text(encoding="utf-8")
    for tag in ("[measured]", "[documented]", "[unverified]"):
        assert tag in text


def test_make_samples_fake_and_real_license_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --fake writes 24 kHz WAVs + manifest and --real refuses without CPML env var."""
    ref = SAMPLES_DIR / "ref_slt.wav"
    out_dir = tmp_path / "generated"

    rc = make_samples.main(["--fake", "--ref", str(ref), "--out-dir", str(out_dir)])
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "fake" and len(manifest["samples"]) == 3
    for entry in manifest["samples"]:
        info = sf.info(out_dir / entry["file"])
        assert info.samplerate == 24000 and info.channels == 1 and info.frames > 0

    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    rc_real = make_samples.main(["--real", "--ref", str(ref), "--out-dir", str(tmp_path / "real")])
    err = capsys.readouterr().err
    assert rc_real == 1
    assert "CPML" in err
    assert "TTS" not in sys.modules
