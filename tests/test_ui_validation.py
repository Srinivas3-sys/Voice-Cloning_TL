"""CPU-only unit tests for Day 14 Gradio input validation and >15 s auto-trimming."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from voice_studio.cloning import OUTPUT_SAMPLE_RATE, XTTSCloner
from voice_studio.ui import prepare_trimmed_reference, run_clone, validate_inputs


def _write_wav(path: Path, *, dur: float, sr: int = 16000, amp: float = 0.3) -> Path:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


class _RecordingBackend:
    def __init__(self) -> None:
        self.ref_durations: list[float] = []

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del text, language
        self.ref_durations.append(float(sf.info(ref_wav).duration))
        return np.full(int(0.4 * OUTPUT_SAMPLE_RATE), 0.2, dtype=np.float32), OUTPUT_SAMPLE_RATE


def test_validate_inputs_clean_and_warnings(tmp_path: Path) -> None:
    """Verify clean clip with GPU has zero issues; long text and no-GPU emit warnings."""
    ref = _write_wav(tmp_path / "clean_6s.wav", dur=6.0)
    assert validate_inputs(ref, "Hello world.", consent=True, gpu_available=True) == []

    long_text = "word " * 70
    issues = validate_inputs(ref, long_text, consent=True, gpu_available=False)
    assert all(i.level == "warning" for i in issues)
    joined = " ".join(i.message.lower() for i in issues)
    assert "split" in joined and "cpu" in joined and "gpu" in joined


def test_validate_inputs_errors_cover_all_bad_references(tmp_path: Path) -> None:
    """Verify empty text, missing, unreadable, short, silent, and clipped clips report errors."""
    clean = _write_wav(tmp_path / "clean.wav", dur=6.0)
    short = _write_wav(tmp_path / "short.wav", dur=2.0)
    silent = _write_wav(tmp_path / "silent.wav", dur=6.0, amp=0.0)
    clipped = tmp_path / "clipped.wav"
    sf.write(clipped, np.ones(16000 * 6, dtype=np.float32), 16000, subtype="FLOAT")
    unreadable = tmp_path / "garbage.wav"
    unreadable.write_bytes(b"not a real wav file")

    for ref, text, match in (
        (clean, "   ", "non-empty"),
        (None, "Hi.", "reference"),
        (tmp_path / "missing.wav", "Hi.", "not found"),
        (short, "Hi.", "too short"),
        (silent, "Hi.", "silent"),
        (clipped, "Hi.", "clipped"),
        (unreadable, "Hi.", "not a readable"),
    ):
        issues = validate_inputs(ref, text, consent=True, gpu_available=True)
        errs = [i for i in issues if i.level == "error"]
        assert errs, f"Expected error for {ref}, {text!r}"
        assert match in " ".join(i.message.lower() for i in errs)


def test_long_reference_warns_and_trims_to_10s_in_run_clone(tmp_path: Path) -> None:
    """Verify >15 s clip warns and auto-trims to 10 s inside run_clone."""
    long_ref = _write_wav(tmp_path / "long_18s.wav", dur=18.0)
    issues = validate_inputs(long_ref, "Trim test.", consent=True, gpu_available=True)
    assert any(i.level == "warning" and "trim" in i.message.lower() for i in issues)

    trimmed, did_trim = prepare_trimmed_reference(long_ref, tmp_path / "trim_only")
    assert did_trim is True
    assert math.isclose(sf.info(trimmed).duration, 10.0, abs_tol=0.05)

    backend = _RecordingBackend()
    fake = XTTSCloner(backend=backend, require_license=False, show_notice=False)
    out_wav, status = run_clone(
        long_ref, "Trim test.", "en", False, True, fake, output_dir=tmp_path / "out"
    )
    assert Path(out_wav).is_file()
    assert "trimmed" in status.lower()
    assert len(backend.ref_durations) == 1
    assert math.isclose(backend.ref_durations[0], 10.0, abs_tol=0.05)
