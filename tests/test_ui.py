"""CPU-only unit tests for the Gradio 6.x UI skeleton and consent/input guards."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
import soundfile as sf
from voice_studio.cloning import OUTPUT_SAMPLE_RATE, XTTSCloner
from voice_studio.ui import build_app, run_clone


class _FakeUIBackend:
    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del text, ref_wav, language
        n = int(0.5 * OUTPUT_SAMPLE_RATE)
        t = np.linspace(0.0, 0.5, n, endpoint=False, dtype=np.float32)
        return (0.25 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32), OUTPUT_SAMPLE_RATE


def _write_ref(path: Path) -> Path:
    sr = 16000
    t = np.linspace(0.0, 5.5, int(sr * 5.5), endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


def test_build_app_lazy_and_no_xtts_import() -> None:
    """Verify build_app constructs a Gradio Blocks UI without importing TTS or torch."""
    demo = build_app()
    assert isinstance(demo, gr.Blocks)
    assert "TTS" not in sys.modules

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, voice_studio.ui as ui; "
                "ui.build_app(); "
                "assert 'TTS' not in sys.modules and 'torch' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr


def test_run_clone_validation_guards(tmp_path: Path) -> None:
    """Verify consent-off, empty text, and missing ref raise gr.Error before synthesis."""
    ref = _write_ref(tmp_path / "ref.wav")
    fake = XTTSCloner(backend=_FakeUIBackend(), require_license=False, show_notice=False)

    with pytest.raises(gr.Error, match="consent"):
        run_clone(ref, "Hello.", "en", False, False, fake, output_dir=tmp_path)
    with pytest.raises(gr.Error, match="non-empty"):
        run_clone(ref, "   ", "en", False, True, fake, output_dir=tmp_path)
    with pytest.raises(gr.Error, match="reference"):
        run_clone(None, "Hello.", "en", False, True, fake, output_dir=tmp_path)


def test_run_clone_success_writes_24khz_wav(tmp_path: Path) -> None:
    """Verify valid inputs with consent produce a readable 24 kHz mono WAV and status."""
    ref = _write_ref(tmp_path / "ref.wav")
    fake = XTTSCloner(backend=_FakeUIBackend(), require_license=False, show_notice=False)
    out_dir = tmp_path / "ui_out"

    out_path, status = run_clone(ref, "Hello studio.", "en", False, True, fake, output_dir=out_dir)
    wav = Path(out_path)
    assert wav.is_file()
    info = sf.info(wav)
    assert info.samplerate == 24000 and info.channels == 1 and info.frames > 0
    assert "24000 Hz" in status and "denoise=off" in status
