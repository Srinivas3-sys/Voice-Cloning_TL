"""CPU-only unit tests for Day 16 server-side UI and CLI consent gates."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import clone as clone_cli
import gradio as gr
import numpy as np
import pytest
import soundfile as sf
from voice_studio.cloning import OUTPUT_SAMPLE_RATE, XTTSCloner
from voice_studio.ui import CONSENT_NOTICE_MD, build_app, run_clone


class _SpyBackend:
    def __init__(self) -> None:
        self.calls = 0

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del text, ref_wav, language
        self.calls += 1
        return np.zeros(int(0.3 * OUTPUT_SAMPLE_RATE), dtype=np.float32), OUTPUT_SAMPLE_RATE


def _write_ref(path: Path) -> Path:
    sr = 16000
    t = np.linspace(0.0, 5.5, int(sr * 5.5), endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


def test_ui_consent_notice_and_server_side_gate(tmp_path: Path) -> None:
    """Verify notice clearly states allowed/disallowed use and consent blocks backend calls."""
    lowered = CONSENT_NOTICE_MD.lower()
    assert "allowed:" in lowered and "not allowed:" in lowered
    assert "impersonating" in lowered and "commercial" in lowered

    demo = build_app()
    assert isinstance(demo, gr.Blocks)

    ref = _write_ref(tmp_path / "ref.wav")
    spy = _SpyBackend()
    fake = XTTSCloner(backend=spy, require_license=False, show_notice=False)

    with pytest.raises(gr.Error, match="consent"):
        run_clone(ref, "Blocked.", "en", False, False, fake, output_dir=tmp_path / "blocked")
    assert spy.calls == 0

    out_wav, _ = run_clone(
        ref, "Allowed.", "en", False, True, fake, output_dir=tmp_path / "allowed"
    )
    assert Path(out_wav).is_file() and spy.calls == 1


def test_cli_consent_gate_real_vs_fake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify real mode requires --i-have-consent before CPML/TTS; --fake bypasses it."""
    ref = _write_ref(tmp_path / "ref.wav")
    out_wav = tmp_path / "out.wav"
    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)

    rc_blocked = clone_cli.main(["--ref", str(ref), "--text", "Hi.", "--out", str(out_wav)])
    err_blocked = capsys.readouterr().err
    assert rc_blocked == 1 and "--i-have-consent" in err_blocked
    assert "TTS" not in sys.modules

    rc_consented = clone_cli.main(
        ["--ref", str(ref), "--text", "Hi.", "--out", str(out_wav), "--i-have-consent"]
    )
    err_consented = capsys.readouterr().err
    assert rc_consented == 1 and "CPML" in err_consented
    assert "TTS" not in sys.modules

    rc_fake = clone_cli.main(["--ref", str(ref), "--text", "Hi.", "--out", str(out_wav), "--fake"])
    assert rc_fake == 0 and out_wav.is_file()
