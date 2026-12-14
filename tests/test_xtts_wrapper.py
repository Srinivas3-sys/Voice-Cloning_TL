"""CPU-only behavioral tests for the lazy-loading XTTS v2 wrapper."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from voice_cloning_tl.models import (
    CPML_NOTICE,
    DEFAULT_XTTS_MODEL,
    SynthesisResult,
    TTSBackend,
    XTTSWrapper,
)


class _FakeBackend:
    def __init__(self, *, write_peak: float | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.write_peak = write_peak

    def tts_to_file(
        self, *, text: str, speaker_wav: str | list[str], language: str, file_path: str
    ) -> str:
        self.calls.append(
            {"text": text, "speaker_wav": speaker_wav, "language": language, "file_path": file_path}
        )
        if self.write_peak is not None:
            t = np.linspace(0.0, 0.05, 1200, endpoint=False)
            sf.write(file_path, self.write_peak * np.sin(2.0 * np.pi * 440.0 * t), 24000)
        return file_path


def _dummy_wav(path: Path) -> Path:
    sf.write(path, np.zeros(240, dtype=np.float32), 24000)
    return path


def test_lazy_load_cpml_notice_and_clean_env(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "TTS", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    env_before = os.environ.copy()
    ref = _dummy_wav(tmp_path / "ref.wav")
    factory_calls: list[tuple[str, str]] = []
    backend = _FakeBackend()

    def factory(model_name: str, device: str) -> TTSBackend:
        factory_calls.append((model_name, device))
        return backend

    wrapper = XTTSWrapper(device="auto", backend_factory=factory)
    assert factory_calls == [] and capsys.readouterr().out == ""

    wrapper.synthesize("First line.", ref, tmp_path / "out1.wav")
    wrapper.synthesize("Second line.", ref, tmp_path / "out2.wav")

    assert factory_calls == [(DEFAULT_XTTS_MODEL, "cpu")]
    assert len(backend.calls) == 2
    out = capsys.readouterr().out
    assert CPML_NOTICE in out and out.count(CPML_NOTICE) == 1
    assert os.environ == env_before


def test_single_and_multi_clip_synthesis_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    ref1, ref2 = _dummy_wav(tmp_path / "ref1.wav"), _dummy_wav(tmp_path / "ref2.wav")
    backend = _FakeBackend()
    wrapper = XTTSWrapper(device="cpu", backend_factory=lambda _m, _d: backend)

    out1 = tmp_path / "nested" / "single.wav"
    res1 = wrapper.synthesize("Hello world.", ref1, out1)
    assert isinstance(res1, SynthesisResult) and out1.parent.is_dir()
    assert res1.output_path == out1 and res1.text == "Hello world."
    assert res1.speaker_wav == (ref1,) and res1.language == "en"
    assert res1.device == "cpu" and res1.elapsed_sec >= 0.0
    assert backend.calls[0]["speaker_wav"] == str(ref1)

    res2 = wrapper.synthesize("Bonjour.", [ref1, ref2], tmp_path / "multi.wav", language="fr")
    assert res2.speaker_wav == (ref1, ref2) and res2.language == "fr"
    assert backend.calls[1]["speaker_wav"] == [str(ref1), str(ref2)]


def test_peak_limit_guard_rescales_hot_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    ref = _dummy_wav(tmp_path / "ref.wav")

    guarded_out = tmp_path / "guarded.wav"
    XTTSWrapper(backend_factory=lambda _m, _d: _FakeBackend(write_peak=1.0)).synthesize(
        "Peak test.", ref, guarded_out
    )
    peak = float(np.max(np.abs(sf.read(guarded_out)[0])))
    assert 0.95 < peak <= 0.98

    raw_out = tmp_path / "unbounded.wav"
    XTTSWrapper(
        backend_factory=lambda _m, _d: _FakeBackend(write_peak=1.0), peak_limit=None
    ).synthesize("Peak test.", ref, raw_out)
    assert float(np.max(np.abs(sf.read(raw_out)[0]))) > 0.98


def test_validation_errors_do_not_load_backend(tmp_path: Path) -> None:
    ref = _dummy_wav(tmp_path / "ref.wav")
    loaded = False

    def factory(_m: str, _d: str) -> TTSBackend:
        nonlocal loaded
        loaded = True
        return _FakeBackend()

    wrapper = XTTSWrapper(backend_factory=factory)
    for bad_text in ("", "   "):
        with pytest.raises(ValueError):
            wrapper.synthesize(bad_text, ref, tmp_path / "out.wav")
    with pytest.raises(FileNotFoundError):
        wrapper.synthesize("Valid text.", tmp_path / "missing.wav", tmp_path / "out.wav")
    with pytest.raises(FileNotFoundError):
        wrapper.synthesize("Valid text.", [ref, tmp_path / "missing.wav"], tmp_path / "out.wav")
    with pytest.raises(ValueError):
        wrapper.synthesize("Valid text.", [], tmp_path / "out.wav")
    assert loaded is False
