"""CPU-only unit tests for the lazy XTTS v2 voice cloning wrapper."""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import voice_studio.cloning as cloning_mod
from voice_studio.cloning import (
    CPML_NOTICE,
    MAX_TEXT_CHARS,
    OUTPUT_SAMPLE_RATE,
    XTTSCloner,
)


def _write_wav(
    path: Path,
    *,
    sr: int = 16000,
    dur: float = 6.0,
    amp: float = 0.4,
    channels: int = 1,
) -> Path:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    mono = (amp * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    data = mono if channels == 1 else np.column_stack([mono, 0.5 * mono])
    sf.write(path, data, sr, subtype="PCM_16")
    return path


class _FakeBackend:
    def __init__(self, *, out_sr: int = 24000, amp: float = 0.5) -> None:
        self.calls: list[tuple[str, int, int, str]] = []
        self.out_sr = out_sr
        self.amp = amp

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        info = sf.info(ref_wav)
        self.calls.append((text, info.samplerate, info.channels, language))
        t = np.linspace(0.0, 0.25, int(round(self.out_sr * 0.25)), endpoint=False)
        audio = (self.amp * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        return audio, self.out_sr


def test_cloner_lazy_load_single_instance_and_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify no TTS import/backend call at init and single-instance caching on synthesize."""
    assert "TTS" not in sys.modules
    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    ref = _write_wav(tmp_path / "ref.wav", sr=16000, dur=6.0, channels=2)

    backend = _FakeBackend()
    loads = 0

    def _factory() -> _FakeBackend:
        nonlocal loads
        loads += 1
        return backend

    cloner = XTTSCloner(backend=_factory)
    assert loads == 0

    audio1, sr1 = cloner.synthesize("Hello world.", ref, language="en")
    out1 = capsys.readouterr().out
    assert loads == 1
    assert CPML_NOTICE in out1
    assert sr1 == OUTPUT_SAMPLE_RATE == 24000
    assert audio1.ndim == 1 and audio1.dtype == np.float32 and audio1.size > 0
    assert backend.calls == [("Hello world.", 22050, 1, "en")]

    audio2, sr2 = cloner.synthesize("Second line.", ref)
    out2 = capsys.readouterr().out
    assert loads == 1
    assert out2 == ""
    assert sr2 == 24000 and audio2.size > 0


def test_cloner_license_and_text_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify missing CPML acceptance, empty text, and bad language raise cleanly."""
    ref = _write_wav(tmp_path / "ref.wav", dur=6.0)
    cloner = XTTSCloner(backend=lambda: pytest.fail("backend must not load on error"))

    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    with pytest.raises(RuntimeError, match="CPML"):
        cloner.synthesize("Hello.", ref)

    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    for bad_text in ("", "   "):
        with pytest.raises(ValueError, match="text"):
            cloner.synthesize(bad_text, ref)
    with pytest.raises(ValueError, match="language"):
        cloner.synthesize("Hello.", ref, language="")
    with pytest.raises(ValueError, match="language"):
        cloner.synthesize("Hello.", ref, language=123)  # type: ignore[arg-type]


def test_cloner_reference_validation_errors_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing, <3s, silent, clipped errors and outside 5-10s warnings."""
    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    guarded = XTTSCloner(backend=lambda: pytest.fail("backend must not load on invalid ref"))

    with pytest.raises(FileNotFoundError):
        guarded.synthesize("Hi.", tmp_path / "missing.wav")

    short_ref = _write_wav(tmp_path / "short.wav", dur=2.0)
    with pytest.raises(ValueError, match="too short"):
        guarded.synthesize("Hi.", short_ref)

    silent_ref = _write_wav(tmp_path / "silent.wav", dur=6.0, amp=0.0)
    with pytest.raises(ValueError, match="silent"):
        guarded.synthesize("Hi.", silent_ref)

    clipped_path = tmp_path / "clipped.wav"
    sf.write(clipped_path, np.ones(16000 * 6, dtype=np.float32), 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="clipped"):
        guarded.synthesize("Hi.", clipped_path)

    cloner = XTTSCloner(backend=_FakeBackend(out_sr=16000, amp=1.5))
    warn_short = _write_wav(tmp_path / "warn_4s.wav", dur=4.0)
    with pytest.warns(UserWarning, match="5-10s"):
        audio, sr = cloner.synthesize("Short reference ok.", warn_short)
    assert sr == 24000 and float(np.max(np.abs(audio))) <= cloning_mod.PEAK_LIMIT + 1e-6

    warn_long = _write_wav(tmp_path / "warn_11s.wav", dur=11.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        audio_long, sr_long = cloner.synthesize("Long reference ok.", warn_long)
    assert any("5-10s" in str(w.message) for w in caught)
    assert sr_long == 24000 and audio_long.dtype == np.float32


def test_cloner_passes_temp_mono_resampled_ref_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify resampled/downmixed ref is passed via a cleaned temp WAV, never raw stereo path."""
    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    sr = 16000
    t = np.linspace(0.0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    ch0 = (0.4 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    stereo = np.column_stack([ch0, np.zeros_like(ch0)])
    orig_ref = tmp_path / "stereo_16k.wav"
    sf.write(orig_ref, stereo, sr, subtype="PCM_16")

    seen: dict[str, object] = {}

    class _InspectBackend:
        def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
            del text, language
            seen["path"] = ref_wav
            seen["exists_during_call"] = ref_wav.is_file()
            data, got_sr = sf.read(ref_wav, dtype="float32")
            seen["sr"] = got_sr
            seen["ndim"] = data.ndim
            seen["rms"] = float(np.sqrt(np.mean(np.square(data))))
            return np.zeros(2400, dtype=np.float32), 24000

    cloner = XTTSCloner(backend=_InspectBackend())
    cloner.synthesize("Hello.", orig_ref)

    temp_path = seen["path"]
    assert isinstance(temp_path, Path) and temp_path != orig_ref
    assert seen["exists_during_call"] is True
    assert not temp_path.exists()
    assert seen["sr"] == 22050 and seen["ndim"] == 1
    expected_rms = float(np.sqrt(np.mean(np.square(0.5 * ch0))))
    assert math.isclose(float(seen["rms"]), expected_rms, rel_tol=0.05)


def test_cloner_rejects_non_finite_ref_and_warns_on_long_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify NaN/Inf reference clips raise ValueError and >250 char text emits UserWarning."""
    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    nan_ref = tmp_path / "nan.wav"
    bad = np.full(16000 * 6, 0.2, dtype=np.float32)
    bad[100] = np.nan
    sf.write(nan_ref, bad, 16000, subtype="FLOAT")

    guarded = XTTSCloner(backend=lambda: pytest.fail("backend must not load on NaN ref"))
    with pytest.raises(ValueError, match="non-finite"):
        guarded.synthesize("Hello.", nan_ref)

    valid_ref = _write_wav(tmp_path / "valid.wav", dur=6.0)
    cloner = XTTSCloner(backend=_FakeBackend())
    long_text = "a " * (MAX_TEXT_CHARS // 2 + 5)
    with pytest.warns(UserWarning, match=str(MAX_TEXT_CHARS)):
        audio, sr = cloner.synthesize(long_text, valid_ref)
    assert sr == 24000 and audio.dtype == np.float32


def test_cloner_normalizes_list_tensor_and_stereo_backend_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify list, tensor-like, and 2-D stereo backend outputs normalize to 1-D float32 mono."""
    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    ref = _write_wav(tmp_path / "ref.wav", dur=6.0)
    n_samples = 1200

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _MultiTypeBackend:
        def __init__(self, payload: object) -> None:
            self._payload = payload

        def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[object, int]:
            del text, ref_wav, language
            return self._payload, 24000

    list_out, sr_list = XTTSCloner(backend=_MultiTypeBackend([0.25] * n_samples)).synthesize(
        "List.", ref
    )
    assert sr_list == 24000 and list_out.shape == (n_samples,) and list_out.dtype == np.float32

    tensor_arr = np.full(n_samples, 0.3, dtype=np.float64)
    tensor_out, sr_tensor = XTTSCloner(
        backend=_MultiTypeBackend(_FakeTensor(tensor_arr))
    ).synthesize("Tensor.", ref)
    assert sr_tensor == 24000 and tensor_out.shape == (n_samples,)
    assert tensor_out.dtype == np.float32

    stereo_out = np.column_stack([np.full(n_samples, 0.4), np.full(n_samples, 0.2)])
    downmixed, sr_stereo = XTTSCloner(backend=_MultiTypeBackend(stereo_out)).synthesize(
        "Stereo.", ref
    )
    assert sr_stereo == 24000 and downmixed.shape == (n_samples,)
    assert np.allclose(downmixed, 0.3, atol=1e-5)
