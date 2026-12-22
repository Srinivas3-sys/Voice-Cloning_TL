"""Offline unit tests for scripts/fetch_arctic.py (zero network access)."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.fetch_arctic import (  # noqa: E402
    build_utterance_url,
    fetch_utterances,
    validate_arctic_wav,
)


def _wav_bytes(*, sr: int = 16000, dur: float = 2.0, channels: int = 1) -> bytes:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    mono = (0.3 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    data = mono if channels == 1 else np.column_stack([mono, mono])
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, payload: bytes, *, content_length: int | None = None) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = {} if content_length is None else {"Content-Length": str(content_length)}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        del args


def test_build_utterance_url_and_rejects_bad_ids() -> None:
    """Verify exact official URL format and reject traversal/tarball/invalid ids."""
    assert build_utterance_url("slt", "a0001") == (
        "http://festvox.org/cmu_arctic/cmu_arctic/cmu_us_slt_arctic/wav/arctic_a0001.wav"
    )
    assert build_utterance_url("KSP", "arctic_a0002") == (
        "http://festvox.org/cmu_arctic/cmu_arctic/cmu_us_ksp_arctic/wav/arctic_a0002.wav"
    )
    for bad_spk in ("../etc", "slt.tar", "123", ""):
        with pytest.raises(ValueError, match="speaker"):
            build_utterance_url(bad_spk, "a0001")
    for bad_utt in ("a0001.tar.bz2", "../a0001", "x9999", ""):
        with pytest.raises(ValueError, match="utterance"):
            build_utterance_url("slt", bad_utt)


def test_validate_arctic_wav_accepts_valid_and_rejects_bad(tmp_path: Path) -> None:
    """Verify 16 kHz mono 1-10 s passes; wrong SR, stereo, short, long, HTML fail."""
    good = tmp_path / "good.wav"
    good.write_bytes(_wav_bytes(sr=16000, dur=2.5, channels=1))
    assert validate_arctic_wav(good) == (16000, 1, 2.5)

    for name, payload in (
        ("wrong_sr.wav", _wav_bytes(sr=22050, dur=2.0)),
        ("stereo.wav", _wav_bytes(sr=16000, dur=2.0, channels=2)),
        ("too_short.wav", _wav_bytes(sr=16000, dur=0.3)),
        ("too_long.wav", _wav_bytes(sr=16000, dur=12.0)),
        ("html.wav", b"<html>404 Not Found</html>"),
    ):
        bad = tmp_path / name
        bad.write_bytes(payload)
        with pytest.raises(ValueError):
            validate_arctic_wav(bad)


def test_fetch_utterances_skips_existing_and_enforces_cap(tmp_path: Path) -> None:
    """Verify existing valid WAVs are skipped and exceeding max_bytes removes temp file."""
    valid_payload = _wav_bytes(sr=16000, dur=2.0, channels=1)
    calls: list[str] = []

    def _opener(url: str, timeout: float) -> _FakeResponse:
        del timeout
        calls.append(url)
        return _FakeResponse(valid_payload, content_length=len(valid_payload))

    out_dir = tmp_path / "arctic"
    saved = fetch_utterances(["slt"], ["a0001"], out_dir, max_bytes=200_000, opener=_opener)
    assert len(saved) == 1 and len(calls) == 1

    saved_again = fetch_utterances(["slt"], ["a0001"], out_dir, max_bytes=200_000, opener=_opener)
    assert saved_again == saved and len(calls) == 1

    with pytest.raises(ValueError, match="cap"):
        fetch_utterances(["bdl"], ["a0001"], out_dir, max_bytes=1024, opener=_opener)
    assert not (out_dir / "bdl" / "arctic_a0001.wav").exists()
    assert list((out_dir / "bdl").glob("*.part")) == []
