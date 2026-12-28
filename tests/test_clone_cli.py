"""CPU-only tests for XTTSCloner.synthesize_long and the clone.py CLI."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import clone as clone_cli
import numpy as np
import pytest
import soundfile as sf
from voice_studio.cloning import CPML_NOTICE, DEFAULT_PAUSE_SEC, OUTPUT_SAMPLE_RATE, XTTSCloner


def _write_ref(path: Path, *, dur: float = 5.5, sr: int = 16000) -> Path:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    wave = (0.4 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


class _CountingBackend:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.chunk_lengths: list[int] = []

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del ref_wav, language
        self.texts.append(text)
        n = 1200 + 100 * len(self.texts)
        self.chunk_lengths.append(n)
        return np.full(n, 0.2, dtype=np.float32), OUTPUT_SAMPLE_RATE


def test_synthesize_long_joins_chunks_with_silence_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-chunk length equals sum of chunk lengths plus 0.25 s zero gaps."""
    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    ref = _write_ref(tmp_path / "ref.wav")
    backend = _CountingBackend()
    cloner = XTTSCloner(backend=backend, show_notice=False)

    prompt = "First short sentence. Second short sentence. Third short sentence."
    seen_chunks: list[tuple[int, int, str, float]] = []
    audio, sr = cloner.synthesize_long(
        prompt,
        ref,
        max_chars=25,
        pause_sec=DEFAULT_PAUSE_SEC,
        on_chunk=lambda i, total, text, elapsed: seen_chunks.append((i, total, text, elapsed)),
    )

    pause_samples = int(round(DEFAULT_PAUSE_SEC * OUTPUT_SAMPLE_RATE))
    assert sr == OUTPUT_SAMPLE_RATE == 24000
    assert len(backend.texts) == 3
    assert [(i, total, text) for i, total, text, _ in seen_chunks] == [
        (1, 3, backend.texts[0]),
        (2, 3, backend.texts[1]),
        (3, 3, backend.texts[2]),
    ]
    assert all(elapsed >= 0.0 for _, _, _, elapsed in seen_chunks)
    assert pause_samples == 6000
    expected_len = sum(backend.chunk_lengths) + (len(backend.texts) - 1) * pause_samples
    assert audio.shape == (expected_len,)
    assert audio.dtype == np.float32

    gap_start = backend.chunk_lengths[0]
    assert np.all(audio[gap_start : gap_start + pause_samples] == 0.0)


def test_synthesize_long_validation_and_license_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify empty text, bad pause_sec, and unsafe real-backend bypass raise ValueError."""
    with pytest.raises(ValueError, match="require_license"):
        XTTSCloner(backend=None, require_license=False)

    monkeypatch.setenv("COQUI_TOS_AGREED", "1")
    ref = _write_ref(tmp_path / "ref.wav")
    cloner = XTTSCloner(backend=_CountingBackend(), show_notice=False)

    with pytest.raises(ValueError, match="text"):
        cloner.synthesize_long("   ", ref)
    with pytest.raises(ValueError, match="pause_sec"):
        cloner.synthesize_long("Hello.", ref, pause_sec=-0.1)


def test_clone_cli_fake_success_with_text_and_text_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify clone.py --fake writes 24 kHz mono WAVs for --text and --text-file."""
    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    ref = _write_ref(tmp_path / "ref.wav")
    out_wav = tmp_path / "nested" / "clone.wav"

    rc = clone_cli.main(
        [
            "--ref",
            str(ref),
            "--text",
            "Hello Dr. Smith. This is 3.5 seconds long.",
            "--out",
            str(out_wav),
            "--max-chars",
            "25",
            "--fake",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert CPML_NOTICE in captured.out
    assert out_wav.is_file()
    info = sf.info(out_wav)
    assert info.samplerate == 24000 and info.channels == 1 and info.frames > 0

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Sentence one. Sentence two.", encoding="utf-8")
    out_from_file = tmp_path / "from_file.wav"
    rc_file = clone_cli.main(
        [
            "--ref",
            str(ref),
            "--text-file",
            str(prompt_file),
            "--out",
            str(out_from_file),
            "--fake",
        ]
    )
    assert rc_file == 0 and out_from_file.is_file()


def test_clone_cli_errors_exit_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify missing ref, empty text, short ref, and missing license return exit code 1."""
    ref = _write_ref(tmp_path / "ref.wav")
    short_ref = _write_ref(tmp_path / "short.wav", dur=1.5)
    out_wav = tmp_path / "out.wav"

    cases = [
        ["--ref", str(tmp_path / "missing.wav"), "--text", "Hi.", "--out", str(out_wav), "--fake"],
        ["--ref", str(ref), "--text", "   ", "--out", str(out_wav), "--fake"],
        [
            "--ref",
            str(ref),
            "--text-file",
            str(tmp_path / "no.txt"),
            "--out",
            str(out_wav),
            "--fake",
        ],
        ["--ref", str(short_ref), "--text", "Hi.", "--out", str(out_wav), "--fake"],
    ]
    for argv in cases:
        rc = clone_cli.main(argv)
        err = capsys.readouterr().err
        assert rc == 1 and "Error:" in err

    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    rc_lic = clone_cli.main(
        ["--ref", str(ref), "--text", "Hi.", "--out", str(out_wav), "--i-have-consent"]
    )
    assert rc_lic == 1
    assert "CPML" in capsys.readouterr().err
    assert "TTS" not in sys.modules
