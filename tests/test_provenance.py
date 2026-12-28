"""CPU-only unit tests for WAV provenance tagging and optional audible disclosure chime."""

from __future__ import annotations

import math
from pathlib import Path

import clone as clone_cli
import numpy as np
import pytest
import soundfile as sf
from voice_studio.cloning import OUTPUT_SAMPLE_RATE, XTTSCloner
from voice_studio.provenance import (
    CHIME_DURATION_SEC,
    CHIME_GAP_SEC,
    add_audible_chime,
    build_provenance_info,
    read_wav_tags,
    tag_wav,
)
from voice_studio.ui import run_clone


def _write_ref(path: Path) -> Path:
    sr = 16000
    t = np.linspace(0.0, 5.5, int(sr * 5.5), endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


class _ShortBackend:
    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del text, ref_wav, language
        return np.full(int(0.4 * OUTPUT_SAMPLE_RATE), 0.2, dtype=np.float32), OUTPUT_SAMPLE_RATE


def test_tag_wav_round_trip_and_preserves_audio(tmp_path: Path) -> None:
    """Verify RIFF INFO tags round-trip cleanly without altering WAV audio samples."""
    wav_path = tmp_path / "speech.wav"
    sr = 24000
    original = (0.25 * np.sin(2.0 * math.pi * 300.0 * np.arange(sr // 2) / sr)).astype(np.float32)
    sf.write(wav_path, original, sr, subtype="PCM_16")
    expected_read, _ = sf.read(wav_path, dtype="float32")

    info = build_provenance_info(model="XTTS v2", timestamp="2026-12-28T10:00:00Z")
    tag_wav(wav_path, info)

    tags = read_wav_tags(wav_path)
    assert tags["title"] == "AI-generated speech"
    assert tags["artist"] == "XTTS v2"
    assert tags["date"] == "2026-12-28"
    assert "AI-generated speech | model: XTTS v2 | 2026-12-28T10:00:00Z" in tags["comment"]
    assert "Voice Cloning Studio (XTTS v2)" in tags["software"]

    after_read, after_sr = sf.read(wav_path, dtype="float32")
    assert after_sr == sr and np.array_equal(after_read, expected_read)


def test_add_audible_chime_enabled_vs_disabled() -> None:
    """Verify chime adds exact tone+gap length when enabled and leaves audio unchanged off."""
    sr = 24000
    audio = np.full(1000, 0.1, dtype=np.float32)

    unchanged = add_audible_chime(audio, sr, enabled=False)
    assert unchanged.shape == audio.shape and np.array_equal(unchanged, audio)

    chimed = add_audible_chime(audio, sr, enabled=True)
    extra = int(round(CHIME_DURATION_SEC * sr)) + int(round(CHIME_GAP_SEC * sr))
    assert chimed.shape == (len(audio) + extra,)
    assert chimed.dtype == np.float32
    assert np.array_equal(chimed[extra:], audio)

    with pytest.raises(ValueError, match="sr"):
        add_audible_chime(audio, 0, enabled=True)
    with pytest.raises(ValueError, match="amplitude"):
        add_audible_chime(audio, sr, enabled=True, amplitude=2.0)


def test_cli_and_ui_tag_output_and_respect_chime_flag(tmp_path: Path) -> None:
    """Verify clone.py and run_clone tag WAVs and apply optional chime only when requested."""
    ref = _write_ref(tmp_path / "ref.wav")
    cli_plain = tmp_path / "cli_plain.wav"
    cli_chime = tmp_path / "cli_chime.wav"

    assert (
        clone_cli.main(["--ref", str(ref), "--text", "Hi.", "--out", str(cli_plain), "--fake"]) == 0
    )
    assert (
        clone_cli.main(
            ["--ref", str(ref), "--text", "Hi.", "--out", str(cli_chime), "--fake", "--chime"]
        )
        == 0
    )
    extra = int(round(CHIME_DURATION_SEC * 24000)) + int(round(CHIME_GAP_SEC * 24000))
    assert sf.info(cli_chime).frames == sf.info(cli_plain).frames + extra
    assert "AI-generated speech" in read_wav_tags(cli_plain)["comment"]
    assert "AI-generated speech" in read_wav_tags(cli_chime)["comment"]

    fake = XTTSCloner(backend=_ShortBackend(), require_license=False, show_notice=False)
    ui_plain, _ = run_clone(ref, "Hi.", "en", False, True, fake, output_dir=tmp_path / "ui_plain")
    ui_chime, ui_status = run_clone(
        ref, "Hi.", "en", False, True, fake, chime=True, output_dir=tmp_path / "ui_chime"
    )
    assert sf.info(ui_chime).frames == sf.info(ui_plain).frames + extra
    assert "chime=on" in ui_status
    assert "AI-generated speech" in read_wav_tags(ui_plain)["comment"]
