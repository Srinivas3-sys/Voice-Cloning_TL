"""CPU-only unit tests for optional noisereduce reference cleaning."""

from __future__ import annotations

import math
from pathlib import Path

import clone as clone_cli
import numpy as np
import pytest
import soundfile as sf
from voice_studio.denoise import clean_reference, plot_denoise_comparison


def _active_quiet_snr_db(signal: np.ndarray, active: slice, quiet: slice) -> float:
    act_rms = float(np.sqrt(np.mean(np.square(signal[active], dtype=np.float64))))
    quiet_rms = float(np.sqrt(np.mean(np.square(signal[quiet], dtype=np.float64))))
    return 20.0 * math.log10(act_rms / max(quiet_rms, 1e-12))


def test_clean_reference_improves_snr_and_preserves_length() -> None:
    """Verify stationary denoising lowers white-noise floor and raises active/quiet SNR."""
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    active = slice(sr // 2, 3 * sr // 2)
    quiet = slice(0, sr // 2)

    burst = np.zeros_like(t)
    burst[active] = 0.4 * np.sin(2.0 * math.pi * 440.0 * t[active])
    rng = np.random.default_rng(0)
    noisy = (burst + rng.normal(0.0, 0.08, size=t.shape)).astype(np.float32)

    cleaned = clean_reference(noisy, sr, prop_decrease=0.8, stationary=True)
    assert cleaned.shape == noisy.shape
    assert cleaned.dtype == np.float32
    assert np.all(np.isfinite(cleaned))
    assert float(np.sqrt(np.mean(np.square(cleaned[quiet])))) < float(
        np.sqrt(np.mean(np.square(noisy[quiet])))
    )
    assert _active_quiet_snr_db(cleaned, active, quiet) > _active_quiet_snr_db(noisy, active, quiet)


def test_clean_reference_silence_and_validation() -> None:
    """Verify silent clips pass unchanged and invalid inputs raise ValueError."""
    silence = np.zeros(8000, dtype=np.float32)
    out = clean_reference(silence, 16000)
    assert out.shape == silence.shape and out.dtype == np.float32
    assert np.all(out == 0.0)

    passthrough = clean_reference(np.full(1000, 0.2, dtype=np.float32), 16000, prop_decrease=0.0)
    assert np.allclose(passthrough, 0.2)

    with pytest.raises(ValueError, match="sr"):
        clean_reference(silence, 0)
    with pytest.raises(ValueError, match="prop_decrease"):
        clean_reference(silence, 16000, prop_decrease=1.5)
    with pytest.raises(ValueError, match="non-finite"):
        bad = silence.copy()
        bad[0] = np.nan
        clean_reference(bad, 16000)
    with pytest.raises(ValueError, match="1-D"):
        clean_reference(np.zeros((10, 2), dtype=np.float32), 16000)


def test_denoise_comparison_plot_and_clone_cli_flag(tmp_path: Path) -> None:
    """Verify comparison PNG generation and clone.py --denoise --fake integration."""
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(1)
    raw = (0.3 * np.sin(2.0 * math.pi * 220.0 * t) + rng.normal(0.0, 0.04, t.shape)).astype(
        np.float32
    )
    cleaned = clean_reference(raw, sr)

    png_path = tmp_path / "denoise_cmp.png"
    plot_denoise_comparison(raw, cleaned, sr, out_path=png_path)
    assert png_path.is_file() and png_path.stat().st_size > 0

    ref_wav = tmp_path / "noisy_ref.wav"
    sf.write(ref_wav, raw, sr, subtype="PCM_16")
    out_wav = tmp_path / "out.wav"
    rc = clone_cli.main(
        [
            "--ref",
            str(ref_wav),
            "--text",
            "Denoise test.",
            "--out",
            str(out_wav),
            "--denoise",
            "--fake",
        ]
    )
    assert rc == 0 and out_wav.is_file()
    info = sf.info(out_wav)
    assert info.samplerate == 24000 and info.channels == 1 and info.frames > 0
