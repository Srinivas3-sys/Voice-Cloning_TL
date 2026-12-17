"""CPU-only unit tests for FFT magnitude spectrum computation and plotting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from voice_studio.audio import (
    AudioClip,
    FFTSpectrum,
    compute_fft_spectrum,
    main,
    plot_fft_spectrum,
)


def _sine_clip(
    freqs_amps: list[tuple[float, float]], *, sr: int = 16000, dur: float = 1.0
) -> AudioClip:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    wave = np.zeros_like(t)
    for freq, amp in freqs_amps:
        wave += (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    return AudioClip(samples=wave, sample_rate=sr, duration_sec=dur, channels=1)


def test_fft_pure_440_hz_sine_peak() -> None:
    """Verify a pure 440 Hz sine wave peaks at 440 Hz with matching magnitude."""
    spec = compute_fft_spectrum(_sine_clip([(440.0, 0.5)]))

    assert isinstance(spec, FFTSpectrum)
    assert spec.sample_rate == 16000
    peak_idx = int(np.argmax(spec.magnitudes))
    assert math.isclose(float(spec.frequencies_hz[peak_idx]), 440.0, abs_tol=2.0)
    assert math.isclose(float(spec.magnitudes[peak_idx]), 0.5, abs_tol=0.05)


def test_fft_440_plus_880_mix_shows_two_peaks() -> None:
    """Verify a 440 Hz + 880 Hz mix produces distinct peaks at both frequencies."""
    spec = compute_fft_spectrum(_sine_clip([(440.0, 0.6), (880.0, 0.4)]))
    freqs, mags = spec.frequencies_hz, spec.magnitudes

    primary_idx = int(np.argmax(mags))
    assert math.isclose(float(freqs[primary_idx]), 440.0, abs_tol=2.0)

    outside_primary = np.where(np.abs(freqs - 440.0) > 25.0, mags, 0.0)
    secondary_idx = int(np.argmax(outside_primary))
    assert math.isclose(float(freqs[secondary_idx]), 880.0, abs_tol=2.0)

    noise_floor = np.where(
        (np.abs(freqs - 440.0) > 25.0) & (np.abs(freqs - 880.0) > 25.0), mags, 0.0
    )
    assert float(mags[secondary_idx]) > 10.0 * float(np.max(noise_floor))


def test_fft_edge_cases_and_validation() -> None:
    """Verify stereo clips, 2-sample clips, and invalid FFT inputs behave cleanly."""
    stereo = _sine_clip([(440.0, 0.5)], dur=0.5)
    stereo_2d = AudioClip(np.column_stack([stereo.samples, stereo.samples]), 16000, 0.5, 2)
    spec_stereo = compute_fft_spectrum(stereo_2d)
    assert math.isclose(
        float(spec_stereo.frequencies_hz[int(np.argmax(spec_stereo.magnitudes))]),
        440.0,
        abs_tol=2.5,
    )

    tiny = compute_fft_spectrum(
        AudioClip(np.array([0.2, -0.2], dtype=np.float32), 16000, 2 / 16000, 1)
    )
    assert np.all(np.isfinite(tiny.magnitudes)) and tiny.frequencies_hz.shape == (2,)

    for bad in (
        AudioClip(np.array([], dtype=np.float32), 16000, 0.0, 1),
        AudioClip(np.array([0.1, np.nan], dtype=np.float32), 16000, 0.1, 1),
        AudioClip(np.array([0.1, 0.2], dtype=np.float32), 0, 0.1, 1),
    ):
        with pytest.raises(ValueError):
            compute_fft_spectrum(bad)


def test_plot_fft_spectrum_and_cli(tmp_path: Path) -> None:
    """Verify plot_fft_spectrum and CLI --fft-out write valid PNGs and check max_freq_hz."""
    clip = _sine_clip([(440.0, 0.5)], dur=0.5)
    spec = compute_fft_spectrum(clip)

    png1 = plot_fft_spectrum(clip, tmp_path / "nested" / "fft_from_clip.png", max_freq_hz=2000)
    png2 = plot_fft_spectrum(spec, tmp_path / "fft_from_spec.png")
    assert png1.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert png2.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    for bad_freq in (0, -100.0, True, float("nan")):
        with pytest.raises(ValueError, match="max_freq_hz"):
            plot_fft_spectrum(spec, tmp_path / "bad.png", max_freq_hz=bad_freq)

    wav_path = tmp_path / "mix.wav"
    sf.write(wav_path, _sine_clip([(440.0, 0.5), (880.0, 0.3)]).samples, 16000, subtype="PCM_16")
    wave_png, fft_png = tmp_path / "w.png", tmp_path / "f.png"
    assert (
        main(
            [str(wav_path), "--out", str(wave_png), "--fft-out", str(fft_png), "--max-freq", "4000"]
        )
        == 0
    )
    assert wave_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert fft_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_fft_silent_clip_is_finite_and_zero() -> None:
    """Verify an all-zeros silent clip yields finite, all-zero FFT magnitudes."""
    silent = AudioClip(np.zeros(1600, dtype=np.float32), 16000, 0.1, 1)
    spec = compute_fft_spectrum(silent)

    assert np.all(np.isfinite(spec.magnitudes))
    assert np.all(spec.magnitudes == 0.0)
