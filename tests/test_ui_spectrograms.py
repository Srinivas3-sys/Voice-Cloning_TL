"""CPU-only tests for aligned side-by-side Mel-spectrogram plots in the Gradio UI."""

from __future__ import annotations

import math
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.figure import Figure
from voice_studio.cloning import OUTPUT_SAMPLE_RATE, XTTSCloner
from voice_studio.ui import (
    build_app,
    build_spectrogram_pair,
    close_figures,
    run_clone_with_plots,
)


class _FakePlotBackend:
    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del text, ref_wav, language
        n = int(1.0 * OUTPUT_SAMPLE_RATE)
        t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        return (0.3 * np.sin(2.0 * math.pi * 330.0 * t)).astype(np.float32), OUTPUT_SAMPLE_RATE


def _write_tone(path: Path, *, dur: float, sr: int = 16000, amp: float = 0.3) -> Path:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    sf.write(path, wave, sr, subtype="PCM_16")
    return path


def test_build_spectrogram_pair_shares_scales_and_does_not_leak(tmp_path: Path) -> None:
    """Verify aligned color limits, shared time span, and zero pyplot figure leaks."""
    plt.close("all")
    ref = _write_tone(tmp_path / "ref.wav", dur=5.5, amp=0.4)
    gen = _write_tone(tmp_path / "gen.wav", dur=2.0, sr=24000, amp=0.2)

    ref_fig, gen_fig = build_spectrogram_pair(ref, gen)
    try:
        assert isinstance(ref_fig, Figure) and isinstance(gen_fig, Figure)
        assert plt.get_fignums() == []

        ref_ax, gen_ax = ref_fig.axes[0], gen_fig.axes[0]
        assert ref_ax.get_xlim() == gen_ax.get_xlim()
        assert math.isclose(ref_ax.get_xlim()[1], 5.5, rel_tol=1e-3)
        assert ref_ax.collections[0].get_clim() == gen_ax.collections[0].get_clim()
    finally:
        close_figures(ref_fig, gen_fig)
    assert plt.get_fignums() == []


def test_run_clone_with_plots_and_build_app_plots(tmp_path: Path) -> None:
    """Verify UI runner returns WAV + status + 2 Figures and build_app has 2 Plot outputs."""
    ref = _write_tone(tmp_path / "ref.wav", dur=5.5)
    fake = XTTSCloner(backend=_FakePlotBackend(), require_license=False, show_notice=False)

    out_wav, status, ref_fig, gen_fig = run_clone_with_plots(
        ref, "Plot test.", "en", False, True, fake, output_dir=tmp_path / "out"
    )
    try:
        assert Path(out_wav).is_file()
        assert "24000 Hz" in status
        assert isinstance(ref_fig, Figure) and isinstance(gen_fig, Figure)
    finally:
        close_figures(ref_fig, gen_fig)

    demo = build_app()
    plot_components = [c for c in demo.blocks.values() if isinstance(c, gr.Plot)]
    assert len(plot_components) == 2
