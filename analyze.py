"""Week 1 milestone CLI: analyze a WAV file and save DSP plots."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from voice_studio.audio import (
    compute_fft_spectrum,
    load_audio,
    plot_fft_spectrum,
    plot_waveform,
)
from voice_studio.spectrogram import compute_mel_spectrogram, plot_mel_spectrogram


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze an audio clip and save waveform, FFT spectrum, and Mel plots."
    )
    parser.add_argument("clip", type=Path, help="Path to the input WAV file.")
    parser.add_argument(
        "--out", type=Path, default=Path("outputs"), help="Output directory for PNG plots."
    )
    parser.add_argument("--n-mels", type=int, default=128, help="Number of Mel filterbank bands.")
    parser.add_argument("--n-fft", type=int, default=2048, help="FFT window size in samples.")
    parser.add_argument("--hop", type=int, default=512, help="Hop length between STFT frames.")
    parser.add_argument(
        "--mono-mix",
        action="store_true",
        help="Mix multi-channel audio down to mono (enabled automatically for analysis).",
    )
    parser.add_argument("--sr", type=int, default=None, help="Optional target sample rate in Hz.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run audio analysis on a clip, write three PNG plots, and print a summary.

    Args:
        argv: Optional CLI argument list; uses ``sys.argv`` when ``None``.

    Returns:
        Exit code ``0`` on success, or ``1`` if the input file or arguments are invalid.
    """
    args = _build_parser().parse_args(argv)
    try:
        clip = load_audio(args.clip, target_sr=args.sr, mono=True)
        spectrum = compute_fft_spectrum(clip)
        mel_db = compute_mel_spectrogram(
            clip.samples,
            clip.sample_rate,
            n_fft=args.n_fft,
            hop_length=args.hop,
            n_mels=args.n_mels,
        )

        out_dir: Path = args.out
        stem = args.clip.stem
        wave_path = plot_waveform(clip, out_dir / f"{stem}_waveform.png")
        spec_path = plot_fft_spectrum(spectrum, out_dir / f"{stem}_spectrum.png")
        mel_path = out_dir / f"{stem}_mel.png"
        plot_mel_spectrogram(
            mel_db,
            clip.sample_rate,
            hop_length=args.hop,
            out_path=mel_path,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    peak_amp = float(np.max(np.abs(clip.samples)))
    dom_freq = float(spectrum.frequencies_hz[int(np.argmax(spectrum.magnitudes))])
    print(
        f"File: {args.clip}\n"
        f"Summary: duration={clip.duration_sec:.2f} s | sample_rate={clip.sample_rate} Hz | "
        f"channels={clip.channels} | peak={peak_amp:.3f} | dominant_freq={dom_freq:.1f} Hz\n"
        f"Plots: {wave_path}, {spec_path}, {mel_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
