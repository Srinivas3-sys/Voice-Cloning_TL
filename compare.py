"""CLI to compare two voice recordings side by side (waveform, Mel, F0)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from voice_studio.compare import (
    compare_voices,
    format_comparison_table,
    plot_voice_comparison,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare two WAV clips side by side (waveforms, Mel-spectrograms, F0)."
    )
    parser.add_argument("clip_a", type=Path, help="Path to the first WAV file (e.g., slt).")
    parser.add_argument(
        "clip_b",
        type=Path,
        help="Path to the second WAV file (e.g., your own recording or bdl).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="Output directory (or .png path) for the comparison figure.",
    )
    parser.add_argument("--label-a", default="slt", help="Display label for clip A.")
    parser.add_argument("--label-b", default="bdl", help="Display label for clip B.")
    parser.add_argument("--sr", type=int, default=16000, help="Shared sample rate in Hz.")
    parser.add_argument("--n-mels", type=int, default=80, help="Number of Mel frequency bands.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Compare two voices, print an F0 summary table, and save a 3x2 comparison PNG.

    Args:
        argv: Optional CLI argument list; uses ``sys.argv`` when ``None``.

    Returns:
        Exit code ``0`` on success, or ``1`` if either file or arguments are invalid.
    """
    args = _build_parser().parse_args(argv)
    try:
        comparison = compare_voices(
            args.clip_a,
            args.clip_b,
            label_a=args.label_a,
            label_b=args.label_b,
            sr=args.sr,
            n_mels=args.n_mels,
        )
        out_path = (
            args.out
            if args.out.suffix.lower() == ".png"
            else args.out / f"{comparison.stats_a.label}_vs_{comparison.stats_b.label}.png"
        )
        plot_voice_comparison(comparison, out_path=out_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_comparison_table(comparison.stats_a, comparison.stats_b))
    print(f"Plot: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
