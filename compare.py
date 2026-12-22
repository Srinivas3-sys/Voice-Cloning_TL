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

PRESETS: dict[str, tuple[str, str]] = {
    "gender": ("slt", "bdl"),
    "accent": ("ksp", "awb"),
}


def resolve_preset(
    preset: str,
    arctic_dir: Path = Path("data/arctic"),
) -> tuple[Path, Path, str, str]:
    """Map a named comparison preset to two WAV paths inside ``arctic_dir``.

    Args:
        preset: ``"gender"`` (``slt`` vs ``bdl``) or ``"accent"`` (``ksp`` vs ``awb``).
        arctic_dir: Root directory populated by ``scripts/fetch_arctic.py``.

    Returns:
        Tuple ``(clip_a_path, clip_b_path, label_a, label_b)``.

    Raises:
        ValueError: If ``preset`` is unknown.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(PRESETS)}.")
    spk_a, spk_b = PRESETS[preset]
    return (
        arctic_dir / spk_a / "arctic_a0001.wav",
        arctic_dir / spk_b / "arctic_a0001.wav",
        spk_a,
        spk_b,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare two WAV clips side by side (waveforms, Mel-spectrograms, F0)."
    )
    parser.add_argument(
        "clip_a", nargs="?", type=Path, help="Path to the first WAV file (e.g., slt)."
    )
    parser.add_argument(
        "clip_b",
        nargs="?",
        type=Path,
        help="Path to the second WAV file (e.g., your own recording or bdl).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="Use a CMU ARCTIC preset pair: gender (slt vs bdl) or accent (ksp vs awb).",
    )
    parser.add_argument(
        "--arctic-dir",
        type=Path,
        default=Path("data/arctic"),
        help="Directory holding fetched CMU ARCTIC clips (default: data/arctic).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="Output directory (or .png path) for the comparison figure.",
    )
    parser.add_argument("--label-a", default=None, help="Display label for clip A.")
    parser.add_argument("--label-b", default=None, help="Display label for clip B.")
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
        if args.preset is not None:
            clip_a, clip_b, default_a, default_b = resolve_preset(args.preset, args.arctic_dir)
            label_a = default_a if args.label_a is None else args.label_a
            label_b = default_b if args.label_b is None else args.label_b
        else:
            if args.clip_a is None or args.clip_b is None:
                raise ValueError("Provide both clip_a and clip_b WAV paths, or use --preset.")
            clip_a, clip_b = args.clip_a, args.clip_b
            label_a = "slt" if args.label_a is None else args.label_a
            label_b = "bdl" if args.label_b is None else args.label_b

        comparison = compare_voices(
            clip_a,
            clip_b,
            label_a=label_a,
            label_b=label_b,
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
