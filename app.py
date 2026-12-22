"""Launch the Voice Cloning & Speech Synthesis Studio Gradio web app."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from voice_studio.cloning import CPML_NOTICE, OUTPUT_SAMPLE_RATE, XTTSCloner
from voice_studio.ui import build_app


class _FakeStudioBackend:
    """Deterministic CPU-only sine backend for launching the UI with --fake."""

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del ref_wav, language
        duration_sec = min(1.5, max(0.3, 0.02 * len(text)))
        n_samples = int(round(OUTPUT_SAMPLE_RATE * duration_sec))
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        return wave, OUTPUT_SAMPLE_RATE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the Gradio Voice Cloning Studio.")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use a deterministic CPU sine backend instead of XTTS v2 (no download).",
    )
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Host address (default: 127.0.0.1)."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build and launch the Gradio studio app.

    Args:
        argv: Optional CLI argument list; uses ``sys.argv`` when ``None``.

    Returns:
        Exit code ``0`` when the server exits cleanly, or ``1`` on invalid arguments.
    """
    args = _build_parser().parse_args(argv)
    if args.port <= 0 or args.port > 65535:
        print(f"Error: --port must be between 1 and 65535, got {args.port}.", file=sys.stderr)
        return 1

    print(CPML_NOTICE)
    cloner = (
        XTTSCloner(backend=_FakeStudioBackend(), require_license=False, show_notice=False)
        if args.fake
        else None
    )
    demo = build_app(cloner=cloner)
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
