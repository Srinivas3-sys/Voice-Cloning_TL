"""Generate sample WAV outputs and a JSON manifest with --fake (CPU) or --real (XTTS v2)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf
from voice_studio.cloning import CPML_NOTICE, OUTPUT_SAMPLE_RATE, XTTSCloner

DEFAULT_PROMPTS: tuple[str, ...] = (
    "Author of the danger trail, Philip Steels, etc.",
    "Welcome to our voice cloning studio demo. Clear reference audio matters.",
    "Dr. Smith tested 3.5 seconds of speech to check natural sentence pauses.",
)


class _FakeSampleBackend:
    """Deterministic CPU-only sine backend for offline sample pipeline checks."""

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del ref_wav, language
        duration_sec = min(1.5, max(0.3, 0.02 * len(text)))
        n_samples = int(round(OUTPUT_SAMPLE_RATE * duration_sec))
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        return wave, OUTPUT_SAMPLE_RATE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 3 sample WAV outputs plus manifest.json."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fake",
        action="store_true",
        help="Use deterministic CPU sine backend (default; no model download).",
    )
    mode.add_argument(
        "--real",
        action="store_true",
        help="Use real XTTS v2 weights (requires COQUI_TOS_AGREED set to '1' in your shell).",
    )
    parser.add_argument("--ref", type=Path, required=True, help="Path to reference WAV clip.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for output WAVs.")
    parser.add_argument("--language", type=str, default="en", help="Language code (default: en).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run sample generation and write ``sample_*.wav`` and ``manifest.json``.

    Args:
        argv: Optional CLI argument list; uses ``sys.argv`` when ``None``.

    Returns:
        Exit code ``0`` on success, or ``1`` if license or input validation fails.
    """
    args = _build_parser().parse_args(argv)
    print(CPML_NOTICE)

    if args.real:
        if os.environ.get("COQUI_TOS_AGREED") != "1":
            print(
                "Error: --real requires accepting Coqui CPML 1.0.0 first.\n"
                "Read https://tts-hub.github.io/cpml and run with environment variable "
                "COQUI_TOS_AGREED set to '1' inline in your own shell.",
                file=sys.stderr,
            )
            return 1
        cloner = XTTSCloner(require_license=True, show_notice=False)
        mode_name = "real"
    else:
        cloner = XTTSCloner(
            backend=_FakeSampleBackend(),
            require_license=False,
            show_notice=False,
        )
        mode_name = "fake"

    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, object]] = []
        for idx, prompt in enumerate(DEFAULT_PROMPTS, start=1):
            audio, sr = cloner.synthesize_long(prompt, args.ref, language=args.language)
            out_wav = args.out_dir / f"sample_{idx}.wav"
            sf.write(out_wav, audio, sr, subtype="PCM_16")
            entries.append(
                {
                    "file": out_wav.name,
                    "prompt": prompt,
                    "language": args.language,
                    "sample_rate": sr,
                    "duration_sec": round(len(audio) / sr, 3),
                }
            )
        manifest = {
            "mode": mode_name,
            "reference": str(args.ref),
            "samples": entries,
        }
        (args.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {len(entries)} sample(s) and manifest.json to {args.out_dir} ({mode_name} mode).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
