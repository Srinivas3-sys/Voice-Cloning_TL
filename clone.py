"""Week 2 zero-shot voice cloning CLI using lazy XTTS v2 or a CPU --fake backend."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf
from voice_studio.cloning import CPML_NOTICE, OUTPUT_SAMPLE_RATE, XTTSCloner
from voice_studio.provenance import add_audible_chime, build_provenance_info, tag_wav
from voice_studio.text import DEFAULT_MAX_CHARS, split_sentences


class _FakeSineBackend:
    """Deterministic CPU-only backend emitting a soft sine wave for smoke tests."""

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del ref_wav, language
        duration_sec = min(1.5, max(0.2, 0.02 * len(text)))
        n_samples = int(round(OUTPUT_SAMPLE_RATE * duration_sec))
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        return wave, OUTPUT_SAMPLE_RATE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clone speech from a 5-10 s reference WAV using XTTS v2."
    )
    parser.add_argument("--ref", type=Path, required=True, help="Path to reference WAV clip.")
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", type=str, help="Text prompt to synthesize.")
    text_group.add_argument("--text-file", type=Path, help="Path to UTF-8 text file to synthesize.")
    parser.add_argument("--out", type=Path, required=True, help="Output WAV file path.")
    parser.add_argument("--language", type=str, default="en", help="Language code (default: en).")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Maximum characters per sentence chunk (default: 200).",
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Apply optional noisereduce cleaning to the reference clip (off by default).",
    )
    parser.add_argument(
        "--chime",
        action="store_true",
        help="Prepend a short quiet audible disclosure chime (off by default).",
    )
    parser.add_argument(
        "--i-have-consent",
        action="store_true",
        help=(
            "Confirm you own the voice or have explicit written consent "
            "(required for real XTTS v2 mode; not required for --fake)."
        ),
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use a deterministic CPU sine-wave backend instead of XTTS v2 (for testing).",
    )
    return parser


def _resolve_prompt(text: str | None, text_file: Path | None) -> str:
    if text is not None:
        return text
    assert text_file is not None
    if not text_file.is_file():
        raise FileNotFoundError(f"Text file not found: {text_file}")
    try:
        return text_file.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Text file is not valid UTF-8: {text_file}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    """Synthesize cloned speech from CLI flags and write a 24 kHz mono WAV file.

    Args:
        argv: Optional CLI argument list; uses ``sys.argv`` when ``None``.

    Returns:
        Exit code ``0`` on success, or ``1`` if inputs, license, or I/O fail.
    """
    args = _build_parser().parse_args(argv)
    print(CPML_NOTICE)
    try:
        if not args.fake and not args.i_have_consent:
            raise ValueError(
                "Real voice cloning requires --i-have-consent confirming this is your own "
                "voice, a voice with explicit written permission, or CMU ARCTIC research audio."
            )
        prompt = _resolve_prompt(args.text, args.text_file)
        if args.fake:
            cloner = XTTSCloner(
                backend=_FakeSineBackend(),
                require_license=False,
                show_notice=False,
            )
        else:
            cloner = XTTSCloner(require_license=True, show_notice=False)

        audio, sr = cloner.synthesize_long(
            prompt,
            args.ref,
            language=args.language,
            max_chars=args.max_chars,
            denoise=args.denoise,
        )
        audio = add_audible_chime(audio, sr, enabled=args.chime)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.out, audio, sr, subtype="PCM_16")
        model_label = "XTTS v2 (fake)" if args.fake else "XTTS v2"
        tag_wav(args.out, build_provenance_info(model=model_label))
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    chunk_count = len(split_sentences(prompt, max_chars=args.max_chars))
    duration_sec = len(audio) / sr if sr > 0 else 0.0
    print(
        f"Saved: {args.out} | duration={duration_sec:.2f} s | "
        f"sample_rate={sr} Hz | chunks={chunk_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
