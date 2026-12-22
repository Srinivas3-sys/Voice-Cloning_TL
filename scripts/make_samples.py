"""Generate sample WAV outputs, manifest.json, and results.csv with --fake or --real."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf
from voice_studio.audio import load_audio
from voice_studio.cloning import CPML_NOTICE, OUTPUT_SAMPLE_RATE, XTTSCloner

DEFAULT_SPEAKERS: tuple[str, ...] = ("slt", "bdl", "ksp", "awb")
SPEAKER_ACCENTS: dict[str, str] = {
    "slt": "US female",
    "bdl": "US male",
    "ksp": "Indian male",
    "awb": "Scottish male",
}
DEFAULT_PROMPT = "Author of the danger trail, Philip Steels, etc."
CSV_FIELDS: tuple[str, ...] = (
    "speaker",
    "accent",
    "reference_clip",
    "concatenated",
    "source_utts",
    "ref_duration_sec",
    "sample_file",
    "mode",
    "sample_rate",
    "out_duration_sec",
    "prompt",
)

__all__ = [
    "CSV_FIELDS",
    "DEFAULT_PROMPT",
    "DEFAULT_SPEAKERS",
    "SPEAKER_ACCENTS",
    "prepare_speaker_clip",
]


class _FakeSampleBackend:
    """Deterministic CPU-only sine backend for offline sample pipeline checks."""

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        del ref_wav, language
        duration_sec = min(1.5, max(0.3, 0.02 * len(text)))
        n_samples = int(round(OUTPUT_SAMPLE_RATE * duration_sec))
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        return wave, OUTPUT_SAMPLE_RATE


def prepare_speaker_clip(
    wav_paths: Sequence[Path],
    out_wav: Path,
    *,
    min_sec: float = 5.0,
    max_sec: float = 10.0,
    gap_sec: float = 0.15,
    target_sr: int = 16000,
) -> tuple[Path, float, bool, str]:
    """Prepare one 5–10 s mono reference clip, concatenating two utterances if needed.

    Args:
        wav_paths: Ordered candidate utterances for the same speaker.
        out_wav: Destination path for the prepared 16 kHz mono WAV.
        min_sec: Minimum preferred duration before concatenating a second utterance.
        max_sec: Maximum allowed duration of the prepared clip.
        gap_sec: Silence gap inserted between concatenated utterances.
        target_sr: Output sample rate in Hz (default ``16000``).

    Returns:
        Tuple ``(out_wav, duration_sec, concatenated, source_utts)``.

    Raises:
        ValueError: If ``wav_paths`` is empty or resulting duration exceeds ``max_sec``.
    """
    if not wav_paths:
        raise ValueError("wav_paths must contain at least one WAV file.")

    first_path = Path(wav_paths[0])
    first_clip = load_audio(first_path, target_sr=target_sr, mono=True)
    concatenated = False
    chosen_samples = first_clip.samples
    source_utts = first_path.stem

    if first_clip.duration_sec < min_sec and len(wav_paths) >= 2:
        second_path = Path(wav_paths[1])
        second_clip = load_audio(second_path, target_sr=target_sr, mono=True)
        pause = np.zeros(int(round(gap_sec * target_sr)), dtype=np.float32)
        combined = np.concatenate([first_clip.samples, pause, second_clip.samples])
        combined_dur = len(combined) / target_sr
        if combined_dur <= max_sec:
            chosen_samples = combined
            concatenated = True
            source_utts = f"{first_path.stem}+{second_path.stem}"
        else:
            raise ValueError(
                f"Concatenated clip ({source_utts}) is {combined_dur:.2f} s > {max_sec:.1f} s."
            )

    duration_sec = float(len(chosen_samples) / target_sr)
    if duration_sec > max_sec:
        raise ValueError(f"Prepared clip {out_wav} is {duration_sec:.2f} s > {max_sec:.1f} s.")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, chosen_samples, target_sr, subtype="PCM_16")
    return out_wav, duration_sec, concatenated, source_utts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate sample WAV outputs, manifest.json, and results.csv."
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
    parser.add_argument(
        "--ref",
        type=Path,
        default=None,
        help="Optional single custom reference WAV (overrides default 4-speaker ARCTIC mode).",
    )
    parser.add_argument(
        "--arctic-dir",
        type=Path,
        default=Path("data/arctic"),
        help="Directory holding fetched CMU ARCTIC WAVs (default: data/arctic).",
    )
    parser.add_argument(
        "--speakers",
        nargs="+",
        default=list(DEFAULT_SPEAKERS),
        help="CMU ARCTIC speakers (default: slt bdl ksp awb).",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for output files.")
    parser.add_argument("--language", type=str, default="en", help="Language code (default: en).")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Prompt text to speak.")
    return parser


def _write_csv(csv_path: Path, rows: Sequence[dict[str, object]]) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Run multi-speaker (or single-ref) sample generation and write manifest + results.csv.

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
        rows: list[dict[str, object]] = []

        if args.ref is not None:
            ref_wav = args.ref
            info = sf.info(ref_wav)
            speaker = ref_wav.stem
            accent = SPEAKER_ACCENTS.get(speaker.replace("ref_", ""), "custom")
            targets = [(speaker, accent, ref_wav, float(info.duration), False, ref_wav.stem)]
        else:
            targets = []
            for spk in args.speakers:
                spk_dir = args.arctic_dir / spk
                candidates = sorted(spk_dir.glob("*.wav"))
                if not candidates:
                    raise FileNotFoundError(
                        f"No WAV files found for speaker {spk!r} in {spk_dir}. "
                        "Run scripts/fetch_arctic.py first."
                    )
                prepared_path = args.out_dir / f"ref_{spk}.wav"
                ref_path, ref_dur, concatenated, source_utts = prepare_speaker_clip(
                    candidates, prepared_path
                )
                if concatenated:
                    print(
                        f"[prep] {spk}: concatenated two utterances ({source_utts}) "
                        f"-> {ref_dur:.2f} s"
                    )
                accent = SPEAKER_ACCENTS.get(spk, "unknown")
                targets.append((spk, accent, ref_path, ref_dur, concatenated, source_utts))

        for spk, accent, ref_path, ref_dur, concatenated, source_utts in targets:
            audio, sr = cloner.synthesize_long(args.prompt, ref_path, language=args.language)
            out_wav = args.out_dir / f"sample_{spk}.wav"
            sf.write(out_wav, audio, sr, subtype="PCM_16")
            rows.append(
                {
                    "speaker": spk,
                    "accent": accent,
                    "reference_clip": str(ref_path),
                    "concatenated": concatenated,
                    "source_utts": source_utts,
                    "ref_duration_sec": round(ref_dur, 3),
                    "sample_file": out_wav.name,
                    "mode": mode_name,
                    "sample_rate": sr,
                    "out_duration_sec": round(len(audio) / sr, 3),
                    "prompt": args.prompt,
                }
            )

        manifest = {"mode": mode_name, "samples": rows}
        (args.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        _write_csv(args.out_dir / "results.csv", rows)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Wrote {len(rows)} sample(s), manifest.json, and results.csv to "
        f"{args.out_dir} ({mode_name} mode)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
