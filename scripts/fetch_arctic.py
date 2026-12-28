"""Fetch individual CMU ARCTIC WAV utterances with strict size cap and WAV checks."""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import soundfile as sf

ARCTIC_BASE_URL = "http://festvox.org/cmu_arctic/cmu_arctic"
MAX_TOTAL_BYTES = 5 * 1024 * 1024
DEFAULT_TIMEOUT_SEC = 15.0
EXPECTED_SR = 16000
MIN_DURATION_SEC = 1.0
MAX_DURATION_SEC = 10.0
_CHUNK_BYTES = 64 * 1024

_SPEAKER_RE = re.compile(r"^[a-z]{2,8}$")
_UTT_RE = re.compile(r"^[ab]\d{4}$")

__all__ = [
    "ARCTIC_BASE_URL",
    "DEFAULT_TIMEOUT_SEC",
    "EXPECTED_SR",
    "MAX_TOTAL_BYTES",
    "build_utterance_url",
    "fetch_utterances",
    "validate_arctic_wav",
]


def _normalize_speaker(speaker: str) -> str:
    clean = speaker.strip().lower()
    if not _SPEAKER_RE.fullmatch(clean):
        raise ValueError(f"Invalid CMU ARCTIC speaker id: {speaker!r}.")
    return clean


def _normalize_utt(utt: str) -> str:
    clean = utt.strip().lower()
    if clean.startswith("arctic_"):
        clean = clean[len("arctic_") :]
    if not _UTT_RE.fullmatch(clean):
        raise ValueError(f"Invalid CMU ARCTIC utterance id: {utt!r} (expected e.g. 'a0001').")
    return clean


def build_utterance_url(speaker: str, utt: str) -> str:
    """Build the official URL for one individual CMU ARCTIC WAV file (never tarballs).

    Args:
        speaker: Lowercase speaker code (e.g. ``"slt"``, ``"bdl"``, ``"ksp"``, ``"awb"``).
        utt: Utterance id (e.g. ``"a0001"`` or ``"arctic_a0001"``).

    Returns:
        HTTP URL pointing to a single ``.wav`` utterance on ``festvox.org``.

    Raises:
        ValueError: If ``speaker`` or ``utt`` fails strict allowlist validation.
    """
    spk = _normalize_speaker(speaker)
    utt_id = _normalize_utt(utt)
    return f"{ARCTIC_BASE_URL}/cmu_us_{spk}_arctic/wav/arctic_{utt_id}.wav"


def validate_arctic_wav(path: str | Path) -> tuple[int, int, float]:
    """Verify a WAV file matches CMU ARCTIC expectations (16 kHz, mono, 1–10 s).

    Args:
        path: Path to the WAV file on disk.

    Returns:
        Tuple of ``(sample_rate, channels, duration_sec)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If unreadable or outside 16 kHz / mono / 1–10 s constraints.
    """
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    try:
        info = sf.info(wav_path)
    except (sf.SoundFileError, RuntimeError) as exc:
        raise ValueError(f"Not a readable WAV file: {wav_path}") from exc

    if info.samplerate != EXPECTED_SR:
        raise ValueError(
            f"Expected {EXPECTED_SR} Hz sample rate, got {info.samplerate} Hz in {wav_path}"
        )
    if info.channels != 1:
        raise ValueError(f"Expected mono (1 ch), got {info.channels} ch in {wav_path}")
    if not (MIN_DURATION_SEC <= info.duration <= MAX_DURATION_SEC):
        raise ValueError(
            f"Expected duration {MIN_DURATION_SEC:.1f}-{MAX_DURATION_SEC:.1f} s, "
            f"got {info.duration:.2f} s in {wav_path}"
        )
    return int(info.samplerate), int(info.channels), float(info.duration)


def fetch_utterances(
    speakers: Sequence[str],
    utts: Sequence[str],
    out_dir: str | Path,
    *,
    max_bytes: int = MAX_TOTAL_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> list[Path]:
    """Download individual CMU ARCTIC WAVs into ``out_dir/<speaker>/arctic_<utt>.wav``.

    Skips files that already exist on disk (validating them), enforces a hard total
    download byte cap, validates every downloaded WAV before saving it, and never
    downloads tarball archives.

    Args:
        speakers: Sequence of speaker ids (e.g. ``["slt", "bdl", "ksp", "awb"]``).
        utts: Sequence of utterance ids (e.g. ``["a0001", "a0002"]``).
        out_dir: Root directory where speaker subfolders will be created.
        max_bytes: Hard cumulative download limit in bytes (default 5 MiB).
        timeout: Per-request network timeout in seconds.
        opener: Injectable URL opener (for offline tests).

    Returns:
        List of validated destination WAV paths.

    Raises:
        ValueError: If arguments are invalid, the size cap is exceeded, or a WAV is invalid.
    """
    if not speakers or not utts:
        raise ValueError("Both speakers and utts must be non-empty.")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}.")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError(f"timeout must be a positive number, got {timeout!r}.")

    root = Path(out_dir)
    downloaded_bytes = 0
    saved_paths: list[Path] = []

    for raw_spk in speakers:
        spk = _normalize_speaker(raw_spk)
        for raw_utt in utts:
            utt_id = _normalize_utt(raw_utt)
            url = build_utterance_url(spk, utt_id)
            dest = root / spk / f"arctic_{utt_id}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)

            if dest.is_file():
                sr, ch, dur = validate_arctic_wav(dest)
                size = dest.stat().st_size
                print(f"[skip] {dest} ({size / 1024:.1f} KB, {dur:.2f} s, {sr} Hz, {ch} ch)")
                saved_paths.append(dest)
                continue

            tmp_path: Path | None = None
            try:
                with opener(url, timeout=timeout) as resp:
                    headers = getattr(resp, "headers", None)
                    content_len = headers.get("Content-Length") if headers is not None else None
                    if (
                        content_len is not None
                        and content_len.isdigit()
                        and downloaded_bytes + int(content_len) > max_bytes
                    ):
                        raise ValueError(
                            f"Download cap exceeded ({max_bytes} bytes) before fetching {url}."
                        )

                    with tempfile.NamedTemporaryFile(
                        dir=dest.parent, suffix=".part", delete=False
                    ) as tmp_file:
                        tmp_path = Path(tmp_file.name)
                        while True:
                            chunk = resp.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            downloaded_bytes += len(chunk)
                            if downloaded_bytes > max_bytes:
                                raise ValueError(
                                    f"Download cap exceeded ({max_bytes} bytes) fetching {url}."
                                )
                            tmp_file.write(chunk)

                sr, ch, dur = validate_arctic_wav(tmp_path)
                tmp_path.replace(dest)
                tmp_path = None
                size = dest.stat().st_size
                print(f"[ok]   {dest} ({size / 1024:.1f} KB, {dur:.2f} s, {sr} Hz, {ch} ch)")
                saved_paths.append(dest)
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()

    print(
        f"Done: {len(saved_paths)} WAV(s) ready "
        f"(downloaded {downloaded_bytes / 1024:.1f} KB / cap {max_bytes / (1024 * 1024):.1f} MB)."
    )
    return saved_paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download individual CMU ARCTIC WAV utterances (no tarballs, 5 MB cap)."
    )
    parser.add_argument(
        "--speakers",
        nargs="+",
        default=["slt", "bdl", "ksp", "awb"],
        help="CMU ARCTIC speaker ids (default: slt bdl ksp awb).",
    )
    parser.add_argument(
        "--utts",
        nargs="+",
        default=["a0001", "a0002"],
        help="Utterance ids (default: a0001 a0002).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/arctic"),
        help="Output root directory (default: data/arctic).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_TOTAL_BYTES,
        help="Hard cumulative download byte cap (default: 5242880 = 5 MiB).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Per-request timeout in seconds (default: 15.0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for fetching individual CMU ARCTIC utterances.

    Args:
        argv: Optional CLI argument list; uses ``sys.argv`` when ``None``.

    Returns:
        Exit code ``0`` on success, or ``1`` on validation, cap, or network errors.
    """
    args = _build_parser().parse_args(argv)
    try:
        fetch_utterances(
            args.speakers,
            args.utts,
            args.out,
            max_bytes=args.max_bytes,
            timeout=args.timeout,
        )
    except (FileNotFoundError, ValueError, OSError, urllib.error.URLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
