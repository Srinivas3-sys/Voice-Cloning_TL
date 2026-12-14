"""CMU ARCTIC dataset downloader, safe archive extractor, and integrity verifier."""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
import wave
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any

from voice_cloning_tl.data.dataset import iter_prompt_entries

CMU_ARCTIC_BASE_URL = "http://festvox.org/cmu_arctic/packed"
DEFAULT_EXPECTED_WAVS = 1132
CMU_ARCTIC_SPEAKERS = frozenset(
    "aew ahw aup awb axb bdl clb eey fem gka jmk ksp ljm lnh rms rxr slp slt".split()
)


def speaker_archive_url(speaker: str) -> str:
    """Validate ``speaker`` and return its CMU ARCTIC ``.tar.bz2`` archive URL."""
    if speaker not in CMU_ARCTIC_SPEAKERS:
        allowed = ", ".join(sorted(CMU_ARCTIC_SPEAKERS))
        raise ValueError(f"Unsupported CMU ARCTIC speaker {speaker!r}; expected one of: {allowed}.")
    return f"{CMU_ARCTIC_BASE_URL}/cmu_us_{speaker}_arctic.tar.bz2"


def verify_cmu_arctic_dir(
    speaker_dir: str | Path, *, expected_wav_count: int = DEFAULT_EXPECTED_WAVS
) -> int:
    """Verify WAV count, WAV readability, and prompt entries in ``speaker_dir``."""
    if expected_wav_count < 1:
        raise ValueError(f"expected_wav_count must be >= 1, got {expected_wav_count}.")
    root = Path(speaker_dir)
    wav_dir, prompt_file = root / "wav", root / "etc" / "txt.done.data"
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"WAV directory not found: {wav_dir}")
    if not prompt_file.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    wav_files = sorted(wav_dir.glob("*.wav"))
    if len(wav_files) != expected_wav_count:
        raise ValueError(f"Expected {expected_wav_count} WAVs in {wav_dir}, got {len(wav_files)}.")
    for p in wav_files:
        try:
            with p.open("rb") as fh, wave.open(fh, "rb") as wf:
                if wf.getnframes() < 1 or wf.getframerate() < 1:
                    raise ValueError(f"Empty WAV audio in {p}")
        except (OSError, wave.Error, EOFError) as exc:
            raise ValueError(f"Invalid WAV file {p}: {exc}") from exc

    prompt_ids = {uid for uid, _ in iter_prompt_entries(prompt_file)}
    missing = {p.stem for p in wav_files} - prompt_ids
    if not prompt_ids or missing:
        raise ValueError(f"Prompt file {prompt_file} missing entries for {len(missing)} WAV(s).")
    return len(wav_files)


def _extract_tar_safely(archive_path: Path, dest_root: Path, speaker_dir: Path) -> None:
    resolved_dest, resolved_spk = dest_root.resolve(), speaker_dir.resolve()
    with tarfile.open(archive_path, "r:bz2") as tf:
        members = tf.getmembers()
        for m in members:
            posix = PurePosixPath(m.name.replace("\\", "/"))
            if m.name.startswith(("/", "\\")) or posix.is_absolute() or ".." in posix.parts:
                raise ValueError(f"Unsafe path in tar archive: {m.name!r}")
            if not (m.isfile() or m.isdir()) or not (
                (resolved_dest / m.name).resolve().is_relative_to(resolved_spk)
            ):
                raise ValueError(f"Disallowed tar entry: {m.name!r}")
        if speaker_dir.is_symlink() or speaker_dir.is_file():
            speaker_dir.unlink()
        elif speaker_dir.exists():
            shutil.rmtree(speaker_dir)
        kw: dict[str, Any] = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tf.extractall(resolved_dest, members=members, **kw)


def download_cmu_arctic(
    speaker: str = "slt",
    dest_dir: str | Path = Path("data/raw"),
    *,
    force: bool = False,
    expected_wav_count: int = DEFAULT_EXPECTED_WAVS,
    opener: Callable[[str], Any] | None = None,
) -> Path:
    """Download, safely extract, and verify a CMU ARCTIC speaker dataset."""
    url = speaker_archive_url(speaker)
    if expected_wav_count < 1:
        raise ValueError(f"expected_wav_count must be >= 1, got {expected_wav_count}.")
    print("CMU ARCTIC (CMU / FestVox, http://festvox.org/cmu_arctic/) — free with attribution.")
    dest_path = Path(dest_dir)
    speaker_dir = dest_path / f"cmu_us_{speaker}_arctic"
    if not force and speaker_dir.exists():
        with suppress(FileNotFoundError, ValueError):
            verify_cmu_arctic_dir(speaker_dir, expected_wav_count=expected_wav_count)
            return speaker_dir

    dest_path.mkdir(parents=True, exist_ok=True)
    archive_path = dest_path / f"cmu_us_{speaker}_arctic.tar.bz2"
    resp = opener(url) if opener is not None else urllib.request.urlopen(url, timeout=60)
    try:
        with archive_path.open("wb") as dst:
            shutil.copyfileobj(resp, dst)
    finally:
        if hasattr(resp, "close"):
            resp.close()
    _extract_tar_safely(archive_path, dest_path, speaker_dir)
    verify_cmu_arctic_dir(speaker_dir, expected_wav_count=expected_wav_count)
    return speaker_dir
