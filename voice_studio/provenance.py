"""Basic WAV provenance metadata tagging and optional audible disclosure chime."""

from __future__ import annotations

import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_studio.audio import _validate_sample_rate

DEFAULT_MODEL_LABEL = "XTTS v2"
DEFAULT_NOTE = "not the real speaker"
CHIME_DURATION_SEC = 0.18
CHIME_GAP_SEC = 0.07
CHIME_FREQ_HZ = 880.0
CHIME_AMPLITUDE = 0.08
_SUPPORTED_TAG_KEYS = ("title", "artist", "software", "date", "comment")

__all__ = [
    "CHIME_AMPLITUDE",
    "CHIME_DURATION_SEC",
    "CHIME_FREQ_HZ",
    "CHIME_GAP_SEC",
    "DEFAULT_MODEL_LABEL",
    "add_audible_chime",
    "build_provenance_info",
    "read_wav_tags",
    "tag_wav",
]


def build_provenance_info(
    model: str = DEFAULT_MODEL_LABEL,
    *,
    timestamp: str | None = None,
    note: str = DEFAULT_NOTE,
) -> dict[str, str]:
    """Build default RIFF INFO metadata fields identifying AI-generated speech.

    Args:
        model: Short model name stored in metadata (for example ``"XTTS v2"``).
        timestamp: Optional ISO-8601 UTC timestamp string; uses current UTC time when ``None``.
        note: Short disclosure suffix appended to the comment string.

    Returns:
        Dictionary containing ``title``, ``artist``, ``software``, ``date``, and ``comment``.
    """
    ts = (
        timestamp
        if timestamp is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    comment = f"AI-generated speech | model: {model} | {ts} | {note}"
    return {
        "title": "AI-generated speech",
        "artist": model,
        "software": f"Voice Cloning Studio ({model})",
        "date": ts[:10],
        "comment": comment,
    }


def tag_wav(path: str | Path, info: dict[str, str] | None = None) -> dict[str, str]:
    """Rewrite a WAV file atomically with RIFF INFO provenance metadata tags.

    Note:
        Metadata tags are easy to strip (for example by re-encoding the audio) and
        are **not** a security mechanism; they only support honest disclosure.

    Args:
        path: Path to an existing WAV file.
        info: Optional metadata mapping supporting ``title``, ``artist``, ``software``,
            ``date``, and ``comment``; defaults to :func:`build_provenance_info`.

    Returns:
        The metadata dictionary that was written.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``path`` is not a readable WAV or ``info`` contains invalid values.
    """
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    tags = build_provenance_info() if info is None else dict(info)
    try:
        with sf.SoundFile(wav_path, mode="r") as src:
            data = src.read(dtype="float32", always_2d=True)
            sr = int(src.samplerate)
            channels = int(src.channels)
            subtype = src.subtype or "PCM_16"
    except (sf.SoundFileError, RuntimeError) as exc:
        raise ValueError(f"Not a readable WAV file: {wav_path}") from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=wav_path.parent, suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        with sf.SoundFile(
            tmp_path,
            mode="w",
            samplerate=sr,
            channels=channels,
            subtype=subtype,
            format="WAV",
        ) as dst:
            for key in _SUPPORTED_TAG_KEYS:
                if key in tags and tags[key] is not None:
                    setattr(dst, key, str(tags[key]))
            dst.write(data)
        tmp_path.replace(wav_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return tags


def read_wav_tags(path: str | Path) -> dict[str, str]:
    """Read RIFF INFO metadata tags back from a WAV file."""
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    with sf.SoundFile(wav_path, mode="r") as src:
        return dict(src.copy_metadata())


def add_audible_chime(
    y: np.ndarray,
    sr: int,
    *,
    enabled: bool = True,
    duration_sec: float = CHIME_DURATION_SEC,
    gap_sec: float = CHIME_GAP_SEC,
    freq_hz: float = CHIME_FREQ_HZ,
    amplitude: float = CHIME_AMPLITUDE,
) -> np.ndarray:
    """Optionally prepend a short, quiet, Hann-windowed sine chime to mark AI speech.

    Args:
        y: 1-D floating-point mono audio array.
        sr: Sample rate in Hz (positive integer).
        enabled: When ``False``, returns an unchanged ``float32`` copy.
        duration_sec: Chime tone duration in seconds (default ``0.18``).
        gap_sec: Silence gap after the chime in seconds (default ``0.07``).
        freq_hz: Chime tone frequency in Hz (default ``880.0``).
        amplitude: Peak chime amplitude in ``(0, 1]`` (default ``0.08``).

    Returns:
        1-D ``float32`` audio array (unchanged length when ``enabled=False``).

    Raises:
        ValueError: If ``y``, ``sr``, or chime parameters are invalid.
    """
    if not isinstance(y, np.ndarray) or y.ndim != 1 or not np.issubdtype(y.dtype, np.floating):
        raise ValueError("y must be a 1-D floating-point NumPy array.")
    if y.size > 0 and not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite samples.")
    sample_rate = _validate_sample_rate(sr, "sr")
    if not isinstance(enabled, bool):
        raise ValueError(f"enabled must be a bool, got {enabled!r}.")

    audio = np.asarray(y, dtype=np.float32)
    if not enabled:
        return audio.copy()

    for name, value in (
        ("duration_sec", duration_sec),
        ("gap_sec", gap_sec),
        ("freq_hz", freq_hz),
        ("amplitude", amplitude),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if duration_sec <= 0.0 or gap_sec < 0.0:
        raise ValueError("duration_sec must be > 0 and gap_sec must be >= 0.")
    if not (0.0 < freq_hz < sample_rate / 2.0):
        raise ValueError(f"freq_hz must be between 0 and Nyquist ({sample_rate / 2.0} Hz).")
    if not (0.0 < amplitude <= 1.0):
        raise ValueError("amplitude must be within (0, 1].")

    n_tone = int(round(duration_sec * sample_rate))
    n_gap = int(round(gap_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n_tone, endpoint=False, dtype=np.float32)
    tone = (amplitude * np.sin(2.0 * math.pi * float(freq_hz) * t)).astype(np.float32)
    if n_tone > 1:
        tone = tone * np.hanning(n_tone).astype(np.float32)
    gap = np.zeros(n_gap, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([tone, gap, audio]), dtype=np.float32)
