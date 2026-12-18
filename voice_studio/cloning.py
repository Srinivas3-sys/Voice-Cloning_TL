"""Lazy-loading XTTS v2 wrapper for zero-shot voice cloning."""

from __future__ import annotations

import os
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import librosa
import numpy as np
import soundfile as sf

from voice_studio.audio import AudioClip, load_audio

DEFAULT_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
OUTPUT_SAMPLE_RATE = 24000
REFERENCE_SAMPLE_RATE = 22050
MIN_REF_DURATION_SEC = 3.0
RECOMMENDED_MIN_SEC = 5.0
RECOMMENDED_MAX_SEC = 10.0
MIN_REF_RMS = 0.01
CLIP_THRESHOLD = 0.999
MAX_CLIP_RATIO = 0.01
PEAK_LIMIT = 0.98
CPML_ENV_VAR = "COQUI_TOS_AGREED"
CPML_NOTICE = (
    "Notice: XTTS v2 pretrained weights use the non-commercial Coqui Public Model License "
    "(CPML 1.0.0: https://tts-hub.github.io/cpml) for non-commercial / research use only."
)

__all__ = [
    "CPML_NOTICE",
    "DEFAULT_MODEL_NAME",
    "MIN_REF_DURATION_SEC",
    "OUTPUT_SAMPLE_RATE",
    "RECOMMENDED_MAX_SEC",
    "RECOMMENDED_MIN_SEC",
    "CloningBackend",
    "XTTSCloner",
    "validate_reference_audio",
]


class CloningBackend(Protocol):
    """Minimal backend contract used by :class:`XTTSCloner`."""

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        """Generate speech audio conditioned on ``ref_wav`` and return ``(samples, sr)``."""


class _CoquiXTTSBackend:
    """Adapter wrapping Coqui ``TTS`` into the :class:`CloningBackend` protocol."""

    def __init__(self, tts: Any) -> None:
        self._tts = tts

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        wav = self._tts.tts(text=text, speaker_wav=str(ref_wav), language=language)
        return np.asarray(wav, dtype=np.float32), OUTPUT_SAMPLE_RATE


def _load_xtts_backend(model_name: str, device: str) -> CloningBackend:
    """Lazily import Coqui ``TTS`` and ``torch`` and load XTTS v2 weights once."""
    import torch
    from TTS.api import TTS

    resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    tts = TTS(model_name).to(resolved)
    return _CoquiXTTSBackend(tts)


def validate_reference_audio(
    ref_wav: str | Path,
    *,
    target_sr: int = REFERENCE_SAMPLE_RATE,
) -> AudioClip:
    """Load and validate a reference clip for zero-shot voice cloning.

    Thresholds:
        - Hard error if duration < ``3.0 s`` (``MIN_REF_DURATION_SEC``).
        - ``UserWarning`` if duration is outside ``5.0–10.0 s``.
        - Hard error if RMS < ``0.01`` (silent) or > ``1%`` samples exceed ``0.999`` (clipped).

    Args:
        ref_wav: Path to the input reference audio file.
        target_sr: Sample rate in Hz to resample the mono reference to.

    Returns:
        Validated mono ``AudioClip`` at ``target_sr``.

    Raises:
        FileNotFoundError: If ``ref_wav`` does not exist.
        ValueError: If the clip is under 3 s, silent, heavily clipped, or unreadable.
    """
    clip = load_audio(ref_wav, target_sr=target_sr, mono=True)
    if clip.duration_sec < MIN_REF_DURATION_SEC:
        raise ValueError(
            f"Reference clip is too short ({clip.duration_sec:.2f}s < {MIN_REF_DURATION_SEC}s): "
            f"{ref_wav}"
        )
    if clip.duration_sec < RECOMMENDED_MIN_SEC or clip.duration_sec > RECOMMENDED_MAX_SEC:
        warnings.warn(
            f"Reference clip duration is {clip.duration_sec:.2f}s; "
            f"{RECOMMENDED_MIN_SEC:.0f}-{RECOMMENDED_MAX_SEC:.0f}s is recommended.",
            UserWarning,
            stacklevel=2,
        )

    rms = float(np.sqrt(np.mean(np.square(clip.samples, dtype=np.float64))))
    if rms < MIN_REF_RMS:
        raise ValueError(f"Reference clip is silent or too quiet (RMS={rms:.4f}): {ref_wav}")

    clip_ratio = float(np.mean(np.abs(clip.samples) >= CLIP_THRESHOLD))
    if clip_ratio > MAX_CLIP_RATIO:
        raise ValueError(
            f"Reference clip is clipped ({clip_ratio * 100:.1f}% samples >= {CLIP_THRESHOLD}): "
            f"{ref_wav}"
        )
    return clip


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


class XTTSCloner:
    """Lazy-loading XTTS v2 wrapper for zero-shot voice cloning.

    Args:
        model_name: Coqui TTS model identifier.
        device: Execution device (``"auto"``, ``"cpu"``, or ``"cuda"``).
        backend: Optional :class:`CloningBackend` instance or zero-arg factory for testing.

    Raises:
        ValueError: If ``model_name`` is empty or ``device`` is unsupported.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        backend: CloningBackend | Callable[[], CloningBackend] | None = None,
    ) -> None:
        self.model_name = _require_non_empty_str(model_name, "model_name")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}.")
        self.device = device
        self._backend_spec = backend
        self._backend: CloningBackend | None = None
        self._notice_printed = False

    def _get_backend(self) -> CloningBackend:
        if self._backend is None:
            if self._backend_spec is None:
                self._backend = _load_xtts_backend(self.model_name, self.device)
            elif callable(self._backend_spec):
                self._backend = self._backend_spec()
            else:
                self._backend = self._backend_spec
        return self._backend

    def synthesize(
        self,
        text: str,
        ref_wav: str | Path,
        language: str = "en",
    ) -> tuple[np.ndarray, int]:
        """Synthesize speech in the reference clip's voice for ``text``.

        Args:
            text: Non-empty text prompt to speak.
            ref_wav: Path to a mono-able, non-silent, unclipped reference clip (>= 3 s).
            language: Language code passed to XTTS v2 (for example ``"en"``).

        Returns:
            Tuple of ``(samples, 24000)`` where ``samples`` is a 1-D ``float32`` array.

        Raises:
            FileNotFoundError: If ``ref_wav`` does not exist.
            ValueError: If ``text``, ``language``, or ``ref_wav`` fails validation.
            RuntimeError: If ``COQUI_TOS_AGREED`` is not set to ``'1'`` by the user.
        """
        prompt = _require_non_empty_str(text, "text")
        lang = _require_non_empty_str(language, "language")
        if os.environ.get(CPML_ENV_VAR) != "1":
            raise RuntimeError(
                "Coqui CPML 1.0.0 non-commercial license has not been accepted. "
                "Read https://tts-hub.github.io/cpml and set environment variable "
                "COQUI_TOS_AGREED to '1' inline before running."
            )

        clip = validate_reference_audio(ref_wav)
        if not self._notice_printed:
            print(CPML_NOTICE)
            self._notice_printed = True

        backend = self._get_backend()
        with tempfile.TemporaryDirectory() as tmp_dir:
            prepared_ref = Path(tmp_dir) / "reference.wav"
            sf.write(prepared_ref, clip.samples, clip.sample_rate, subtype="PCM_16")
            raw_audio, raw_sr = backend.synthesize(text=prompt, ref_wav=prepared_ref, language=lang)

        audio = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
        if raw_sr != OUTPUT_SAMPLE_RATE and audio.size > 0:
            audio = np.asarray(
                librosa.resample(audio, orig_sr=raw_sr, target_sr=OUTPUT_SAMPLE_RATE),
                dtype=np.float32,
            )
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > PEAK_LIMIT:
            audio = audio * np.float32(PEAK_LIMIT / peak)
        return audio, OUTPUT_SAMPLE_RATE
