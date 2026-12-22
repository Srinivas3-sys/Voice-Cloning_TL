"""Lazy-loading XTTS v2 wrapper for zero-shot voice cloning."""

from __future__ import annotations

import math
import os
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import librosa
import numpy as np
import soundfile as sf

from voice_studio.audio import AudioClip, _validate_sample_rate, load_audio
from voice_studio.text import DEFAULT_MAX_CHARS, split_sentences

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
MAX_TEXT_CHARS = 250
DEFAULT_PAUSE_SEC = 0.25
CPML_ENV_VAR = "COQUI_TOS_AGREED"
CPML_NOTICE = (
    "Notice: XTTS v2 pretrained weights use the non-commercial Coqui Public Model License "
    "(CPML 1.0.0: https://tts-hub.github.io/cpml) for non-commercial / research use only."
)

__all__ = [
    "CPML_NOTICE",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_PAUSE_SEC",
    "MAX_TEXT_CHARS",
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


def _to_mono_float32(raw_audio: Any) -> np.ndarray:
    """Convert a list, numpy array, or tensor-like audio output to finite 1-D float32 mono.

    Args:
        raw_audio: Audio samples returned by a TTS backend (list, ndarray, or tensor-like).

    Returns:
        1-D ``float32`` mono numpy array.

    Raises:
        ValueError: If dimensionality exceeds 2-D or samples contain NaN/Inf.
    """
    value = raw_audio
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()

    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim == 2:
        axis = 0 if arr.shape[0] <= 2 and arr.shape[1] > 2 else 1
        arr = arr.mean(axis=axis, dtype=np.float32)
    elif arr.ndim > 2:
        raise ValueError(f"Backend returned {arr.ndim}-D audio; expected 1-D or 2-D.")

    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Synthesized audio contains non-finite samples.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _normalize_output_audio(raw_audio: Any, raw_sr: int) -> tuple[np.ndarray, int]:
    """Normalize backend audio to mono float32 at ``OUTPUT_SAMPLE_RATE`` with peak guard."""
    sr = _validate_sample_rate(raw_sr, "raw_sr")
    audio = _to_mono_float32(raw_audio)
    if sr != OUTPUT_SAMPLE_RATE and audio.size > 0:
        audio = np.asarray(
            librosa.resample(audio, orig_sr=sr, target_sr=OUTPUT_SAMPLE_RATE),
            dtype=np.float32,
        )
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > PEAK_LIMIT:
        audio = audio * np.float32(PEAK_LIMIT / peak)
    return np.ascontiguousarray(audio, dtype=np.float32), OUTPUT_SAMPLE_RATE


class _CoquiXTTSBackend:
    """Adapter wrapping Coqui ``TTS`` into the :class:`CloningBackend` protocol."""

    def __init__(self, tts: Any) -> None:
        self._tts = tts

    def synthesize(self, *, text: str, ref_wav: Path, language: str) -> tuple[np.ndarray, int]:
        wav = self._tts.tts(text=text, speaker_wav=str(ref_wav), language=language)
        return _to_mono_float32(wav), OUTPUT_SAMPLE_RATE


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
    """Load, downmix explicitly to mono, and validate a reference clip for zero-shot cloning.

    Multi-channel inputs are explicitly averaged across channels into 1-D mono float32
    before resampling to ``target_sr``. Thresholds:
        - Hard error if samples are non-finite (NaN/Inf) or duration < ``3.0 s``.
        - ``UserWarning`` if duration is outside ``5.0–10.0 s``.
        - Hard error if RMS < ``0.01`` (silent) or > ``1%`` samples exceed ``0.999`` (clipped).

    Args:
        ref_wav: Path to the input reference audio file.
        target_sr: Sample rate in Hz to resample the mono reference to.

    Returns:
        Validated mono ``AudioClip`` at ``target_sr``.

    Raises:
        FileNotFoundError: If ``ref_wav`` does not exist.
        ValueError: If the clip is under 3 s, non-finite, silent, clipped, or unreadable.
    """
    clip = load_audio(ref_wav, target_sr=target_sr, mono=True)
    if clip.samples.ndim != 1 or not np.all(np.isfinite(clip.samples)):
        raise ValueError(f"Reference clip must be finite 1-D mono audio: {ref_wav}")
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
        require_license: Enforce ``COQUI_TOS_AGREED`` check (always required for real XTTS).
        show_notice: Print :data:`CPML_NOTICE` once on first synthesis call.

    Raises:
        ValueError: If ``model_name`` is empty, ``device`` is unsupported, or
            ``require_license=False`` is requested without a test ``backend``.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        backend: CloningBackend | Callable[[], CloningBackend] | None = None,
        require_license: bool = True,
        show_notice: bool = True,
    ) -> None:
        self.model_name = _require_non_empty_str(model_name, "model_name")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}.")
        if backend is None and not require_license:
            raise ValueError("require_license cannot be False when using the real XTTS backend.")
        self.device = device
        self._backend_spec = backend
        self._backend: CloningBackend | None = None
        self._require_license = require_license
        self._show_notice = show_notice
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

    def _check_license_and_prepare(
        self,
        ref_wav: str | Path,
        language: str,
        *,
        denoise: bool = False,
    ) -> tuple[str, AudioClip]:
        lang = _require_non_empty_str(language, "language")
        if self._require_license and os.environ.get(CPML_ENV_VAR) != "1":
            raise RuntimeError(
                "Coqui CPML 1.0.0 non-commercial license has not been accepted. "
                "Read https://tts-hub.github.io/cpml and set environment variable "
                "COQUI_TOS_AGREED to '1' inline before running."
            )
        clip = validate_reference_audio(ref_wav)
        if denoise:
            from voice_studio.denoise import clean_reference

            cleaned = clean_reference(clip.samples, clip.sample_rate)
            clip = AudioClip(
                samples=cleaned,
                sample_rate=clip.sample_rate,
                duration_sec=clip.duration_sec,
                channels=clip.channels,
            )
        if self._show_notice and not self._notice_printed:
            print(CPML_NOTICE)
            self._notice_printed = True
        return lang, clip

    def _synthesize_chunks(
        self,
        chunks: list[str],
        clip: AudioClip,
        language: str,
        *,
        on_chunk: Callable[[int, int, str, float], None] | None = None,
    ) -> list[np.ndarray]:
        backend = self._get_backend()
        rendered: list[np.ndarray] = []
        total = len(chunks)
        with tempfile.TemporaryDirectory() as tmp_dir:
            prepared_ref = Path(tmp_dir) / "reference.wav"
            sf.write(prepared_ref, clip.samples, clip.sample_rate, subtype="PCM_16")
            for idx, chunk in enumerate(chunks, start=1):
                t0 = time.perf_counter()
                raw_audio, raw_sr = backend.synthesize(
                    text=chunk, ref_wav=prepared_ref, language=language
                )
                audio, _ = _normalize_output_audio(raw_audio, raw_sr)
                elapsed = time.perf_counter() - t0
                if on_chunk is not None:
                    on_chunk(idx, total, chunk, elapsed)
                rendered.append(audio)
        return rendered

    def synthesize(
        self,
        text: str,
        ref_wav: str | Path,
        language: str = "en",
        *,
        denoise: bool = False,
    ) -> tuple[np.ndarray, int]:
        """Synthesize speech in the reference clip's voice for ``text``.

        Args:
            text: Non-empty text prompt to speak.
            ref_wav: Path to a mono-able, non-silent, unclipped reference clip (>= 3 s).
            language: Language code passed to XTTS v2 (for example ``"en"``).
            denoise: Apply optional ``noisereduce`` cleaning to reference (default ``False``).

        Returns:
            Tuple of ``(samples, 24000)`` where ``samples`` is a 1-D ``float32`` array.

        Raises:
            FileNotFoundError: If ``ref_wav`` does not exist.
            ValueError: If ``text``, ``language``, or ``ref_wav`` fails validation.
            RuntimeError: If ``COQUI_TOS_AGREED`` is not set to ``'1'`` by the user.
        """
        prompt = _require_non_empty_str(text, "text")
        if len(prompt) > MAX_TEXT_CHARS:
            warnings.warn(
                f"Input text is {len(prompt)} characters (>{MAX_TEXT_CHARS}); "
                "XTTS v2 works best on shorter prompts. Split long text into sentences.",
                UserWarning,
                stacklevel=2,
            )
        lang, clip = self._check_license_and_prepare(ref_wav, language, denoise=denoise)
        [audio] = self._synthesize_chunks([prompt], clip, lang)
        return audio, OUTPUT_SAMPLE_RATE

    def synthesize_long(
        self,
        text: str,
        ref_wav: str | Path,
        language: str = "en",
        *,
        max_chars: int = DEFAULT_MAX_CHARS,
        pause_sec: float = DEFAULT_PAUSE_SEC,
        denoise: bool = False,
        on_chunk: Callable[[int, int, str, float], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        """Split long text into sentence chunks, synthesize each, and join with pauses.

        Args:
            text: Non-empty text prompt (may span multiple sentences).
            ref_wav: Path to a mono-able, non-silent, unclipped reference clip (>= 3 s).
            language: Language code passed to XTTS v2 (for example ``"en"``).
            max_chars: Maximum character length per sentence chunk passed to XTTS.
            pause_sec: Silence duration in seconds inserted between synthesized chunks.
            denoise: Apply optional ``noisereduce`` cleaning to reference (default ``False``).
            on_chunk: Optional callback invoked after each chunk as
                ``on_chunk(index_1_based, total_chunks, chunk_text, elapsed_sec)``.

        Returns:
            Tuple of ``(samples, 24000)`` where ``samples`` is a 1-D ``float32`` array.

        Raises:
            FileNotFoundError: If ``ref_wav`` does not exist.
            ValueError: If ``text``, ``language``, ``max_chars``, ``pause_sec``, or
                ``ref_wav`` fails validation.
            RuntimeError: If ``COQUI_TOS_AGREED`` is not set to ``'1'`` by the user.
        """
        if (
            isinstance(pause_sec, bool)
            or not isinstance(pause_sec, (int, float))
            or not math.isfinite(pause_sec)
            or pause_sec < 0.0
        ):
            raise ValueError(f"pause_sec must be a finite number >= 0, got {pause_sec!r}.")
        chunks = split_sentences(text, max_chars=max_chars)
        if not chunks:
            raise ValueError("text must be a non-empty string.")
        lang, clip = self._check_license_and_prepare(ref_wav, language, denoise=denoise)
        segments = self._synthesize_chunks(chunks, clip, lang, on_chunk=on_chunk)
        if len(segments) == 1 or pause_sec == 0.0:
            return np.concatenate(segments), OUTPUT_SAMPLE_RATE

        pause = np.zeros(int(round(pause_sec * OUTPUT_SAMPLE_RATE)), dtype=np.float32)
        parts: list[np.ndarray] = []
        for idx, segment in enumerate(segments):
            if idx > 0:
                parts.append(pause)
            parts.append(segment)
        return np.concatenate(parts), OUTPUT_SAMPLE_RATE
