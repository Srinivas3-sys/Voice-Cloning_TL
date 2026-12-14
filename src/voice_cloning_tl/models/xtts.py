"""Lazy-loading XTTS v2 wrapper for zero-shot voice cloning inference."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf

from voice_cloning_tl.utils.device import select_device

DEFAULT_XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
CPML_NOTICE = (
    "XTTS v2 weights use the non-commercial CPML license "
    "(https://tts-hub.github.io/cpml). Coqui TTS prompts interactively to accept "
    "the license on first download unless already accepted."
)

__all__ = [
    "CPML_NOTICE",
    "DEFAULT_XTTS_MODEL",
    "SynthesisResult",
    "TTSBackend",
    "XTTSWrapper",
]


class TTSBackend(Protocol):
    """Minimal Coqui TTS backend contract used by XTTSWrapper."""

    def tts_to_file(
        self, *, text: str, speaker_wav: str | list[str], language: str, file_path: str
    ) -> Any:
        """Synthesize speech to file_path conditioned on speaker_wav."""


@dataclass(frozen=True)
class SynthesisResult:
    """Metadata returned by an XTTS synthesis call."""

    output_path: Path
    text: str
    speaker_wav: tuple[Path, ...]
    language: str
    device: str
    elapsed_sec: float


def _default_backend_factory(model_name: str, device: str) -> TTSBackend:
    """Lazily import Coqui TTS and move the model onto device."""
    from TTS.api import TTS

    return TTS(model_name).to(device)


def _require_text(value: str, name: str) -> str:
    """Validate that value is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _normalize_speaker_wavs(speaker_wav: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    """Validate and normalize one or more existing speaker reference WAV paths."""
    if isinstance(speaker_wav, (str, Path)):
        raw_paths: Sequence[str | Path] = (speaker_wav,)
    elif isinstance(speaker_wav, Sequence) and not isinstance(speaker_wav, (bytes, bytearray)):
        raw_paths = speaker_wav
    else:
        raise TypeError("speaker_wav must be a path or a sequence of paths.")
    if not raw_paths:
        raise ValueError("speaker_wav must contain at least one audio file path.")

    paths: list[Path] = []
    for item in raw_paths:
        if not isinstance(item, (str, Path)) or (isinstance(item, str) and not item.strip()):
            raise ValueError(f"Invalid speaker_wav entry: {item!r}.")
        path = Path(item)
        if not path.is_file():
            raise FileNotFoundError(f"Speaker reference audio not found: {path}")
        paths.append(path)
    return tuple(paths)


def _apply_peak_limit(output_path: Path, peak_limit: float | None) -> None:
    """Rescale output audio in-place when its peak amplitude exceeds peak_limit."""
    if not peak_limit or not output_path.is_file():
        return
    audio, sample_rate = sf.read(output_path)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= peak_limit:
        return
    # Slight headroom avoids PCM_16/float32 quantization rounding back above peak_limit.
    target = peak_limit * (1.0 - 4e-5)
    sf.write(
        output_path, audio * (target / peak), sample_rate, subtype=sf.info(output_path).subtype
    )


class XTTSWrapper:
    """Lazy-loading XTTS v2 inference wrapper."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_XTTS_MODEL,
        device: str = "auto",
        language: str = "en",
        backend_factory: Callable[[str, str], TTSBackend] | None = None,
        peak_limit: float | None = 0.98,
    ) -> None:
        """Store configuration without loading weights or touching CUDA."""
        self.model_name = _require_text(model_name, "model_name")
        self.device_request = device
        self.language = _require_text(language, "language")
        if peak_limit is not None and (
            isinstance(peak_limit, bool)
            or not isinstance(peak_limit, (int, float))
            or not math.isfinite(peak_limit)
            or not 0.0 < peak_limit <= 1.0
        ):
            raise ValueError(f"peak_limit must be in (0, 1] or None, got {peak_limit!r}.")
        self.peak_limit = None if peak_limit is None else float(peak_limit)
        self._backend_factory = backend_factory or _default_backend_factory
        self._backend: TTSBackend | None = None
        self._device: str | None = None
        self._notice_printed = False

    def load(self) -> TTSBackend:
        """Resolve execution device, print CPML notice once, and instantiate backend."""
        if self._backend is not None:
            return self._backend
        resolved_device = select_device(self.device_request)
        if not self._notice_printed:
            print(CPML_NOTICE)
            self._notice_printed = True
        self._backend = self._backend_factory(self.model_name, resolved_device)
        self._device = resolved_device
        return self._backend

    def synthesize(
        self,
        text: str,
        speaker_wav: str | Path | Sequence[str | Path],
        output_path: str | Path,
        *,
        language: str | None = None,
    ) -> SynthesisResult:
        """Validate inputs, lazily load backend, synthesize WAV, and enforce peak_limit."""
        _require_text(text, "text")
        lang = _require_text(self.language if language is None else language, "language")
        speakers = _normalize_speaker_wavs(speaker_wav)
        if not isinstance(output_path, (str, Path)) or (
            isinstance(output_path, str) and not output_path.strip()
        ):
            raise ValueError("output_path must be a non-empty path.")
        out_path = Path(output_path)
        if out_path.exists() and out_path.is_dir():
            raise ValueError(f"output_path points to a directory: {out_path}")

        backend = self.load()
        if self._device is None:
            raise RuntimeError("Backend loaded without a resolved device.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        speaker_arg: str | list[str] = (
            str(speakers[0]) if len(speakers) == 1 else [str(p) for p in speakers]
        )

        started = time.perf_counter()
        backend.tts_to_file(
            text=text, speaker_wav=speaker_arg, language=lang, file_path=str(out_path)
        )
        _apply_peak_limit(out_path, self.peak_limit)
        return SynthesisResult(
            output_path=out_path,
            text=text,
            speaker_wav=speakers,
            language=lang,
            device=self._device,
            elapsed_sec=time.perf_counter() - started,
        )
