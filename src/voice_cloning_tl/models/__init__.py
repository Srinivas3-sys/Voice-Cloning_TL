"""Model wrappers for pretrained zero-shot and fine-tuned TTS synthesis."""

from __future__ import annotations

from voice_cloning_tl.models.xtts import (
    CPML_NOTICE,
    DEFAULT_XTTS_MODEL,
    SynthesisResult,
    TTSBackend,
    XTTSWrapper,
)

__all__ = [
    "CPML_NOTICE",
    "DEFAULT_XTTS_MODEL",
    "SynthesisResult",
    "TTSBackend",
    "XTTSWrapper",
]
