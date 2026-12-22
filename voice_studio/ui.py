"""Gradio 6.x web studio skeleton with consent gate and lazy XTTS v2 synthesis."""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr
import soundfile as sf

from voice_studio.cloning import CPML_NOTICE, XTTSCloner

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "es", "fr", "de", "hi")
CONSENT_ERROR_MSG = (
    "Please tick the consent checkbox confirming this is your own voice "
    "or you have explicit written permission to clone it."
)

__all__ = ["SUPPORTED_LANGUAGES", "build_app", "run_clone"]


def run_clone(
    ref_path: str | Path | None,
    text: str,
    language: str = "en",
    denoise: bool = False,
    consent: bool = False,
    cloner: XTTSCloner | None = None,
    *,
    output_dir: Path | None = None,
) -> tuple[str, str]:
    """Validate UI inputs, run lazy zero-shot cloning, and save a 24 kHz mono WAV.

    Args:
        ref_path: Path to the uploaded or recorded reference WAV clip.
        text: Non-empty text prompt to synthesize.
        language: Language code passed to XTTS v2 (for example ``"en"``).
        denoise: Apply optional ``noisereduce`` cleaning to reference (default ``False``).
        consent: Required confirmation flag; synthesis is blocked unless ``True``.
        cloner: Optional injected :class:`XTTSCloner` (created lazily when ``None``).
        output_dir: Optional directory for the generated WAV (defaults to a temp dir).

    Returns:
        Tuple of ``(output_wav_path, status_message)``.

    Raises:
        gr.Error: If consent is unchecked, inputs are missing/invalid, or synthesis fails.
    """
    if not consent:
        raise gr.Error(CONSENT_ERROR_MSG)
    if not ref_path:
        raise gr.Error("Please upload or record a 5-10 s reference WAV clip first.")
    if not isinstance(text, str) or not text.strip():
        raise gr.Error("Please enter non-empty text to synthesize.")

    active_cloner = cloner if cloner is not None else XTTSCloner()
    try:
        audio, sr = active_cloner.synthesize_long(
            text,
            ref_path,
            language=language,
            denoise=bool(denoise),
        )
        target_dir = output_dir if output_dir is not None else Path(tempfile.mkdtemp())
        target_dir.mkdir(parents=True, exist_ok=True)
        out_wav = target_dir / "cloned_output.wav"
        sf.write(out_wav, audio, sr, subtype="PCM_16")
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        raise gr.Error(str(exc)) from exc

    duration_sec = len(audio) / sr if sr > 0 else 0.0
    status = (
        f"Generated {duration_sec:.2f} s at {sr} Hz "
        f"(language={language}, denoise={'on' if denoise else 'off'})."
    )
    return str(out_wav), status


def build_app(cloner: XTTSCloner | None = None) -> gr.Blocks:
    """Build the Gradio 6.x Voice Cloning & Speech Synthesis Studio without loading XTTS.

    Args:
        cloner: Optional :class:`XTTSCloner` instance (e.g. a CPU fake backend).
            When ``None``, a lazy :class:`XTTSCloner` is created only when the user
            clicks **Generate Cloned Speech**.

    Returns:
        Unlaunched ``gr.Blocks`` application instance.
    """
    holder: dict[str, XTTSCloner | None] = {"cloner": cloner}

    def _on_generate(
        ref_path: str | None,
        text: str,
        language: str,
        denoise: bool,
        consent: bool,
    ) -> tuple[str, str]:
        if holder["cloner"] is None:
            holder["cloner"] = XTTSCloner()
        return run_clone(ref_path, text, language, denoise, consent, holder["cloner"])

    with gr.Blocks(title="Voice Cloning & Speech Synthesis Studio") as demo:
        gr.Markdown(
            "# Voice Cloning & Speech Synthesis Studio\n"
            f"{CPML_NOTICE}\n\n"
            "**Consent rule:** Clone only your own voice, voices with explicit written "
            "permission, or open research voices (CMU ARCTIC)."
        )
        with gr.Row():
            with gr.Column():
                ref_audio = gr.Audio(
                    label="Reference Voice (5-10 s mono WAV)",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                text_input = gr.Textbox(
                    label="Text to Synthesize",
                    lines=3,
                    placeholder="Type the sentence(s) to speak in the reference voice...",
                )
                language_dd = gr.Dropdown(
                    label="Language",
                    choices=list(SUPPORTED_LANGUAGES),
                    value="en",
                )
                denoise_cb = gr.Checkbox(
                    label="Denoise reference audio (experimental, off by default)",
                    value=False,
                )
                consent_cb = gr.Checkbox(
                    label=(
                        "I confirm this is my own voice or I have explicit written consent "
                        "to clone it (required)."
                    ),
                    value=False,
                )
                gen_btn = gr.Button("Generate Cloned Speech", variant="primary")
            with gr.Column():
                out_audio = gr.Audio(label="Generated Speech (24 kHz)", type="filepath")
                status_box = gr.Textbox(label="Status", interactive=False)

        gen_btn.click(
            fn=_on_generate,
            inputs=[ref_audio, text_input, language_dd, denoise_cb, consent_cb],
            outputs=[out_audio, status_box],
        )
    return demo
