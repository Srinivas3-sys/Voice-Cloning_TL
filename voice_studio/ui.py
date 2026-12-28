"""Gradio 6.x web studio skeleton with consent gate and lazy XTTS v2 synthesis."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gradio as gr
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from voice_studio.audio import load_audio
from voice_studio.cloning import (
    CPML_NOTICE,
    MAX_TEXT_CHARS,
    OUTPUT_SAMPLE_RATE,
    XTTSCloner,
    validate_reference_audio,
)
from voice_studio.provenance import add_audible_chime, build_provenance_info, tag_wav
from voice_studio.spectrogram import compute_mel_spectrogram

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "es", "fr", "de", "hi")
CONSENT_ERROR_MSG = (
    "Please tick the consent checkbox confirming this is your own voice "
    "or you have explicit written permission to clone it."
)
CONSENT_NOTICE_MD = (
    "**Consent & Acceptable Use**\n"
    "- **Allowed:** Your own voice, a voice with explicit written permission, or open research "
    "speakers (CMU ARCTIC).\n"
    "- **Not allowed:** Impersonating anyone without written consent, deceptive/fraudulent audio, "
    "or commercial use of CPML 1.0.0 XTTS v2 weights."
)
MAX_AUTO_TRIM_SEC = 15.0
TRIM_TARGET_SEC = 10.0

__all__ = [
    "CONSENT_NOTICE_MD",
    "MAX_AUTO_TRIM_SEC",
    "SUPPORTED_LANGUAGES",
    "TRIM_TARGET_SEC",
    "ValidationIssue",
    "build_app",
    "build_spectrogram_pair",
    "close_figures",
    "detect_gpu_available",
    "prepare_trimmed_reference",
    "run_clone",
    "run_clone_with_plots",
    "validate_inputs",
]


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation finding returned by :func:`validate_inputs`."""

    level: Literal["error", "warning"]
    message: str


def detect_gpu_available() -> bool:
    """Return True if a CUDA GPU appears available without importing ``torch`` or ``TTS``."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "cuda"):
        return bool(torch_mod.cuda.is_available())
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and "GPU " in proc.stdout


def validate_inputs(
    ref_path: str | Path | None,
    text: str,
    *,
    consent: bool = True,
    gpu_available: bool | None = None,
) -> list[ValidationIssue]:
    """Validate UI inputs by reusing :func:`validate_reference_audio` and length constants.

    Args:
        ref_path: Uploaded or recorded reference WAV path.
        text: User prompt text.
        consent: Whether the required consent checkbox is ticked.
        gpu_available: Optional override for GPU availability (probes lazily when ``None``).

    Returns:
        List of :class:`ValidationIssue` findings (empty when everything is clean).
    """
    issues: list[ValidationIssue] = []
    if not consent:
        issues.append(ValidationIssue("error", CONSENT_ERROR_MSG))

    if not isinstance(text, str) or not text.strip():
        issues.append(ValidationIssue("error", "Please enter non-empty text to synthesize."))
    elif len(text.strip()) > MAX_TEXT_CHARS:
        issues.append(
            ValidationIssue(
                "warning",
                f"Text is {len(text.strip())} characters (>{MAX_TEXT_CHARS}); "
                "it will be split automatically into sentence chunks.",
            )
        )

    if not ref_path:
        issues.append(
            ValidationIssue("error", "Please upload or record a 5-10 s reference WAV clip first.")
        )
    else:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                clip = validate_reference_audio(ref_path)
            for item in caught:
                issues.append(ValidationIssue("warning", str(item.message)))
            if clip.duration_sec > MAX_AUTO_TRIM_SEC:
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"Reference clip is {clip.duration_sec:.2f} s "
                        f"(>{MAX_AUTO_TRIM_SEC:.0f} s); "
                        f"trimming to the first {TRIM_TARGET_SEC:.0f} s for cloning.",
                    )
                )
        except (FileNotFoundError, ValueError, OSError) as exc:
            issues.append(ValidationIssue("error", str(exc)))

    has_gpu = detect_gpu_available() if gpu_available is None else gpu_available
    if not has_gpu:
        issues.append(
            ValidationIssue(
                "warning",
                "No CUDA GPU detected; CPU synthesis is roughly 8x slower than GPU. "
                "Consider using the Google Colab T4 notebook.",
            )
        )
    return issues


def prepare_trimmed_reference(
    ref_path: str | Path,
    out_dir: Path,
    *,
    max_sec: float = MAX_AUTO_TRIM_SEC,
    trim_to_sec: float = TRIM_TARGET_SEC,
) -> tuple[Path, bool]:
    """Trim a reference clip longer than ``max_sec`` down to its first ``trim_to_sec`` seconds."""
    src = Path(ref_path)
    clip = load_audio(src, mono=True)
    if clip.duration_sec <= max_sec:
        return src, False
    n_samples = int(round(trim_to_sec * clip.sample_rate))
    out_dir.mkdir(parents=True, exist_ok=True)
    trimmed_path = out_dir / "reference_trimmed.wav"
    sf.write(trimmed_path, clip.samples[:n_samples], clip.sample_rate, subtype="PCM_16")
    return trimmed_path, True


def close_figures(*figs: Figure) -> None:
    """Clear and close headless Matplotlib figures to avoid retaining memory."""
    for fig in figs:
        fig.clear()
        plt.close(fig)


def _render_single_mel_figure(
    mel_db: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    vmin: float,
    vmax: float,
    max_time: float,
    title: str,
) -> Figure:
    fig = Figure(figsize=(6.2, 3.6), dpi=110, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        fmax=sr / 2.0,
        vmin=vmin,
        vmax=vmax,
        ax=ax,
    )
    ax.set_xlim(0.0, max_time)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz, Mel)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    return fig


def build_spectrogram_pair(
    ref_path: str | Path,
    gen_path: str | Path,
    *,
    sr: int = OUTPUT_SAMPLE_RATE,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
) -> tuple[Figure, Figure]:
    """Build reference and generated Mel-spectrogram figures with shared scales.

    Both figures use headless ``Figure`` instances (never registered in ``pyplot``),
    share the same sample rate, dB color limits (``vmin``/``vmax``), and time span
    (``0.0`` to ``max(ref_duration, gen_duration)``).

    Args:
        ref_path: Path to the reference WAV file.
        gen_path: Path to the generated WAV file.
        sr: Shared sample rate in Hz (default ``24000``).
        n_fft: STFT FFT window size.
        hop_length: STFT hop size in samples.
        n_mels: Number of Mel frequency bands.

    Returns:
        Tuple of ``(reference_figure, generated_figure)``.
    """
    ref_clip = load_audio(ref_path, target_sr=sr, mono=True)
    gen_clip = load_audio(gen_path, target_sr=sr, mono=True)
    ref_mel = compute_mel_spectrogram(
        ref_clip.samples, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    gen_mel = compute_mel_spectrogram(
        gen_clip.samples, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    vmin = float(min(ref_mel.min(), gen_mel.min()))
    vmax = float(max(ref_mel.max(), gen_mel.max()))
    max_time = max(ref_clip.duration_sec, gen_clip.duration_sec)

    ref_fig = _render_single_mel_figure(
        ref_mel,
        sr=sr,
        hop_length=hop_length,
        vmin=vmin,
        vmax=vmax,
        max_time=max_time,
        title=f"Reference Mel-Spectrogram ({Path(ref_path).name})",
    )
    gen_fig = _render_single_mel_figure(
        gen_mel,
        sr=sr,
        hop_length=hop_length,
        vmin=vmin,
        vmax=vmax,
        max_time=max_time,
        title=f"Generated Mel-Spectrogram ({Path(gen_path).name})",
    )
    return ref_fig, gen_fig


def run_clone(
    ref_path: str | Path | None,
    text: str,
    language: str = "en",
    denoise: bool = False,
    consent: bool = False,
    cloner: XTTSCloner | None = None,
    *,
    chime: bool = False,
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
    issues = validate_inputs(ref_path, text, consent=consent)
    errors = [issue.message for issue in issues if issue.level == "error"]
    if errors:
        raise gr.Error(" ".join(errors))
    warn_notes = [issue.message for issue in issues if issue.level == "warning"]

    assert ref_path is not None
    active_cloner = cloner if cloner is not None else XTTSCloner()
    target_dir = output_dir if output_dir is not None else Path(tempfile.mkdtemp())
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        effective_ref, trimmed = prepare_trimmed_reference(ref_path, target_dir)
        audio, sr = active_cloner.synthesize_long(
            text,
            effective_ref,
            language=language,
            denoise=bool(denoise),
        )
        audio = add_audible_chime(audio, sr, enabled=bool(chime))
        out_wav = target_dir / "cloned_output.wav"
        sf.write(out_wav, audio, sr, subtype="PCM_16")
        tag_wav(out_wav, build_provenance_info())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        raise gr.Error(str(exc)) from exc

    duration_sec = len(audio) / sr if sr > 0 else 0.0
    status = (
        f"Generated {duration_sec:.2f} s at {sr} Hz "
        f"(language={language}, denoise={'on' if denoise else 'off'}"
        f"{', chime=on' if chime else ''}"
        f"{', ref=trimmed to 10 s' if trimmed else ''})."
    )
    if warn_notes:
        status = f"{status} Notices: {' | '.join(warn_notes)}"
    return str(out_wav), status


def run_clone_with_plots(
    ref_path: str | Path | None,
    text: str,
    language: str = "en",
    denoise: bool = False,
    consent: bool = False,
    cloner: XTTSCloner | None = None,
    *,
    chime: bool = False,
    output_dir: Path | None = None,
) -> tuple[str, str, Figure, Figure]:
    """Run ``run_clone`` and return aligned reference vs. generated Mel-spectrograms."""
    out_wav, status = run_clone(
        ref_path,
        text,
        language,
        denoise,
        consent,
        cloner,
        chime=chime,
        output_dir=output_dir,
    )
    assert ref_path is not None
    ref_fig, gen_fig = build_spectrogram_pair(ref_path, out_wav)
    return out_wav, status, ref_fig, gen_fig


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
        chime: bool,
        consent: bool,
    ) -> tuple[str, str, Figure, Figure]:
        if holder["cloner"] is None:
            holder["cloner"] = XTTSCloner()
        return run_clone_with_plots(
            ref_path, text, language, denoise, consent, holder["cloner"], chime=chime
        )

    with gr.Blocks(title="Voice Cloning & Speech Synthesis Studio") as demo:
        gr.Markdown(
            f"# Voice Cloning & Speech Synthesis Studio\n{CPML_NOTICE}\n\n{CONSENT_NOTICE_MD}"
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
                chime_cb = gr.Checkbox(
                    label="Prepend short audible AI chime (off by default)",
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
        with gr.Row():
            ref_plot = gr.Plot(label="Reference Mel-Spectrogram")
            gen_plot = gr.Plot(label="Generated Mel-Spectrogram")

        gen_btn.click(
            fn=_on_generate,
            inputs=[ref_audio, text_input, language_dd, denoise_cb, chime_cb, consent_cb],
            outputs=[out_audio, status_box, ref_plot, gen_plot],
        )
    return demo
