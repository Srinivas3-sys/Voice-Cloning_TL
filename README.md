# Voice Cloning & Speech Synthesis Studio

A beginner-friendly 4-week **Voice Cloning & Speech Synthesis Studio** project built around audio digital signal processing (waveforms, FFTs, Mel-spectrograms), zero-shot voice cloning with XTTS v2 on Colab, and an interactive Gradio web studio with input noise cleaning and visual spectrogram comparison.

## 4-Week Roadmap (Planned)

1. **Week 1 — Sound Waves, FFT & Spectrograms:** Load `.wav` audio with Python/`librosa`, plot waveforms, FFT magnitude spectra, and Mel-spectrograms (`analyze.py`), and compare two speakers side by side.
2. **Week 2 — Zero-Shot Voice Cloning MVP:** Clone a voice from a clean 5–10 s mono reference clip using pretrained XTTS v2 (`clone.py` and a free Colab T4 notebook).
3. **Week 3 — Interactive Studio UI & Comparison:** Wrap zero-shot cloning in Gradio (`app.py`) with `noisereduce` input cleaning and side-by-side original vs. generated Mel-spectrograms.
4. **Week 4 — Ethics, Polish & Demo:** Gate generation behind an explicit consent checkbox, add basic provenance metadata/chime options, finalize tests and docs, and record a 2-minute demo video.

## Planned Layout

- `analyze.py`, `clone.py`, `app.py` — simple entry-point scripts for Week 1 analysis, Week 2 CLI cloning, and Week 3–4 Gradio UI.
- `voice_studio/` — small single-purpose modules (`audio.py`, `cloning.py`, `ui.py`).
- `notebooks/`, `tests/` — Colab MVP notebook and fast CPU-only tests on synthetic audio.

## Setup

```bash
pip install -e ".[dev]"
# Optional: needed for zero-shot XTTS v2 synthesis (CPU/GPU)
pip install -e ".[tts]"
```

## Week 1 Milestone: Analyze a Clip

```bash
python analyze.py path/to/clip.wav --out outputs/ --n-mels 128 --n-fft 2048 --hop 512
```

Saves `<stem>_waveform.png`, `<stem>_spectrum.png`, and `<stem>_mel.png` (for example, `outputs/ref_slt_single_mel.png`) and prints duration, sample rate, channels, peak amplitude, and dominant frequency.

## Compare Two Voices

```bash
# Compare any two WAV files
python compare.py voice_a.wav voice_b.wav --out outputs/ --label-a slt --label-b bdl

# Fetch individual CMU ARCTIC utterances (no tarballs, 5 MB cap) and use presets
python scripts/fetch_arctic.py --speakers slt bdl ksp awb --utts a0001 a0002 --out data/arctic
python compare.py --preset gender --out outputs/   # slt (US female) vs bdl (US male)
python compare.py --preset accent --out outputs/   # ksp (Indian male) vs awb (Scottish male)
```

Saves a shared-scale 3x2 comparison grid (`waveform`, `Mel-spectrogram`, and `Mel + F0 pitch contour`) and prints a summary table of median F0, F0 range, duration, and voiced %.

## Zero-Shot Voice Cloning (XTTS v2)

```python
from voice_studio.cloning import XTTSCloner

cloner = XTTSCloner()  # lazy: loads XTTS v2 on the first synthesize() call only
audio, sr = cloner.synthesize("Hello from Voice Studio!", "path/to/reference.wav")
```

Or use the CLI (automatically splits long text into sentence chunks joined by short 0.25 s pauses):

```bash
# Real XTTS v2 synthesis (consent flag + accept CPML 1.0.0 inline)
COQUI_TOS_AGREED=1 python clone.py --i-have-consent --ref path/to/reference.wav --text "First sentence. Second sentence." --out outputs/clone.wav

# Or read text from a file / run a fast CPU smoke test with --fake
python clone.py --ref path/to/reference.wav --text-file prompt.txt --out outputs/smoke.wav --fake

# Optional stationary noisereduce cleaning (default OFF; compare against raw by ear)
python clone.py --ref path/to/noisy.wav --text "Clean test." --out outputs/clean.wav --denoise --fake
```

Requires `pip install -e ".[tts]"`, a clean non-silent reference clip (`5–10 s` recommended, `< 3 s` rejected), and accepting Coqui's non-commercial **CPML 1.0.0** terms inline via `COQUI_TOS_AGREED=1`.

## Google Colab MVP (Week 2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Srinivas3-sys/Voice-Cloning_TL/blob/Srinivas3-sys/notebooks/colab_voice_cloning.ipynb)

**Status:** Single Colab T4 synthesis run recorded (`2026-12-28`, `ref_slt.wav` `7.26 s`, 1 ref / 1 listener / 1 text, cached weights `0.00B`): `Chunk 1/1: 5.03 s (144 chars)`, `audio=10.52 s`, `wall=29.38 s`, `RTF=2.79x` incl. GPU load `[measured]`; generation-only RTF ≈ `0.48x` (`5.03 / 10.52`) `[derived]`. Package versions, Cell 8 Mel plot, and listening note remain **unverified**. The notebook's output format was changed after this run (separate load/generation timing). The new cell has not been run on Colab: unverified.

1. Switch Colab to **Runtime -> Change runtime type -> T4 GPU** and run the GPU check + install cells (restart the runtime if Colab prompts).
2. Read the CPML 1.0.0 terms and type `I agree` when prompted to enable XTTS v2 weights for that session.
3. Upload a clean 5–10 s mono `.wav`, enter your prompt, synthesize `outputs/clone.wav`, and compare reference vs. generated Mel-spectrograms side by side.

## Samples & Limits

Curated 5–10 s demo reference clips for `slt`, `bdl`, `ksp`, and `awb` live in `docs/samples/` (`950.2 KB` total), and measured pitch/accent/denoise notes are tagged (`[measured]` / `[documented]` / `[unverified]`) in `docs/NOTES.md`.

```bash
# Generate 4 speaker outputs, manifest.json, and results.csv (with accent column) on CPU
python scripts/make_samples.py --fake --out-dir outputs/samples
```

## Interactive Gradio Studio

```bash
# CPU smoke test without XTTS weights
python app.py --fake --port 7860

# Real XTTS v2 studio (accept CPML 1.0.0 inline)
COQUI_TOS_AGREED=1 python app.py --port 7860
```

Includes reference upload/microphone recording, friendly input validation (auto-trims `> 15 s` clips to `10 s`, warns on long text or CPU-only mode), optional denoising (default off), a required consent checkbox blocking generation until ticked, generated 24 kHz playback, and side-by-side reference vs. generated Mel-spectrograms on shared color/time scales.

## Provenance & Limitations

Generated WAVs written by `clone.py` and `app.py` include basic RIFF INFO metadata (`title`, `artist`, `software`, `date`, `comment` stating `"AI-generated speech | model: XTTS v2 | <UTC timestamp> | not the real speaker"`). You can also opt in to a short, quiet audible disclosure chime at the start (`--chime` in `clone.py` or the chime checkbox in `app.py`, **off by default**).

**Honest limitation:** WAV metadata tags are easy to strip (for example, by converting or re-encoding the file) and are **not** a security measure. Tags and the optional chime only help honest disclosure; real misuse prevention depends on explicit consent and responsible use.

## Data and credits

- **CMU ARCTIC speech synthesis databases:** Constructed at the Language Technologies Institute (LTI), Carnegie Mellon University (`Tech Report CMU-LTI-03-177`, <http://festvox.org/cmu_arctic/>). Sentences are selected from out-of-copyright texts from Project Gutenberg (~1,150 utterances per speaker at `16 kHz`).
- **Speakers used here:** `slt` (US female), `bdl` (US male), `ksp` (Indian male), and `awb` (Scottish male). Additional dataset speakers include `clb`, `rms`, `jmk`, and Indian speakers `aup`, `axb`, `gka`, `slp`.
- **CMU ARCTIC license** (verbatim from `http://festvox.org/cmu_arctic/cmu_arctic/cmu_us_slt_arctic/COPYING`):
  > "This voice is free for use for any purpose (commercial or otherwise) subject to the pretty light restrictions detailed below."
  >
  > "Carnegie Mellon University, Copyright (c) 2003, All Rights Reserved. Permission to use, copy, modify, and licence this software and its documentation for any purpose, is hereby granted without fee, subject to the following conditions: 1. The code must retain the above copyright notice, this list of conditions and the following disclaimer. 2. Any modifications must be clearly marked as such. 3. Original authors' names are not deleted."

## Consent & Licensing

- **Voice Consent:** Clone only your own voice, voices with explicit written permission, or open research voices from [CMU ARCTIC](http://festvox.org/cmu_arctic/) (permissive CMU/FestVox license).
- **Model Weights & Code:** `coqui-tts` code is MPL-2.0, while pretrained XTTS v2 weights are governed by the **Coqui Public Model License (CPML 1.0.0)** for **non-commercial / research use only**.
- **Safety Hygiene:** `COQUI_TOS_AGREED` is never set in code or scripts (users accept Coqui's interactive prompt themselves), and datasets, audio recordings, and checkpoints are never committed to Git.
