# Voice Cloning & Speech Synthesis Studio

A beginner-friendly 4-week **Voice Cloning & Speech Synthesis Studio** combining audio digital signal processing (waveforms, FFTs, Mel-spectrograms, F0 pitch contours), zero-shot voice cloning with XTTS v2, an interactive Gradio 6.x studio with optional denoising and aligned visual comparison, consent enforcement, and basic provenance metadata.

## Quick Start

```bash
pip install -e ".[dev]"
# Optional: needed for real zero-shot XTTS v2 synthesis (GPU recommended)
pip install -e ".[tts]"

# CPU-only smoke checks (zero model downloads)
python analyze.py docs/samples/ref_slt.wav --out outputs/analyze_slt
python compare.py --preset gender --out outputs/compare_gender
python clone.py --fake --ref docs/samples/ref_slt.wav --text "Dr. Smith tested 3.5 seconds." --out outputs/fake_clone.wav
python app.py --fake --port 7860
```

## Features by Week

- **Week 1 — Audio DSP & Speaker Comparison:** `voice_studio/audio.py`, `voice_studio/spectrogram.py`, `voice_studio/compare.py`, `analyze.py` (waveform, FFT spectrum, Mel-spectrogram), and `compare.py` (`--preset gender` for `slt` vs `bdl`, `--preset accent` for `ksp` vs `awb`, shared scales + `librosa.pyin` F0 contours).
- **Week 2 — Zero-Shot Cloning MVP:** Lazy-loading `voice_studio/cloning.py` (single-instance XTTS v2 cache, CPML notice, mono/resampling temp WAV prep, reference validation), `voice_studio/text.py` (`split_sentences` protecting `Dr.` and `3.5`), `clone.py` CLI, `scripts/fetch_arctic.py` (individual WAVs only, 5 MB cap), `scripts/make_samples.py`, and `notebooks/colab_voice_cloning.ipynb`.
- **Week 3 — Interactive Studio UI & Comparison:** `voice_studio/denoise.py` (optional stationary `noisereduce`, default OFF), `voice_studio/ui.py` and `app.py` (Gradio 6.x, upload/microphone input, pure `validate_inputs`, auto-trim `>15 s -> 10 s`, lazy GPU notice), and aligned side-by-side `gr.Plot` Mel-spectrograms (shared `vmin`/`vmax`/`xlim`, zero pyplot leaks).
- **Week 4 — Ethics, Provenance, Tests & Demo:** Server-side consent gate in both Gradio UI and `clone.py` (`--i-have-consent` required for real mode), `voice_studio/provenance.py` (RIFF INFO tags + optional `--chime` / checkbox, default OFF), `docs/VERIFY_CHECKLIST.md`, `docs/DEMO_SCRIPT.md`, and fast CPU-only tests.

## Architecture Flow

```text
Reference WAV (5-10 s mono) ──► validate_inputs / validate_reference_audio (+ auto-trim >15 s)
                                        │
                                        ▼
                            [optional: noisereduce (OFF by default)]
                                        │
                                        ▼
Text Prompt ──► split_sentences ──► XTTSCloner.synthesize_long (lazy XTTS v2, 0.25 s pauses)
                                        │
                                        ▼
                        [optional: quiet audible chime (OFF by default)]
                                        │
                                        ▼
                   output.wav (24 kHz mono) + RIFF INFO provenance tags
                                        │
                                        ▼
              Gradio UI / Plots: aligned Reference vs. Generated Mel-spectrograms
```

## Google Colab MVP (Week 2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Srinivas3-sys/Voice-Cloning_TL/blob/Srinivas3-sys/notebooks/colab_voice_cloning.ipynb)

**Status:** Single Colab T4 synthesis run recorded (`2026-12-28`, `ref_slt.wav` `7.26 s`, 1 ref / 1 listener / 1 text, cached weights `0.00B`): `Chunk 1/1: 5.03 s (144 chars)`, `audio=10.52 s`, `wall=29.38 s`, `RTF=2.79x` incl. GPU load `[measured]`; generation-only RTF ≈ `0.48x` (`5.03 / 10.52`) `[derived]`. Package versions, Cell 8 Mel plot, and listening note remain **unverified**. The notebook's output format was changed after this run (separate load/generation timing). The new cell has not been run on Colab: unverified. See [`docs/VERIFY_CHECKLIST.md`](docs/VERIFY_CHECKLIST.md).

## Common Commands

```bash
# Fetch 8 small individual CMU ARCTIC WAVs (~932 KB total, gitignored under data/)
python scripts/fetch_arctic.py --speakers slt bdl ksp awb --utts a0001 a0002 --out data/arctic

# Compare voices with presets
python compare.py --preset gender --out outputs/
python compare.py --preset accent --out outputs/

# Generate 4-speaker sample outputs, manifest.json, and results.csv (with accent column)
python scripts/make_samples.py --fake --out-dir outputs/samples

# Real XTTS v2 cloning (requires consent flag + CPML 1.0.0 accepted inline in your shell)
COQUI_TOS_AGREED=1 python clone.py --i-have-consent --ref docs/samples/ref_slt.wav --text "First sentence. Second sentence." --out outputs/clone.wav

# Launch local real-GPU Gradio studio
COQUI_TOS_AGREED=1 python app.py --port 7860
```

## Verification Status

| Item | Status | Evidence |
| --- | --- | --- |
| CPU-only test suite | **Verified** | `pytest -q --disable-warnings` (`67 passed` on `2026-12-28`, zero model downloads) |
| Lint & formatting | **Verified** | `ruff check .`, extended `ruff check --select E,F,I,W,B,UP,ARG,SIM .`, `ruff format --check .` clean (`2026-12-28`) |
| Clean-worktree PR W2 (`768167c`) | **Verified** | Detached worktree `/tmp/vc-pr-w2-check`: `42 passed`, ruff clean (`2026-12-28`) |
| CMU ARCTIC fetch & F0 audit | **Verified** | `scripts/fetch_arctic.py` fetched 8 WAVs (`931.6 KB`); `compare.py` re-ran exact clips (`2026-12-28`, see `docs/NOTES.md`) |
| Colab notebook JSON/AST/CPML guard | **Verified** | Offline schema, zero stored outputs, `ast.parse`, and AST `if`-body CPML check (`tests/test_notebook.py`) |
| RIFF INFO WAV tag round-trip | **Verified** | Verified on installed `libsndfile-1.2.2` (`tests/test_provenance.py`) |
| Google Colab T4 synthesis (Cell 7, 1 run) | **Verified** (`[measured]` / `[derived]`) | `2026-12-28`, `Srinivas3-sys-colab-mvp` execution `[9]`, `ref_slt.wav` (`7.26 s`, 1 ref / 1 listener / 1 text, cached weights `0.00B`): `Chunk 1/1: 5.03 s (144 chars)`, `audio=10.52 s`, `wall=29.38 s`, `RTF=2.79x` incl. GPU load `[measured]`; generation-only RTF ≈ `0.48x` (`5.03 / 10.52`) `[derived]`. The notebook's output format was changed after this run (separate load/generation timing). The new cell has not been run on Colab: unverified. |
| Colab T4 package versions, Cell 8 plot & listening note | **Unverified** | Not yet pasted — see [`docs/VERIFY_CHECKLIST.md`](docs/VERIFY_CHECKLIST.md) |
| Real-GPU browser studio (`app.py`) | **Unverified** | Pending manual run with `COQUI_TOS_AGREED=1` in user shell |
| Human listening checks (`slt`, `bdl`, `ksp`, `awb`, denoise A/B) | **Unverified** | Pending manual listening notes in [`docs/VERIFY_CHECKLIST.md`](docs/VERIFY_CHECKLIST.md) |
| My voice vs. friend's voice | **Unverified** | Pending consented recordings & `compare.py` run |

## Limits

Measured limits, `noisereduce` trade-offs, and evidence tags (`[measured]` / `[documented]` / `[unverified]`) are tracked in [`docs/NOTES.md`](docs/NOTES.md). Manual hardware checks are in [`docs/VERIFY_CHECKLIST.md`](docs/VERIFY_CHECKLIST.md). A 2-minute recording guide is in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).

## Provenance & Limitations

Generated WAVs written by `clone.py` and `app.py` include basic RIFF INFO metadata (`title`, `artist`, `software`, `date`, `comment` stating `"AI-generated speech | model: XTTS v2 | <UTC timestamp> | not the real speaker"`). An optional quiet audible disclosure chime is available (`--chime` in `clone.py` or the chime checkbox in `app.py`, **off by default**).

**Honest limitation:** WAV metadata tags are easy to strip (for example, by re-encoding or converting the file) and are **not** a security measure. Tags and the optional chime only help honest disclosure; real misuse prevention depends on explicit consent and responsible use.

## Consent, Ethics & Licensing

- **Voice Consent:** Clone **only** your own voice, voices with explicit written permission, or open research speakers from [CMU ARCTIC](http://festvox.org/cmu_arctic/). Both the Gradio UI and `clone.py` (`--i-have-consent`) block real synthesis server-side without explicit consent.
- **Model Weights & Code:** `coqui-tts` code is MPL-2.0, while pretrained XTTS v2 weights are governed by the **Coqui Public Model License (CPML 1.0.0)** (<https://tts-hub.github.io/cpml>) for **non-commercial / research use only**.
- **Safety Hygiene:** `COQUI_TOS_AGREED` is never set in code, scripts, tests, or profiles (users accept CPML themselves). Datasets, audio recordings, and checkpoints are ignored by `.gitignore` (only 4 small reference WAVs totaling `950.2 KB` live under `docs/samples/`).

## Data and credits

- **CMU ARCTIC speech synthesis databases:** Constructed at the Language Technologies Institute (LTI), Carnegie Mellon University (`Tech Report CMU-LTI-03-177`, <http://festvox.org/cmu_arctic/>). Sentences are selected from out-of-copyright texts from Project Gutenberg (~1,150 utterances per speaker at `16 kHz`).
- **Speakers used here:** `slt` (US female), `bdl` (US male), `ksp` (Indian male), and `awb` (Scottish male). Additional dataset speakers include `clb`, `rms`, `jmk`, and Indian speakers `aup`, `axb`, `gka`, `slp`.
- **CMU ARCTIC license** (verbatim from `http://festvox.org/cmu_arctic/cmu_arctic/cmu_us_slt_arctic/COPYING`):
  > "This voice is free for use for any purpose (commercial or otherwise) subject to the pretty light restrictions detailed below."
  >
  > "Carnegie Mellon University, Copyright (c) 2003, All Rights Reserved. Permission to use, copy, modify, and licence this software and its documentation for any purpose, is hereby granted without fee, subject to the following conditions: 1. The code must retain the above copyright notice, this list of conditions and the following disclaimer. 2. Any modifications must be clearly marked as such. 3. Original authors' names are not deleted."

## Test & Lint Commands

```bash
.venv/bin/python -m pytest -q --disable-warnings
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```
