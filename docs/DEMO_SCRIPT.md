# 2-Minute Demo Video Script

Target length: **2:00** (record yourself walking through real terminal/browser output).

## Pre-Recording Checklist
- [ ] Run `.venv/bin/python -m pytest -q --disable-warnings` once beforehand to confirm tests are green.
- [ ] Close noisy apps and mute desktop notifications.
- [ ] Have one clean 5–10 s mono reference WAV ready (e.g., `docs/samples/ref_slt.wav` or your own recording).
- [ ] Set terminal font large enough to read comfortably (`16–18 pt`).
- [ ] For real XTTS v2 synthesis, accept CPML 1.0.0 inline in your own terminal (`COQUI_TOS_AGREED=1`).
- [ ] Open `http://127.0.0.1:7860` in a clean browser tab if showing the live Gradio studio.

## Timed Script

| Time | What to Show | Exact Command / Action | What to Say |
| --- | --- | --- | --- |
| **0:00–0:20** | Repo overview & scope | Show `README.md` architecture & roadmap | "Hi, I built the Voice Cloning & Speech Synthesis Studio over 4 weeks: starting from DSP basics, moving to zero-shot XTTS v2 cloning, wrapping it in a Gradio web app with ethics guards, and adding provenance metadata." |
| **0:20–0:45** | Week 1: Audio DSP & speaker comparison | `.venv/bin/python analyze.py docs/samples/ref_slt.wav --out outputs/demo_slt`<br>`.venv/bin/python compare.py --preset gender --out outputs/demo_cmp` | "First, `analyze.py` plots the time-domain waveform, FFT spectrum, and Mel-spectrogram. `compare.py` compares two speakers on shared scales with F0 pitch contours—here `slt` (`arctic_a0001`, 197.1 Hz) vs `bdl` (130.8 Hz)." |
| **0:45–1:15** | Week 2: Zero-shot cloning & sentence splitting | `.venv/bin/python clone.py --fake --ref docs/samples/ref_slt.wav --text "Dr. Smith tested 3.5 seconds. Now we split long text cleanly." --out outputs/demo_clone.wav` *(or swap `--fake` for `--i-have-consent` with `COQUI_TOS_AGREED=1` inline)* | "For cloning, XTTS v2 works best on short prompts, so `split_sentences` splits at sentence boundaries while keeping `Dr.` and `3.5` intact, joins chunks with 0.25 s pauses, and requires `--i-have-consent` in real mode." |
| **1:15–1:45** | Weeks 3–4: Gradio studio, consent gate, spectrograms & provenance | `.venv/bin/python app.py --fake --port 7860` *(or real GPU mode)*: try clicking Generate without consent (blocked), then tick consent, enable/show optional chime & denoise toggles, generate, and show both Mel plots | "The Gradio studio enforces consent server-side before touching the model, validates clip length and silence, keeps optional denoising and chime off by default, aligns both Mel-spectrograms on shared color/time scales, and tags output WAVs with AI-generated metadata." |
| **1:45–2:00** | Honest limits, tests & ethics | `.venv/bin/python -m pytest -q --disable-warnings` | "All 67 CPU tests pass with zero model downloads. Metadata tags are easy to strip and only support honest disclosure—real safety relies on explicit consent and CPML 1.0.0 non-commercial terms." |

## Fallback Plan (If Live GPU / Network Fails During Recording)
1. **No GPU or slow model load:** Run `app.py --fake --port 7860` and `clone.py --fake` to demonstrate the full UI flow, consent block, aligned Mel-spectrograms, chime toggle, and RIFF INFO tagging cleanly on CPU.
2. **Saved clips:** Play previously verified local WAV outputs from `/home/srinivas/vc-spike/outputs/` and state clearly that they are pre-generated locally on the RTX 3050.
3. **Colab T4 offline:** Show the static notebook (`notebooks/colab_voice_cloning.ipynb`) in GitHub/VS Code and note clearly if Colab T4 verification is still pending.
