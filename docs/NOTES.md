# Zero-Shot Voice Cloning Notes & Limits

Every claim below is tagged with its evidence level: **`[measured]`** (observed directly on local or Colab hardware), **`[derived]`** (computed from measured values), **`[documented]`** (from official library/license/repo docs), or **`[unverified]`** (not yet observed or evaluated by ear).

## Measurements & Environment
- **Local GPU inference:** Zero-shot XTTS v2 runs on an RTX 3050 6 GB laptop GPU at ~`1.95 GB` peak VRAM and ~`0.44x` real-time factor (faster than real time) `[measured]`.
- **Local CPU fallback:** Running the same 3 prompts on CPU only is ~`8x` slower than GPU, making CPU impractical for interactive studio use `[measured]`.
- **Google Colab T4 single run (`2026-12-28`, branch `Srinivas3-sys-colab-mvp`, execution `[9]`, `ref_slt.wav` `7.26 s`, 1 reference / 1 listener / 1 text):**
  - Model weights were already cached (`0.00B` download); `Chunk 1/1 finished in 5.03 s (144 chars)`; `Saved outputs/clone.wav | audio=10.52 s | wall=29.38 s | RTF=2.79x` `[measured]`.
  - Wall time (`29.38 s`) includes lazy model loading into the GPU after `t_start`, so `2.79x` is **not** generation speed alone; generation-only RTF = `5.03 s / 10.52 s` ≈ `0.48x` `[derived]`.
  - Colab package versions, Cell 8 side-by-side Mel-spectrogram run, and listening note remain pending `[unverified]`.
  - The notebook's output format was changed after this run (separate load/generation timing). The new cell has not been run on Colab: unverified.
- **Downloaded CMU ARCTIC subset (`scripts/fetch_arctic.py`):** Fetched 8 individual WAVs (`slt`, `bdl`, `ksp`, `awb` × `a0001`, `a0002`), all `16000 Hz` mono, totaling `931.6 KB` (`< 5 MB` cap) `[measured]`.
- **Prepared 5–10 s reference clips (`docs/samples/`):** Each individual `arctic_a0001.wav` was under `5 s` (`3.24–4.00 s`), so `arctic_a0001` and `arctic_a0002` of the same speaker were concatenated with a `0.15 s` silence gap: `slt` = `7.26 s` (`226.9 KB`), `bdl` = `6.76 s` (`211.3 KB`), `ksp` = `7.23 s` (`226.0 KB`), `awb` = `9.15 s` (`286.0 KB`); total `950.2 KB` `[measured]`.

## Pitch & Accent Measurements (`compare.py` on Exact Clips)
- **`slt` (`/home/srinivas/vc-spike/ref_slt_single.wav` = `arctic_b0427`, `4.70 s`):** median F0 = `172.6 Hz`, range `127.1–237.2 Hz`, voiced `91.8%` `[measured]`.
- **`slt` (`data/arctic/slt/arctic_a0001.wav`, `3.35 s` — `--preset gender`):** median F0 = `197.1 Hz`, range `169.6–312.9 Hz`, voiced `81.9%` `[measured]` *(explains why `slt`'s median F0 differs between `arctic_b0427` and `arctic_a0001`)*.
- **`bdl` (`data/arctic/bdl/arctic_a0001.wav`, `3.24 s` — `--preset gender`):** median F0 = `130.8 Hz`, range `73.8–182.9 Hz`, voiced `54.9%` `[measured]`.
- **`ksp` (`data/arctic/ksp/arctic_a0001.wav`, `3.24 s` — `--preset accent`):** median F0 = `123.5 Hz`, range `99.7–160.1 Hz`, voiced `60.8%` `[measured]`.
- **`awb` (`data/arctic/awb/arctic_a0001.wav`, `4.00 s` — `--preset accent`):** median F0 = `139.0 Hz`, range `65.4–154.7 Hz`, voiced `39.7%` `[measured]`.
- **Accent handling observation:** On the identical prompt `arctic_a0001`, Indian male `ksp` measured lower median F0 (`123.5 Hz`) with higher voiced fraction (`60.8%`) and tighter lower-end pitch floor (`99.7 Hz`), whereas Scottish male `awb` measured higher median F0 (`139.0 Hz`) with lower voiced fraction (`39.7%`) and wider downward range (`65.4–154.7 Hz`) `[measured]`. **How well XTTS v2 preserves Indian (`ksp`) and Scottish (`awb`) accents perceptually in cloned outputs has NOT been listened to or scored yet** `[unverified]`.

## Reference Audio Rules & Failure Modes
- **Clip duration:** `5–10 s` mono speech is recommended `[documented]`. Our earlier `4.70 s` `slt` clip (`arctic_b0427`) worked in local zero-shot synthesis, so clips `< 3.0 s` raise a hard error while clips outside `5–10 s` emit a warning `[measured]`.
- **Background noise / `noisereduce` trade-off:** On a bursty 440 Hz tone + white noise, `noisereduce` (`stationary=True`, `prop_decrease=0.8`) reduced the quiet-region noise floor (`RMS 0.0802 -> 0.0178`) and raised active-to-quiet SNR (`11.28 -> 11.49 dB` auto, `16.33 dB` with explicit `y_noise`), but also attenuated the tone amplitude because default `freq_mask_smooth_hz=500` spans 440 Hz `[measured]`. Denoising therefore stays OFF by default until evaluated by ear `[unverified]`.
- **Long text prompts:** Passing very long paragraphs in a single XTTS v2 call can trigger length limits (~`250` chars) or prosody drift `[documented]`. `voice_studio.text.split_sentences` splits on sentence boundaries (`. ? !`) with `;`/`,`/word fallbacks and joins chunks with `0.25 s` silence pauses `[measured]`.

## Dependency Notes
- **`coqui-tts>=0.28.0` pins:** Verified locally that `six>=1.16` is omitted from `coqui-tts` metadata and `transformers~=5.18.0` is required to avoid breaking `GPT2InferenceModel` `[measured]`.
- **I/O backend:** `voice_studio` reads/writes WAVs via `soundfile` + `librosa` to avoid `torchcodec` ABI mismatches on newer `torchaudio` `[documented]`.

## Data and Credits
- **CMU ARCTIC speech synthesis databases:** Constructed at the Language Technologies Institute (LTI), Carnegie Mellon University (`Tech Report CMU-LTI-03-177`, <http://festvox.org/cmu_arctic/>), using out-of-copyright sentences from Project Gutenberg (~1,150 utterances per speaker at `16 kHz`).
- **CMU ARCTIC License** (verbatim from `http://festvox.org/cmu_arctic/cmu_arctic/cmu_us_slt_arctic/COPYING`) `[documented]`:
  > "This voice is free for use for any purpose (commercial or otherwise) subject to the pretty light restrictions detailed below."
  > "Carnegie Mellon University, Copyright (c) 2003, All Rights Reserved. Permission to use, copy, modify, and licence this software and its documentation for any purpose, is hereby granted without fee, subject to the following conditions: 1. The code must retain the above copyright notice, this list of conditions and the following disclaimer. 2. Any modifications must be clearly marked as such. 3. Original authors' names are not deleted."
- **XTTS v2 weights:** Governed by the non-commercial **Coqui Public Model License (CPML 1.0.0)** (`https://tts-hub.github.io/cpml`) `[documented]`.
