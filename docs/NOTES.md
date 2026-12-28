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
- **Reference comparison (`compare.py` on exact clips):**
  - `slt` (`arctic_b0427`, saved as `docs/samples/ref_slt.wav`, `4.70 s`): median F0 = `172.6 Hz`, range `127.1–237.2 Hz`, voiced `91.8%` `[measured]`.
  - `slt` (`data/arctic/slt/arctic_a0001.wav`, `3.35 s`): median F0 = `197.1 Hz`, range `169.6–312.9 Hz`, voiced `81.9%` `[measured]` *(explains why `slt` differs across utterances)*.
  - `bdl` (`data/arctic/bdl/arctic_a0001.wav`, saved as `docs/samples/ref_bdl.wav`, `3.24 s`): median F0 = `130.8 Hz`, range `73.8–182.9 Hz`, voiced `54.9%` `[measured]`.
  - `ksp` (`data/arctic/ksp/arctic_a0001.wav`, `3.24 s`): median F0 = `123.5 Hz`, range `99.7–160.1 Hz`, voiced `60.8%` `[measured]`.
  - `awb` (`data/arctic/awb/arctic_a0001.wav`, `4.00 s`): median F0 = `139.0 Hz`, range `65.4–154.7 Hz`, voiced `39.7%` `[measured]`.

## Reference Audio Rules & Failure Modes
- **Clip duration:** `5–10 s` mono speech is recommended `[documented]`. A clean `4.70 s` single clip (`ref_slt.wav`) worked cleanly in local zero-shot synthesis, so clips `< 3.0 s` raise a hard error while clips outside `5–10 s` emit a warning `[measured]`.
- **Background noise / reverb:** Zero-shot conditioning copies room tone and noise along with speaker timbre; noisy references degrade output clarity `[documented]`. Whether `noisereduce` improves perceived output quality over raw references requires A/B listening `[unverified]`.
- **Long text prompts:** Passing very long paragraphs in a single XTTS v2 call can trigger length limits (~`250` chars) or prosody drift `[documented]`. `voice_studio.text.split_sentences` splits on sentence boundaries (`. ? !`) with `;`/`,`/word fallbacks and joins chunks with `0.25 s` silence pauses `[measured]`.
- **Multi-speaker / accent generalization:** Similarity and accent preservation across unseen non-ARCTIC microphones and Indian-English / multilingual speakers have not yet been formally scored `[unverified]`.

## Dependency & Licensing Notes
- **`coqui-tts>=0.28.0` pins:** Verified locally that `six>=1.16` is omitted from `coqui-tts` metadata and `transformers~=5.18.0` is required to avoid breaking `GPT2InferenceModel` `[measured]`.
- **I/O backend:** `voice_studio` reads/writes WAVs via `soundfile` + `librosa` to avoid `torchcodec` ABI mismatches on newer `torchaudio` `[documented]`.
- **Licensing:** `coqui-tts` code is MPL-2.0 while XTTS v2 pretrained weights are governed by **CPML 1.0.0** (non-commercial / research only); CMU ARCTIC recordings are under the permissive CMU/FestVox license `[documented]`.
- **Provenance & ethics:** Metadata tags are easy to strip and audible tags only support honest disclosure; real misuse prevention relies on explicit consent and access controls `[documented]`.
