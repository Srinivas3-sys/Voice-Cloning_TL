# Zero-Shot Voice Cloning Notes & Limits

Every claim below is tagged with its evidence level: **`[measured]`** (observed directly on local hardware), **`[documented]`** (from official library/license/repo docs), or **`[unverified]`** (not yet measured on Colab T4 or by ear with multiple real speakers).

## Measurements & Environment
- **Local GPU inference:** Zero-shot XTTS v2 runs on an RTX 3050 6 GB laptop GPU at ~`1.95 GB` peak VRAM and ~`0.44x` real-time factor (faster than real time) `[measured]`.
- **Local CPU fallback:** Running the same 3 prompts on CPU only is ~`8x` slower than GPU, making CPU impractical for interactive studio use `[measured]`.
- **Google Colab T4 notebook:** `notebooks/colab_voice_cloning.ipynb` has passed offline JSON/AST validation but end-to-end execution, package installation, and RTF on a Colab T4 remain pending `[unverified]`.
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
