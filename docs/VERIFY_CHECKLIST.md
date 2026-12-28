# Manual Real-Hardware Verification Checklist

Fill in each blank **Result** line after you run the check yourself. Nothing in this file should be marked Verified until you observe the output directly.

---

## 1. Google Colab T4 Notebook

- **Badge URL (test branch):** `https://colab.research.google.com/github/Srinivas3-sys/Voice-Cloning_TL/blob/Srinivas3-sys-colab-mvp/notebooks/colab_voice_cloning.ipynb`
- **Steps (in order):**
  1. Open the badge link above in Chrome, click **Runtime -> Change runtime type -> T4 GPU -> Save**.
  2. Run **Cell 2** (`!nvidia-smi` + `torch.cuda.is_available()` check).
  3. Run **Cell 3** (clones `Srinivas3-sys-colab-mvp`, installs `.[tts]`). Click **Restart session** if Colab asks.
  4. Run **Cell 4**, read `https://tts-hub.github.io/cpml`, type `I agree`, and press Enter.
  5. Run **Cell 5**, upload a clean 5–10 s mono `.wav` (e.g. `docs/samples/ref_slt.wav`), verify audio player + Mel plot appear.
  6. Run **Cell 6** (sentence chunks), **Cell 7** (synthesis, `outputs/clone.wav` download, chunk timings + RTF), and **Cell 8** (side-by-side Mel comparison).
- **Copy back:**
  - Installed versions (`coqui-tts`, `transformers`, `torch`, `six`): `________________`
  - Any errors or warnings: `________________`
  - Per-sentence chunk timings (`Chunk i/N ... s`): `________________`
  - Overall `RTF=...x`: `________________`
  - Result: `________________`

---

## 2. Local GPU Gradio Studio (`app.py`)

Run in **your own shell** after reading `https://tts-hub.github.io/cpml`:

```bash
export COQUI_TOS_AGREED=1
.venv/bin/python app.py --port 7860
```

Open `http://127.0.0.1:7860` in your browser and check each item:
- Upload your own clean 8–10 s mono WAV (or record via mic): `Result: ________________`
- Click **Generate Cloned Speech** with consent **unticked** -> blocked with error: `Result: ________________`
- Enter empty text `"   "` with consent ticked -> friendly error shown: `Result: ________________`
- Tick consent, enter 1–2 sentences, generate -> cloned audio plays cleanly: `Result: ________________`
- Both Mel-spectrogram plots appear with the same color limits and time span: `Result: ________________`
- Read provenance tags back on the saved output WAV:
  ```bash
  .venv/bin/python -c "from voice_studio.provenance import read_wav_tags; print(read_wav_tags('PATH_TO_OUTPUT.wav'))"
  ```
  Result: `________________`

---

## 3. Listening Checks Across `docs/samples/` (`slt`, `bdl`, `ksp`, `awb`)

Run in **your own shell** after reading CPML (this script will refuse to run `--real` unless `COQUI_TOS_AGREED=1` is already set in your environment):

```bash
COQUI_TOS_AGREED=1 .venv/bin/python scripts/make_samples.py --real --out-dir /home/srinivas/vc-spike/outputs/samples_real
```

Listen to each generated clip (`sample_slt.wav`, `sample_bdl.wav`, `sample_ksp.wav`, `sample_awb.wav`) alongside its reference clip in `docs/samples/` and write 1–2 lines of your own impression:

- **`slt` (US female):** `Result: ________________`
- **`bdl` (US male):** `Result: ________________`
- **`ksp` (Indian male):** `Result: ________________`
- **`awb` (Scottish male):** `Result: ________________`
- Optional raw vs `--denoise` comparison by ear: `Result: ________________`

---

## 4. My Voice vs. a Friend's Voice (With Their Consent)

Record two clean 5–10 s mono `.wav` clips (yours and a friend's, with their explicit permission), then run:

```bash
.venv/bin/python compare.py path/to/my_voice.wav path/to/friend_voice.wav --label-a me --label-b friend --out /home/srinivas/vc-spike/outputs/me_vs_friend
```

- F0 table output: `Result: ________________`
- Plot path (`me_vs_friend.png`) & visual observation: `Result: ________________`
