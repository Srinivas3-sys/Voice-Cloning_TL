# Curated Demo Samples (`docs/samples/`)

Four clean 5–10 s mono CMU ARCTIC reference clips (`950.2 KB` total, well under the `2 MB` cap) spanning the studio's gender and accent presets (`slt`, `bdl`, `ksp`, `awb`). Each individual `arctic_a0001.wav` was under `5 s`, so two utterances from the same speaker (`arctic_a0001 + arctic_a0002`) were concatenated with a `0.15 s` silence gap via `scripts/make_samples.py`.

| File | Speaker | Accent | Source Utterances | Concatenated? | Duration | Sample Rate | Size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ref_slt.wav` | `slt` | US female | `arctic_a0001+arctic_a0002` | Yes (`0.15 s` gap) | 7.26 s | 16000 Hz | 226.9 KB |
| `ref_bdl.wav` | `bdl` | US male | `arctic_a0001+arctic_a0002` | Yes (`0.15 s` gap) | 6.76 s | 16000 Hz | 211.3 KB |
| `ref_ksp.wav` | `ksp` | Indian male | `arctic_a0001+arctic_a0002` | Yes (`0.15 s` gap) | 7.23 s | 16000 Hz | 226.0 KB |
| `ref_awb.wav` | `awb` | Scottish male | `arctic_a0001+arctic_a0002` | Yes (`0.15 s` gap) | 9.15 s | 16000 Hz | 286.0 KB |

To generate cloned outputs and `results.csv` (with the `accent` column) locally:
```bash
python scripts/fetch_arctic.py --speakers slt bdl ksp awb --utts a0001 a0002 --out data/arctic
python scripts/make_samples.py --fake --out-dir outputs/samples
# For real XTTS v2 synthesis (accept CPML 1.0.0 inline in your shell):
COQUI_TOS_AGREED=1 python scripts/make_samples.py --real --out-dir outputs/samples_real
```

- **Credits:** [CMU ARCTIC](http://festvox.org/cmu_arctic/), Language Technologies Institute, Carnegie Mellon University (Tech Report `CMU-LTI-03-177`); prompts from Project Gutenberg. See `README.md` for the verbatim license quote.
