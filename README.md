# Voice-Cloning_TL

## Goal

Build a reproducible transfer-learning voice cloning pipeline around fine-tuning a pretrained multi-speaker TTS model (**XTTS v2** via `coqui-tts`) on a target speaker and comparing it against a zero-shot baseline. Everything below describes the **planned** scope and structure before implementation starts on my personal branch.

## Planned Roadmap

1. **Foundation & Data:** Repository setup, configuration/seeding utilities, CMU ARCTIC download, audio preprocessing, and leakage-free speaker splits.
2. **Zero-Shot Baseline:** Modular XTTS v2 wrapper, curated reference-clip selection, and baseline synthesis with run manifests.
3. **Transfer Learning:** Configurable XTTS v2 fine-tuning with local dry-run checks, cloud GPU training support, and checkpoint export for inference.
4. **Evaluation & CLI:** Speaker-embedding cosine similarity, ASR intelligibility (WER/CER), comparison reports, and a unified CLI.
5. **Testing & Documentation:** Fast CPU-only edge-case tests on synthetic audio, linting/refactoring, and final usage docs.

## Planned Hardware Split

- **Local (6 GB GPU / CPU):** Data prep, zero-shot inference, evaluation, training dry-runs, and CPU unit tests.
- **Cloud GPU (Colab / Kaggle 16 GB):** Full XTTS v2 fine-tuning runs, exporting checkpoints back for local inference.

## Consent & Licensing

- **Consent:** Use only open datasets ([CMU ARCTIC](http://festvox.org/cmu_arctic/), permissive CMU/FestVox license) or voices with explicit written consent; datasets, audio files, and checkpoints are never committed to Git.
- **Weights:** `coqui-tts` code is MPL-2.0, while pretrained XTTS v2 weights use the **Coqui Public Model License (CPML 1.0.0)** (non-commercial / research use only).
