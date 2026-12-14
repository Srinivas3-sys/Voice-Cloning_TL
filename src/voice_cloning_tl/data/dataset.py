"""CMU ARCTIC prompt parsing, deterministic splitting, and XTTS metadata export."""

from __future__ import annotations

import csv
import math
import os
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_PROMPT_RE = re.compile(r'^\s*\(\s*([^\s()]+)\s+"((?:[^"\\]|\\.)*)"\s*\)\s*$')


@dataclass(frozen=True)
class Utterance:
    """Single paired speech utterance from CMU ARCTIC."""

    utt_id: str
    audio_path: Path
    text: str
    speaker: str


@dataclass(frozen=True)
class SplitResult:
    """Disjoint speaker dataset partitions with reserved reference clips."""

    reference: tuple[Utterance, ...]
    train: tuple[Utterance, ...]
    val: tuple[Utterance, ...]
    test: tuple[Utterance, ...]


def iter_prompt_entries(prompt_file: str | Path) -> list[tuple[str, str]]:
    """Parse ``( id "text" )`` entries from a FestVox ``txt.done.data`` file."""
    path = Path(prompt_file)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    matches = (m.groups() for line in lines if (m := _PROMPT_RE.match(line)))
    return [(uid, t) for uid, txt in matches if (t := " ".join(txt.replace('\\"', '"').split()))]


def parse_txt_done_data(
    prompt_file: str | Path, wav_dir: str | Path, speaker: str
) -> list[Utterance]:
    """Load utterances matching existing ``.wav`` files in ``wav_dir``."""
    wav_root, spk = Path(wav_dir), speaker.strip()
    if not wav_root.is_dir():
        raise FileNotFoundError(f"WAV directory not found: {wav_root}")
    if not spk:
        raise ValueError("Speaker name must be non-empty.")
    utts, seen = [], set()
    for uid, text in iter_prompt_entries(prompt_file):
        if uid not in seen and (wav := wav_root / f"{uid}.wav").is_file():
            seen.add(uid)
            utts.append(Utterance(uid, wav, text, spk))
    if not utts:
        raise ValueError(f"No matching utterances found from {prompt_file} in {wav_root}.")
    return utts


def split_utterances(
    utterances: Sequence[Utterance],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    reference_ids: Sequence[str] | None = None,
    num_reference_clips: int = 1,
) -> SplitResult:
    """Deterministically reserve reference clips and split remaining utterances."""
    by_id = {u.utt_id: u for u in utterances}
    if not utterances or len(by_id) != len(utterances):
        raise ValueError("utterances must be non-empty with unique utt_id values.")
    ratios = (train_ratio, val_ratio, test_ratio)
    if min(ratios) < 0 or not math.isfinite(sum(ratios)) or not math.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must be non-negative and sum to 1.0, got {ratios}.")

    rng, ordered = random.Random(seed), sorted(utterances, key=lambda u: u.utt_id)
    if reference_ids is None:
        if not 0 <= num_reference_clips < len(ordered):
            raise ValueError(f"Invalid num_reference_clips={num_reference_clips}.")
        rng.shuffle(ordered)
        ref, pool = tuple(ordered[:num_reference_clips]), ordered[num_reference_clips:]
    else:
        if isinstance(reference_ids, str):
            raise TypeError("reference_ids must be a sequence of IDs, not a bare string.")
        refs = list(reference_ids)
        ref_set = set(refs)
        if len(ref_set) != len(refs) or not ref_set < by_id.keys():
            raise ValueError("reference_ids must be unique known IDs leaving >= 1 utterance.")
        ref = tuple(by_id[uid] for uid in refs)
        pool = [u for u in ordered if u.utt_id not in ref_set]
        rng.shuffle(pool)

    raw = [len(pool) * r for r in ratios]
    c = [int(v) for v in raw]
    order = sorted(range(3), key=lambda i: (raw[i] - c[i], -i), reverse=True)
    for idx in order[: len(pool) - sum(c)]:
        c[idx] += 1
    n1, n2 = c[0], c[0] + c[1]
    return SplitResult(ref, tuple(pool[:n1]), tuple(pool[n1:n2]), tuple(pool[n2:]))


def write_xtts_metadata(
    utterances: Sequence[Utterance], csv_path: str | Path, *, base_dir: str | Path | None = None
) -> Path:
    """Write pipe-delimited XTTS metadata CSV (``audio_file|text|speaker_name``)."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = Path(base_dir).resolve() if base_dir is not None else None
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="|", lineterminator="\n")
        w.writerow(["audio_file", "text", "speaker_name"])
        for u in utterances:
            p = Path(os.path.relpath(u.audio_path.resolve(), base)) if base else u.audio_path
            txt, spk = (" ".join(s.replace("|", " ").split()) for s in (u.text, u.speaker))
            w.writerow([p.as_posix(), txt, spk])
    return out
