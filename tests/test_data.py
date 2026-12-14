"""Offline CPU unit tests for CMU ARCTIC download, parsing, splitting, and metadata."""

from __future__ import annotations

import io
import tarfile
import wave
from pathlib import Path

import pytest

from voice_cloning_tl.data.dataset import (
    parse_txt_done_data,
    split_utterances,
    write_xtts_metadata,
)
from voice_cloning_tl.data.download import (
    CMU_ARCTIC_SPEAKERS,
    download_cmu_arctic,
    speaker_archive_url,
    verify_cmu_arctic_dir,
)


def _add_bytes(tf: tarfile.TarFile, name: str, raw: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size = len(raw)
    tf.addfile(ti, io.BytesIO(raw))


def _build_archive(
    path: Path,
    *,
    count: int = 12,
    bad: str | None = None,
    symlink: bool = False,
    corrupt: bool = False,
) -> Path:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
        wf.writeframes(b"\x00\x00" * 16)
    wav_data, lines = buf.getvalue(), []
    with tarfile.open(path, "w:bz2") as tf:
        for i in range(1, count + 1):
            uid = f"utt_{i:04d}"
            _add_bytes(
                tf, f"cmu_us_slt_arctic/wav/{uid}.wav", b"bad" if (corrupt and i == 1) else wav_data
            )
            lines.append(f'( {uid} "{"Sample | text" if i == 1 else "Sample text"} {i}." )')
        lines.append('( utt_missing "No wav." )')
        _add_bytes(tf, "cmu_us_slt_arctic/etc/txt.done.data", ("\n".join(lines) + "\n").encode())
        if bad is not None:
            if symlink:
                ti = tarfile.TarInfo(bad)
                ti.type, ti.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tf.addfile(ti)
            else:
                _add_bytes(tf, bad, b"evil")
    return path


def test_download_verify_and_cache(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arc, calls = _build_archive(tmp_path / "slt.tar.bz2"), 0

    def opener(_url: str) -> io.BufferedReader:
        nonlocal calls
        calls += 1
        return arc.open("rb")

    dest = tmp_path / "raw"
    sdir = download_cmu_arctic("slt", dest, expected_wav_count=12, opener=opener)
    assert sdir == dest / "cmu_us_slt_arctic"
    assert verify_cmu_arctic_dir(sdir, expected_wav_count=12) == 12
    assert calls == 1 and "festvox" in capsys.readouterr().out.lower()
    assert download_cmu_arctic("slt", dest, expected_wav_count=12, opener=opener) == sdir
    assert calls == 1
    download_cmu_arctic("slt", dest, force=True, expected_wav_count=12, opener=opener)
    assert calls == 2 and len(CMU_ARCTIC_SPEAKERS) == 18
    assert speaker_archive_url("slt").endswith("/cmu_us_slt_arctic.tar.bz2")
    with pytest.raises(ValueError):
        speaker_archive_url("unknown")


def test_download_failures_and_traversal(tmp_path: Path) -> None:
    cases = (
        {"count": 5},
        {"corrupt": True},
        {"bad": "../evil.txt"},
        {"bad": "/tmp/abs.txt"},
        {"bad": "cmu_us_slt_arctic/link", "symlink": True},
        {"bad": "other_dir/stray.txt"},
    )
    for i, kw in enumerate(cases):
        arc = _build_archive(tmp_path / f"b{i}.tar.bz2", **kw)
        with pytest.raises(ValueError):
            download_cmu_arctic(
                "slt",
                tmp_path / f"d{i}",
                expected_wav_count=12,
                opener=lambda _u, p=arc: p.open("rb"),
            )
    assert not (tmp_path / "evil.txt").exists()
    with pytest.raises(FileNotFoundError):
        verify_cmu_arctic_dir(tmp_path / "missing", expected_wav_count=12)


def test_parse_split_and_metadata(tmp_path: Path) -> None:
    arc = _build_archive(tmp_path / "slt.tar.bz2")
    sdir = download_cmu_arctic(
        "slt", tmp_path / "r", expected_wav_count=12, opener=lambda _u: arc.open("rb")
    )
    (sdir / "etc" / "txt.done.data").write_text('( utt_9999 "Wrong." )\n', encoding="utf-8")
    with pytest.raises(ValueError):
        verify_cmu_arctic_dir(sdir, expected_wav_count=12)
    sdir = download_cmu_arctic(
        "slt", tmp_path / "r", force=True, expected_wav_count=12, opener=lambda _u: arc.open("rb")
    )
    utts = parse_txt_done_data(sdir / "etc" / "txt.done.data", sdir / "wav", "slt")
    s1 = split_utterances(utts, seed=42, reference_ids=["utt_0001"])
    assert len(utts) == 12
    assert s1 == split_utterances(list(reversed(utts)), seed=42, reference_ids=["utt_0001"])
    ids = [{u.utt_id for u in p} for p in (s1.reference, s1.train, s1.val, s1.test)]
    assert all(ids) and sum(len(x) for x in ids) == len(set().union(*ids)) == 12
    assert "utt_0001" not in ids[1] | ids[2] | ids[3]
    for bad in (["unknown"], ["utt_0001", "utt_0001"], [u.utt_id for u in utts]):
        with pytest.raises(ValueError):
            split_utterances(utts, reference_ids=bad)
    assert len(split_utterances(utts, seed=42, num_reference_clips=2).reference) == 2
    lines = write_xtts_metadata(utts, tmp_path / "m.csv", base_dir=sdir).read_text().splitlines()
    assert len(lines) == 13
    assert lines[:2] == ["audio_file|text|speaker_name", "wav/utt_0001.wav|Sample text 1.|slt"]
