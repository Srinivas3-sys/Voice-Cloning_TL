"""Sentence splitting helpers for long-text XTTS voice cloning."""

from __future__ import annotations

import re

DEFAULT_MAX_CHARS = 200

_DOT_PLACEHOLDER = "\ue000"
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_ABBREVIATION_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K)\.(?=\s|$)",
    flags=re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

__all__ = ["DEFAULT_MAX_CHARS", "split_sentences"]


def _protect_dots(text: str) -> str:
    """Temporarily replace dots inside decimals and known abbreviations."""
    protected = _DECIMAL_DOT_RE.sub(_DOT_PLACEHOLDER, text)
    return _ABBREVIATION_RE.sub(
        lambda match: match.group(0).replace(".", _DOT_PLACEHOLDER),
        protected,
    )


def _restore_dots(text: str) -> str:
    return text.replace(_DOT_PLACEHOLDER, ".")


def _split_delimited(text: str, delimiter: str) -> list[str]:
    """Split ``text`` on ``delimiter`` followed by spaces while keeping the delimiter."""
    parts = [part.strip() for part in re.split(rf"{re.escape(delimiter)}\s+", text) if part.strip()]
    if len(parts) <= 1:
        return parts
    return [f"{part}{delimiter}" for part in parts[:-1]] + [parts[-1]]


def _split_words(text: str, max_chars: int) -> list[str]:
    """Pack whitespace-separated words into chunks no longer than ``max_chars``."""
    chunks: list[str] = []
    current = ""
    for word in text.split():
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(word), max_chars):
                chunks.append(word[start : start + max_chars])
            continue
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def _break_long_piece(piece: str, max_chars: int) -> list[str]:
    """Break a single over-long sentence along `;`, `,`, and finally word boundaries."""
    if len(piece) <= max_chars:
        return [piece]

    out: list[str] = []
    for semi_part in _split_delimited(piece, ";"):
        if len(semi_part) <= max_chars:
            out.append(semi_part)
            continue
        for comma_part in _split_delimited(semi_part, ","):
            if len(comma_part) <= max_chars:
                out.append(comma_part)
            else:
                out.extend(_split_words(comma_part, max_chars))
    return _merge_pieces(out, max_chars)


def _merge_pieces(pieces: list[str], max_chars: int) -> list[str]:
    """Merge consecutive short pieces when they fit together under ``max_chars``."""
    merged: list[str] = []
    for piece in pieces:
        cleaned = piece.strip()
        if not cleaned:
            continue
        if len(cleaned) > max_chars:
            merged.extend(_break_long_piece(cleaned, max_chars))
            continue
        if merged and len(merged[-1]) + 1 + len(cleaned) <= max_chars:
            merged[-1] = f"{merged[-1]} {cleaned}"
        else:
            merged.append(cleaned)
    return merged


def split_sentences(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split text into non-empty chunks suited for XTTS per-call length limits.

    Splits on sentence endings (``.``, ``?``, ``!``), protecting decimals like ``3.5``
    and common abbreviations (``Dr.``, ``Mr.``, ``Mrs.``, ``Ms.``, ``Prof.``, ``Sr.``,
    ``Jr.``, ``St.``, ``vs.``, ``etc.``, ``e.g.``, ``i.e.``, ``U.S.``, ``U.K.``).
    Over-long sentences fall back to ``;``, ``,``, and word boundaries, and adjacent
    short sentences are merged up to ``max_chars``.

    Limitation:
        Abbreviation detection uses a finite list of common English abbreviations; an
        unfamiliar abbreviation followed by whitespace will still trigger a split.

    Args:
        text: Input text prompt (may be multi-sentence or empty).
        max_chars: Maximum character length per returned chunk (must be > 0).

    Returns:
        List of non-empty stripped chunks, or ``[]`` when ``text`` is empty/whitespace.

    Raises:
        ValueError: If ``text`` is not a ``str`` or ``max_chars`` is not a positive int.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string.")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError(f"max_chars must be a positive integer, got {max_chars!r}.")

    normalized = " ".join(text.split())
    if not normalized:
        return []

    protected = _protect_dots(normalized)
    raw_sentences = [_restore_dots(part) for part in _SENTENCE_SPLIT_RE.split(protected) if part]
    return _merge_pieces(raw_sentences, max_chars)
