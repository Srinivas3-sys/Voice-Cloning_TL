"""CPU-only unit tests for XTTS sentence splitting."""

from __future__ import annotations

import pytest
from voice_studio.text import split_sentences


def test_split_empty_single_and_merge() -> None:
    """Verify empty text returns [], single sentences stay intact, and short ones merge."""
    assert split_sentences("") == []
    assert split_sentences("   \n\t  ") == []
    assert split_sentences("Hello world.") == ["Hello world."]

    merged = split_sentences("First line. Second line! Third question?", max_chars=60)
    assert merged == ["First line. Second line! Third question?"]

    split_two = split_sentences("First short line. Second short line.", max_chars=25)
    assert split_two == ["First short line.", "Second short line."]
    assert all(chunk for chunk in split_two)


def test_split_preserves_abbreviations_decimals_and_handles_no_punctuation() -> None:
    """Verify common abbreviations and decimals do not trigger false sentence breaks."""
    prompt = "Dr. Smith paid 3.5 dollars, e.g. for tea; Mr. Lee waited."
    chunks = split_sentences(prompt, max_chars=120)
    assert chunks == [prompt]

    no_punct = " ".join(["word"] * 12)
    packed = split_sentences(no_punct, max_chars=20)
    assert len(packed) >= 3
    assert all(0 < len(c) <= 20 for c in packed)
    assert " ".join(packed) == no_punct


def test_split_long_sentence_fallbacks_and_validation() -> None:
    """Verify long sentences fall back to ';', ',', words, and reject bad inputs."""
    semi_text = (
        "Part one uses clear speech; part two adds background noise checks; part three runs fast."
    )
    chunks = split_sentences(semi_text, max_chars=45)
    assert all(0 < len(c) <= 45 for c in chunks)
    assert len(chunks) >= 2

    comma_text = "alpha phrase, beta phrase, gamma phrase, delta phrase"
    comma_chunks = split_sentences(comma_text, max_chars=26)
    assert all(0 < len(c) <= 26 for c in comma_chunks)
    assert " ".join(comma_chunks) == comma_text

    hard_word = split_sentences("abcdefghij", max_chars=4)
    assert hard_word == ["abcd", "efgh", "ij"]

    for bad_max in (0, -10, True):
        with pytest.raises(ValueError, match="max_chars"):
            split_sentences("Hello.", max_chars=bad_max)
    with pytest.raises(ValueError, match="text"):
        split_sentences(123)  # type: ignore[arg-type]
