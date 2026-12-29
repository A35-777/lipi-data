from __future__ import annotations

import pytest

from lipi_data import chunk_text


def test_empty_and_whitespace_documents_produce_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []


def test_short_document_is_one_chunk():
    text = "Employees can withdraw PF money after retirement."
    assert chunk_text(text) == [text]


def test_paragraphs_and_whitespace_are_normalised():
    text = "First   paragraph.\r\n\r\n\r\nSecond\tparagraph."
    chunks = chunk_text(text)
    assert chunks == ["First paragraph. Second paragraph."]


def test_chunks_respect_sentence_boundaries_and_limit():
    sentences = [f"Sentence number {i} talks about topic {i} in some detail." for i in range(20)]
    text = " ".join(sentences)
    chunks = chunk_text(text, max_chars=200, overlap_chars=0)
    assert len(chunks) > 3
    for chunk in chunks:
        assert len(chunk) <= 200
        assert chunk.endswith(".")
    # No sentence is lost or cut in the middle.
    joined = " ".join(chunks)
    assert joined == text


def test_overlap_repeats_tail_of_previous_chunk():
    sentences = [f"Unique sentence {i} with content." for i in range(12)]
    text = " ".join(sentences)
    chunks = chunk_text(text, max_chars=120, overlap_chars=60)
    assert len(chunks) >= 2
    for previous, current in zip(chunks, chunks[1:]):
        # Some tail of the previous chunk must start the next one.
        shared = False
        for size in range(10, min(len(previous), len(current)) + 1):
            if current.startswith(previous[-size:]):
                shared = True
                break
        assert shared, f"no overlap between {previous!r} and {current!r}"


def test_overlong_word_is_hard_split():
    word = "x" * 700
    chunks = chunk_text(word, max_chars=100, overlap_chars=0)
    assert "".join(chunks) == word
    assert all(len(c) <= 100 for c in chunks)


def test_overlong_sentence_is_split_on_words():
    sentence = " ".join(f"word{i}" for i in range(200)) + "."
    chunks = chunk_text(sentence, max_chars=120, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    assert " ".join(chunks) == sentence


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        chunk_text("some text", max_chars=10)
    with pytest.raises(ValueError):
        chunk_text("some text", max_chars=100, overlap_chars=100)
    with pytest.raises(ValueError):
        chunk_text("some text", max_chars=100, overlap_chars=-1)
    with pytest.raises(TypeError):
        chunk_text(None)  # type: ignore[arg-type]
