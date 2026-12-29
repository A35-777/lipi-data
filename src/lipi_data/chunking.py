"""Sentence-aware character chunking for English documents."""

from __future__ import annotations

import re
from typing import List

_WS_INLINE = re.compile(r"[ \t\f\v]+")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?।॥])\s+")


def _hard_split(text: str, max_chars: int) -> List[str]:
    """Split one over-long sentence into pieces of at most ``max_chars``."""
    pieces: List[str] = []
    current = ""
    for word in text.split():
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(word), max_chars):
                pieces.append(word[start : start + max_chars])
            continue
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append(current)
            current = word
        elif current:
            current = current + " " + word
        else:
            current = word
    if current:
        pieces.append(current)
    return pieces


def chunk_text(
    text: str,
    max_chars: int = 800,
    overlap_chars: int = 150,
) -> List[str]:
    """Split ``text`` into overlapping chunks that respect sentence boundaries.

    Parameters
    ----------
    text:
        Document text (typically English; other scripts work too).
    max_chars:
        Target maximum size of a chunk's own content.  A chunk is never cut in
        the middle of a sentence unless that sentence alone is longer than
        ``max_chars``, in which case it is split on word boundaries.
    overlap_chars:
        Approximate number of characters of the previous chunk repeated at the
        start of the next chunk (whole sentences are repeated when they fit;
        otherwise a word-boundary tail).  Chunks including overlap may be up
        to roughly ``max_chars + overlap_chars`` characters long.

    Returns
    -------
    list[str]
        Chunks in document order.  Whitespace-only input returns ``[]``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    max_chars = int(max_chars)
    overlap_chars = int(overlap_chars)
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")
    if not text or not text.strip():
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    # Paragraph -> sentence -> (if needed) hard-split pieces.
    units: List[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(normalized):
        paragraph = _WS_INLINE.sub(" ", paragraph).strip()
        if not paragraph:
            continue
        for sentence in _SENTENCE_BREAK.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) > max_chars:
                units.extend(_hard_split(sentence, max_chars))
            else:
                units.append(sentence)
    if not units:
        return []

    # First pass: pack whole sentences without overlap.
    groups: List[List[str]] = []
    current: List[str] = []
    current_len = 0
    for unit in units:
        added = len(unit) + (1 if current else 0)
        if current and current_len + added > max_chars:
            groups.append(current)
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len += added
    if current:
        groups.append(current)

    # Second pass: prepend overlap taken from the end of the previous group.
    chunks: List[str] = []
    for index, group in enumerate(groups):
        body = " ".join(group)
        if index == 0 or overlap_chars == 0:
            chunks.append(body)
            continue

        previous = groups[index - 1]
        tail_units: List[str] = []
        tail_len = 0
        for unit in reversed(previous):
            extra = len(unit) + (1 if tail_units else 0)
            if tail_len + extra > overlap_chars:
                break
            tail_units.insert(0, unit)
            tail_len += extra

        if tail_units:
            chunks.append(" ".join(tail_units + group))
            continue

        # Previous group had no whole sentence small enough: use a character
        # tail of the previous chunk snapped to a word boundary.
        previous_text = " ".join(previous)
        tail = previous_text[-overlap_chars:]
        if len(previous_text) > overlap_chars and " " in tail:
            tail = tail.split(" ", 1)[1]
        tail = tail.strip()
        chunks.append(f"{tail} {body}" if tail else body)

    return chunks
