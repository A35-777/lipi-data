"""Query analysis: lipi-lid language ID + code-mix spans + query views.

The pipeline is deterministic and offline:

1. ``lipi-lid`` (``Lipi.detect_detailed``) labels the query's language,
   writing style and word-span segments (native Indic script, romanized Indic,
   English, uncertain or other).
2. Confident romanized-Indic segments are transliterated word-by-word into
   their native script, leaving English words/acronyms and corpus words alone.
3. Both the raw query and (when different) the transliterated query become
   retrieval *views*; the retriever embeds both and fuses their scores.

No generative model, translation model, or network call is involved.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, List, Optional

from .transliterate import LANGUAGE_TO_SCHEME, transliterate_text
from .types import QueryAnalysis, QueryView, SegmentInfo

__all__ = ["QueryAnalyzer", "analyze_query", "LANGUAGE_NAMES"]

try:  # lipi-lid >= 2.0
    from lipi import LANGUAGE_NAMES as _LIPI_LANGUAGE_NAMES
except Exception:  # pragma: no cover - only if dependency is missing
    _LIPI_LANGUAGE_NAMES = {}

LANGUAGE_NAMES = dict(_LIPI_LANGUAGE_NAMES)


@lru_cache(maxsize=1)
def _lipi():
    """Load lipi-lid once per process.  Pure NumPy, about 10 MB on disk."""
    from lipi import Lipi

    return Lipi.load()


def _clean_query(query: str) -> str:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    # NFC keeps Devanagari/Indic vowel signs composed; strip() removes noise.
    normalized = unicodedata.normalize("NFC", query)
    normalized = normalized.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    normalized = " ".join(normalized.split())
    if not normalized:
        raise ValueError("query must not be empty")
    return normalized


class QueryAnalyzer:
    """Turns a raw user query into a :class:`QueryAnalysis` with views.

    Parameters
    ----------
    transliterate_romanized:
        Convert romanized Indic words to native script for the extra
        ``"transliterated"`` view (default ``True``).  The raw view is always
        kept.
    """

    def __init__(self, transliterate_romanized: bool = True) -> None:
        self.transliterate_romanized = transliterate_romanized

    def analyze(
        self,
        query: str,
        protect_words: Optional[Iterable[str]] = None,
    ) -> QueryAnalysis:
        clean = _clean_query(query)
        try:
            result = _lipi().detect_detailed(clean)
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(f"lipi-lid failed to analyse the query: {exc}") from exc

        segments = tuple(
            SegmentInfo(
                text=seg.text,
                language=seg.language,
                language_name=seg.language_name,
                writing_style=seg.writing_style,
                confidence=float(seg.confidence),
                uncertain=bool(seg.is_uncertain),
            )
            for seg in result.segments
        )

        views: List[QueryView] = [QueryView(kind="raw", text=clean)]
        transliterated: Optional[str] = None
        if self.transliterate_romanized:
            candidate = self._build_transliterated_view(clean, result, protect_words)
            if candidate is not None and candidate != clean:
                transliterated = candidate
                views.append(QueryView(kind="transliterated", text=candidate))

        return QueryAnalysis(
            query=clean,
            language=result.language or result.primary_language or "unknown",
            language_name=result.language_name or LANGUAGE_NAMES.get(result.language, "Unknown"),
            writing_style=result.writing_style or "unknown",
            confidence=float(result.confidence),
            code_mixed=bool(result.is_code_mixed),
            uncertain=bool(result.is_uncertain),
            script=result.script or "Unknown",
            languages_detected=tuple(result.languages_detected or ()),
            segments=segments,
            transliterated=transliterated,
            views=tuple(views),
        )

    # ------------------------------------------------------------------
    # Transliterated view construction
    # ------------------------------------------------------------------
    @staticmethod
    def _build_transliterated_view(
        query: str,
        result,
        protect_words: Optional[Iterable[str]],
    ) -> Optional[str]:
        """Walk lipi-lid spans in order and transliterate the romanized ones.

        Span texts are located sequentially in the original query so
        punctuation and spacing outside the spans are preserved verbatim.  If
        lipi-lid returns no segments that align (it should not), fall back to
        treating the whole query as one romanized span when that is the
        detected writing style.
        """
        protect = protect_words
        primary = result.language or result.primary_language or "unknown"
        segments = list(result.segments or [])

        built: List[str] = []
        cursor = 0
        converted_any = False

        for seg in segments:
            if not seg.text:
                continue
            idx = query.find(seg.text, cursor)
            if idx < 0:
                continue
            built.append(query[cursor:idx])
            replacement = QueryAnalyzer._convert_segment(
                seg, query, idx, protect
            )
            if replacement is not None and replacement != seg.text:
                converted_any = True
                built.append(replacement)
            else:
                built.append(seg.text)
            cursor = idx + len(seg.text)
        built.append(query[cursor:])

        if not converted_any and cursor == 0:
            # Fallback: no segment aligned with the original string.
            if result.writing_style == "romanized" and primary in LANGUAGE_TO_SCHEME:
                replacement = transliterate_text(
                    query, primary, protect, at_sentence_start=True
                )
                if replacement != query:
                    return replacement
            return None

        candidate = "".join(built)
        # If lipi-lid missed everything due to its own input normalisation,
        # still transliterate when the query is confidently romanized Indic.
        if not converted_any and result.writing_style == "romanized" and primary in LANGUAGE_TO_SCHEME:
            replacement = transliterate_text(
                query, primary, protect, at_sentence_start=True
            )
            if replacement != query:
                return replacement
        return candidate if converted_any else None

    @staticmethod
    def _convert_segment(
        seg,
        query: str,
        seg_start: int,
        protect_words: Optional[Iterable[str]],
    ) -> Optional[str]:
        language = seg.language
        style = seg.writing_style

        # Full-script native spans (Devanagari, Tamil, ...) are already in the
        # form the multilingual encoder handles best; leave untouched.
        if style == "native" or language in ("en", "other", "unknown"):
            return None
        if language == "uncertain" or seg.is_uncertain or style == "uncertain":
            # Uncertain spans are a mix of English/acronyms and short Hindi
            # words ("main", "to", "kya").  Only high-confidence lexicon words
            # are transliterated; everything else is left as written.
            if language not in LANGUAGE_TO_SCHEME and language != "uncertain":
                return None
            target = language if language in LANGUAGE_TO_SCHEME else _pick_uncertain_language(query, seg_start, seg.text)
            if target is None:
                return None
            return transliterate_text(
                seg.text,
                target,
                protect_words,
                at_sentence_start=_is_sentence_start(query, seg_start),
                lexicon_only=True,
            )

        if style == "romanized" and language in LANGUAGE_TO_SCHEME:
            return transliterate_text(
                seg.text,
                language,
                protect_words,
                at_sentence_start=_is_sentence_start(query, seg_start),
                lexicon_only=False,
            )
        return None


def _is_sentence_start(query: str, index: int) -> bool:
    j = index - 1
    while j >= 0 and query[j].isspace():
        j -= 1
    if j < 0:
        return True
    return query[j] in ".!?।॥:;\u0964"


def _pick_uncertain_language(query: str, seg_start: int, seg_text: str) -> Optional[str]:
    """For an "uncertain" span, choose hi only if a lexicon word is present.

    ``transliterate_text(..., lexicon_only=True)`` already only converts
    lexicon words, so using hi as the target for the Devanagari lexicon is
    safe; other target scripts are not guessed from uncertain spans.
    """
    # Only worth attempting when the span has at least one ASCII letter.
    if any(ch.isascii() and ch.isalpha() for ch in seg_text):
        # Hinglish lexicon is the only lexicon we have; the function is
        # lexicon-only, so non-Hindi words pass through unchanged.
        try:
            from .transliterate import HINGLISH_LEXICON
        except Exception:  # pragma: no cover
            return None
        for token in _ascii_words(seg_text):
            if token in HINGLISH_LEXICON:
                return "hi"
    return None


_ASCII_WORD_RE = re.compile(r"[A-Za-z]+")


def _ascii_words(text: str) -> List[str]:
    return [m.group(0).lower() for m in _ASCII_WORD_RE.finditer(text)]


def analyze_query(
    query: str,
    protect_words: Optional[Iterable[str]] = None,
) -> QueryAnalysis:
    """Module-level convenience wrapper around :meth:`QueryAnalyzer.analyze`."""
    return QueryAnalyzer().analyze(query, protect_words=protect_words)
