"""Public datatypes returned by Lipi Data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class SegmentInfo:
    """One word-span from lipi-lid's language / code-mixing detector."""

    text: str
    language: str
    language_name: str
    writing_style: str
    confidence: float
    uncertain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QueryView:
    """A deterministic query representation that gets embedded.

    ``kind`` is ``"raw"`` (the user's query untouched) or
    ``"transliterated"`` (romanized Indic words converted to their native
    script, English words left alone).
    """

    kind: str
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QueryAnalysis:
    """Result of running lipi-lid + deterministic transliteration on a query."""

    query: str
    language: str
    language_name: str
    writing_style: str
    confidence: float
    code_mixed: bool
    uncertain: bool
    script: str
    languages_detected: Tuple[str, ...]
    segments: Tuple[SegmentInfo, ...]
    transliterated: Optional[str]
    views: Tuple[QueryView, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TextSegment:
    """A piece of answer text, optionally marked as the exact answer span."""

    text: str
    highlight: bool = False


@dataclass(frozen=True)
class AnswerSource:
    """A cited document/page shown above or below an answer."""

    index: int
    doc_id: str
    title: str
    citation: str
    source: str = ""
    source_link: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    kind: str = "text"
    is_correction: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerItem:
    """One bullet / step in an answer, tied to its source."""

    text: str
    source_index: int
    citation: str = ""
    doc_id: str = ""
    title: str = ""
    source_link: str = ""
    page_start: Optional[int] = None
    kind: str = "text"
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerTable:
    """A table excerpt shown with an answer, with matched rows highlighted."""

    headers: Tuple[str, ...]
    rows: Tuple[Tuple[str, ...], ...]
    highlighted_rows: Tuple[int, ...] = ()
    source_index: int = 1
    doc_id: str = ""
    title: str = ""
    citation: str = ""
    source_link: str = ""
    caption: str = ""
    page_start: Optional[int] = None
    is_correction: bool = False
    highlighted_column: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerHighlight:
    """The exact extractive snippet that answers the query."""

    text: str
    source_index: int
    doc_id: str
    title: str
    citation: str
    source_link: str = ""
    kind: str = "sentence"
    primary: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Answer:
    """Deterministic, extractive, cited answer composed from retrieved chunks.

    No generative model is involved: the lead, key points, steps and table
    excerpt are selected sentences/rows from the retrieved English documents,
    with the exact answer spans marked for highlighting and every item tied to
    a page/table citation.
    """

    query: str
    primary_source: Optional[AnswerSource]
    summary: str
    summary_segments: Tuple[TextSegment, ...]
    key_points: Tuple[AnswerItem, ...] = ()
    steps: Tuple[AnswerItem, ...] = ()
    table: Optional[AnswerTable] = None
    sources: Tuple[AnswerSource, ...] = ()
    highlights: Tuple[AnswerHighlight, ...] = ()
    mode: str = "general"
    direct_answer: str = ""
    sections: Tuple[str, ...] = ()
    status: str = "answered"
    verified: bool = False
    plan: Dict[str, Any] = field(default_factory=dict)
    verification: Dict[str, Any] = field(default_factory=dict)
    calculation: Dict[str, Any] = field(default_factory=dict)
    localization: str = "source"

    @property
    def label(self):
        if not self.direct_answer:
            return "abstained"
        return "verified" if self.verified else "extractive"

    def to_dict(self) -> Dict[str, Any]:
        return dict(asdict(self), label=self.label)


@dataclass(frozen=True)
class SearchResult:
    """One ranked document chunk with citation and correction metadata."""

    rank: int
    score: float
    dense_score: float
    lexical_score: float
    text: str
    doc_id: str
    chunk_index: int
    best_view: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    title: str = ""
    citation: str = ""
    source: str = ""
    source_link: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section: str = ""
    kind: str = "text"
    table: Optional[Dict[str, Any]] = None
    table_stats: Optional[Dict[str, Any]] = None
    is_correction: bool = False
    correction_boost: float = 0.0
    correction_label: str = ""
    highlights: Tuple[Dict[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SearchResponse:
    """Everything returned by :meth:`lipi_data.Retriever.search`."""

    query: str
    analysis: QueryAnalysis
    results: Tuple[SearchResult, ...]
    top_k: int
    latency_ms: float
    answer: Optional[Answer] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.answer:
            data["answer"]["label"] = self.answer.label
        return data

    @property
    def texts(self) -> List[str]:
        return [r.text for r in self.results]

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)
