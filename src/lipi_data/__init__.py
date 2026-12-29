"""Lipi Data — local, LLM-free multilingual retrieval for English documents.

Query in English, Hindi, Hinglish, code-mixed Hinglish, or another Indian
language and retrieve the right English passage using:

* **lipi-lid** for offline language identification, writing-style detection and
  word-span code-mixing segmentation;
* **deterministic transliteration** of romanized Indic words to native script;
* a **local multilingual E5 encoder** (no LLM, no translation model) to embed
  documents and query views in one shared vector space;
* **enhanced lexical ranking** (BM25 + acronym expansion + phrase/coverage),
  with correction/corrigendum priority;
* page/table-aware **PDF, Markdown and text** import with citations and source
  links, plus deterministic **extractive answers** with exact-answer
  highlighting.

No cloud services, APIs, or network access happen at index or query time.
"""

from .chunking import chunk_text
from .embedder import DEFAULT_MODEL, Embedder, LocalE5Embedder, download_model
from .index import Document, Retriever, make_doc_id
from .ingest import SUPPORTED_EXTENSIONS
from .query import LANGUAGE_NAMES, QueryAnalyzer, analyze_query
from .transliterate import (
    LANGUAGE_TO_SCHEME,
    supported_transliteration_languages,
    transliterate_text,
    transliterate_word,
)
from .types import (
    Answer,
    AnswerHighlight,
    AnswerItem,
    AnswerSource,
    AnswerTable,
    QueryAnalysis,
    QueryView,
    SearchResponse,
    SearchResult,
    SegmentInfo,
    TextSegment,
)

__version__ = "4.5.0"

__all__ = [
    "Retriever",
    "Document",
    "LocalE5Embedder",
    "Embedder",
    "DEFAULT_MODEL",
    "download_model",
    "QueryAnalyzer",
    "analyze_query",
    "LANGUAGE_NAMES",
    "SUPPORTED_EXTENSIONS",
    "chunk_text",
    "transliterate_text",
    "transliterate_word",
    "LANGUAGE_TO_SCHEME",
    "supported_transliteration_languages",
    "QueryAnalysis",
    "QueryView",
    "SearchResponse",
    "SearchResult",
    "SegmentInfo",
    "Answer",
    "AnswerHighlight",
    "AnswerItem",
    "AnswerSource",
    "AnswerTable",
    "TextSegment",
    "make_doc_id",
    "__version__",
]

from .planner import Plan, plan_query
from .session import Session
__all__ += ["Plan","plan_query","Session"]
