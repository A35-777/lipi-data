"""Document ingestion, local vector storage, hybrid retrieval and persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .answer import compose_answer as _compose_answer
from .answer import is_computed_query as _is_computed_query
from .answer import is_summary_query as _is_summary_query
from .chunking import chunk_text
from .embedder import DEFAULT_MODEL, LocalE5Embedder
from .ingest import (
    DEFAULT_PATTERNS,
    ChunkData,
    chunk_blocks,
    extract_blocks,
    format_citation,
    parse_text_blocks,
    source_link,
)
from .formats import FORMATS, records
from .planner import plan_query, schema
from .reasoning import resolve, stop, localize
from .types import Answer
from .query import QueryAnalyzer
from .ranking import (
    CORRECTION_BOOST,
    LEXICAL_STOPWORDS,
    TOKEN_RE,
    detect_correction,
    expand_query_tokens,
    find_highlight_spans,
    fuzzy_expand_terms,
    fuzzy_token_match,
    lexical_query_tokens,
    phrase_bigrams,
    romanize_query_tokens,
)
from .types import QueryAnalysis, SearchResponse, SearchResult

__all__ = ["Document", "Retriever", "make_doc_id"]

LOGGER = logging.getLogger("lipi_data.index")

FORMAT_NAME = "lipi-data-index"
FORMAT_VERSION = 3
PACKAGE_VERSION = "0.5.1"

_ALPHA_WORD_RE = re.compile(r"[a-z]+")
_MD_HEADING_LINE_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+\S")
_PIPE_TABLE_RE = re.compile(r"(?m)^\s*\|?.+\|.+\n\s*\|?\s*:?-{2,}")
_EMPTY_SENTINELS = ("", "continued", "(continued)", "table continued")

# Weights of the extra lexical signals blended into BM25 (then re-normalised).
_LEXICAL_PHRASE_WEIGHT = 0.18
_LEXICAL_COVERAGE_WEIGHT = 0.06

# A correction passage is boosted only when its unboosted hybrid score is at
# most this far below the best non-correction passage.
CORRECTION_GATE_TOLERANCE = 0.01


@dataclass
class Document:
    """A document to index.

    Parameters
    ----------
    text:
        Full document text (English documents are the primary use case).
    doc_id:
        Stable identifier.  Re-adding the same ``doc_id`` replaces the old
        chunks (default ``replace=True``).  If omitted, an id is derived from
        the text hash so re-adding identical text is idempotent.
    metadata:
        Arbitrary JSON-serialisable dict stored alongside every chunk.  A
        string ``"title"`` is used to prefix the embedded passage (otherwise
        a title is derived from the first Markdown heading, short first line
        or filename).
    blocks:
        Optional pre-extracted :class:`lipi_data.ingest.Block` sequence
        (page/table aware).  :meth:`Retriever.add_file` and
        :meth:`Retriever.add_directory` fill this automatically for PDFs,
        Markdown and plain text; if omitted, ``text`` is parsed for Markdown
        headings and pipe tables.
    """

    text: str
    doc_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    blocks: Optional[Sequence[Any]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("Document.text must be a string")
        if self.metadata is None:
            self.metadata = {}
        elif not isinstance(self.metadata, dict):
            raise TypeError("Document.metadata must be a dict")
        else:
            self.metadata = dict(self.metadata)
        if self.blocks is not None:
            if not isinstance(self.blocks, (list, tuple)):
                raise TypeError(
                    "Document.blocks must be a list/tuple of blocks or None"
                )
            self.blocks = list(self.blocks)


def make_doc_id(text: str) -> str:
    """Deterministic document id derived from the document text."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"doc-{digest}"


_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.M)
_TITLE_MAX_CHARS = 160


def _derive_title(
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
    doc_id: Optional[str] = None,
) -> str:
    """Choose a short document title used to prefix every chunk when embedding.

    Priority: explicit ``metadata["title"]``, first Markdown heading, a short
    first non-empty line, then a humanised filename / path / doc id.  Returns
    ``""`` when nothing sensible is available.
    """
    meta = metadata or {}

    def _clean(value: Any) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(value.split())[:_TITLE_MAX_CHARS].strip()

    explicit = _clean(meta.get("title"))
    if explicit:
        return explicit

    match = _MD_HEADING_RE.search(text or "")
    if match:
        heading = _clean(match.group(1))
        if heading:
            return heading

    for line in (text or "").splitlines():
        candidate = _clean(line)
        if not candidate:
            continue
        if candidate.startswith("#"):
            continue
        if len(candidate) <= 120:
            return candidate
        break

    def _stem(value: str) -> str:
        name = Path(value.replace("\\", "/")).name
        for ext in (".markdown", ".pdf", ".txt", ".md"):
            if name.lower().endswith(ext):
                name = name[: -len(ext)]
                break
        return _clean(name.replace("-", " ").replace("_", " "))

    for key in ("filename", "path", "source", "doc_id"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            humanized = _stem(value)
            if humanized:
                return humanized
    if isinstance(doc_id, str) and doc_id.strip():
        return _stem(doc_id)
    return ""


def _looks_like_markdown(text: str) -> bool:
    return bool(
        _MD_HEADING_LINE_RE.search(text or "") or _PIPE_TABLE_RE.search(text or "")
    )


def _blocks_for_document(doc: Document) -> List[Any]:
    if doc.blocks is not None:
        return list(doc.blocks)
    meta = doc.metadata or {}
    fmt = str(meta.get("format") or "").lower()
    markdown = fmt in {"md", "markdown"} or (
        fmt not in {"txt", "text", "pdf"} and _looks_like_markdown(doc.text)
    )
    return parse_text_blocks(doc.text, "md" if markdown else "txt")


# ---------------------------------------------------------------------------
# Lexical (BM25) component
# ---------------------------------------------------------------------------
def _doc_tokens(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def _lexical_query_tokens(query: str) -> List[str]:
    return lexical_query_tokens(query)


class _BM25Index:
    """Small, dependency-free BM25 index over chunk texts."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.n = len(texts)
        self.doc_tfs: List[Counter] = []
        self.doc_token_sets: List[set] = []
        self.doc_bigram_sets: List[set] = []
        self.doc_lens = np.zeros(self.n, dtype=np.float64)
        doc_freq: Counter = Counter()
        for i, text in enumerate(texts):
            tokens = _doc_tokens(text)
            tf = Counter(tokens)
            self.doc_tfs.append(tf)
            self.doc_token_sets.append(set(tokens))
            self.doc_bigram_sets.append(set(zip(tokens, tokens[1:])))
            self.doc_lens[i] = len(tokens)
            for term in tf:
                doc_freq[term] += 1
        self.avgdl = float(self.doc_lens.mean()) if self.n else 0.0
        self.vocab: set = set(doc_freq)
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def score(self, query_terms: Sequence[Any]) -> np.ndarray:
        """Score chunks for raw tokens or ``(term, weight)`` pairs."""
        scores = np.zeros(self.n, dtype=np.float64)
        if self.n == 0 or not query_terms:
            return scores
        weighted: Dict[str, float] = {}
        for item in query_terms:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                term, weight = str(item[0]), float(item[1])
            else:
                term, weight = str(item), 1.0
            if weight > weighted.get(term, 0.0):
                weighted[term] = weight
        avgdl = self.avgdl or 1.0
        for term, weight in weighted.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.doc_tfs):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (
                    1.0 - self.b + self.b * self.doc_lens[i] / avgdl
                )
                scores[i] += weight * idf * freq * (self.k1 + 1.0) / denom
        return scores


_NUMBER_CELL_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_NON_NUMERIC_HEADER_RE = re.compile(
    r"\b(?:date|time|id|order|invoice|receipt|voucher|delivery|ref|code|phone|mobile|"
    r"customer|city|item|description|category|mode|status|depot|against|name|particulars?)\b",
    re.I,
)
_CURRENCY_HEADER_RE = re.compile(
    r"\b(?:amount|total|price|cost|fee|fees|balance|salary|rent|value|payment|paid|"
    r"charge|charges|expense|expenses|income|revenue|budget|net|gross)\b",
    re.I,
)


def _parse_number(value: Any) -> Optional[float]:
    """Parse a numeric table cell (handles ₹, Rs, commas, %, lakh/crore)."""
    text = str(value or "").strip()
    if not text:
        return None
    low = text.lower()
    multiplier = 1.0
    if "crore" in low:
        multiplier = 1e7
    elif "lakh" in low or "lac" in low:
        multiplier = 1e5
    cleaned = (
        text.replace("₹", " ")
        .replace("Rs.", " ")
        .replace("Rs", " ")
        .replace("INR", " ")
        .replace(",", "")
    )
    match = _NUMBER_CELL_RE.search(cleaned)
    if not match:
        return None
    try:
        return float(match.group(0)) * multiplier
    except ValueError:
        return None


def _compute_table_stats(
    chunks: Sequence[ChunkData],
) -> Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]]:
    """Aggregate numeric columns across all chunks of each logical table.

    Tables larger than ``chunk_size`` are split by rows (with the header
    repeated); grouping by ``(section, headers)`` reconstructs the full table
    so totals/counts can be answered exactly and deterministically.
    """
    groups: Dict[Tuple[str, Tuple[str, ...]], List[List[str]]] = {}
    for chunk in chunks:
        if chunk.kind != "table" or chunk.table is None:
            continue
        headers = tuple(str(h) for h in chunk.table.headers)
        key = (str(chunk.section or chunk.table.caption or ""), headers)
        groups.setdefault(key, []).extend([list(row) for row in chunk.table.rows])
    stats: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]] = {}
    for (caption, headers), rows in groups.items():
        columns: Dict[str, Any] = {}
        for col_index, header in enumerate(headers):
            if _NON_NUMERIC_HEADER_RE.search(header):
                continue
            values: List[float] = []
            non_empty = 0
            has_currency_marker = False
            for row in rows:
                cell = str(row[col_index]) if col_index < len(row) else ""
                if not cell.strip():
                    continue
                non_empty += 1
                if "₹" in cell or re.search(r"\b(?:rs\.?|inr)\b", cell, re.I):
                    has_currency_marker = True
                number = _parse_number(cell)
                if number is not None:
                    values.append(number)
            if not values or non_empty == 0:
                continue
            if len(values) / float(non_empty) < 0.6:
                continue
            columns[header] = {
                "sum": float(sum(values)),
                "count": len(values),
                "min": float(min(values)),
                "max": float(max(values)),
                "currency": bool(
                    has_currency_marker or _CURRENCY_HEADER_RE.search(header)
                ),
            }
        stats[(caption, headers)] = {
            "caption": caption,
            "headers": list(headers),
            "row_count": len(rows),
            "columns": columns,
        }
    return stats


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"expecting a 2-D embedding matrix, got shape {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------
class Retriever:
    """Local multilingual retriever over documents (PDF, Markdown, text).

    Example
    -------
    >>> r = Retriever()                                   # doctest: +SKIP
    >>> r.add_text("Employees can withdraw PF after retirement.", doc_id="pf")
    >>> r.search("PF ka paisa kab milega?").results[0].doc_id
    'pf'

    Parameters
    ----------
    embedder:
        Object implementing :class:`lipi_data.embedder.Embedder`.  Defaults to
        :class:`lipi_data.LocalE5Embedder` using ``LIPI_DATA_MODEL`` (or
        ``intfloat/multilingual-e5-small``), loaded offline on first use.
    analyzer:
        :class:`lipi_data.QueryAnalyzer`; created with defaults if omitted.
    chunk_size, chunk_overlap:
        Passed to the chunker.  Defaults to 500/100.  Tables are kept whole
        up to ``chunk_size`` and split by rows (repeating the header) if
        larger.
    lexical_weight:
        Weight of the normalised enhanced-lexical score in the final hybrid
        score (``0`` disables lexical matching, ``1`` uses lexical only).
        Defaults to ``0.10``.
    embed_batch_size:
        Batch size for the default embedder.

    Notes
    -----
    Each chunk is embedded as ``"<document title>\\n<chunk text>"``.  The
    title comes from ``metadata["title"]``, the first Markdown heading, a
    short first line, or the filename; the stored/returned chunk text itself
    is unchanged.  Every result carries page/section citations, a local source
    link, table data (for table chunks), correction flags and exact-term
    highlight spans.  :meth:`search` also returns a deterministic extractive
    :class:`lipi_data.types.Answer`.
    """

    def __init__(
        self,
        embedder: Any = None,
        analyzer: Optional[QueryAnalyzer] = None,
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        lexical_weight: float = 0.10,
        embed_batch_size: int = 32,
    ) -> None:
        if int(chunk_size) < 50:
            raise ValueError("chunk_size must be at least 50")
        if not (0 <= int(chunk_overlap) < int(chunk_size)):
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if not 0.0 <= float(lexical_weight) <= 1.0:
            raise ValueError("lexical_weight must be between 0 and 1")

        if embedder is None:
            model_name = os.environ.get("LIPI_DATA_MODEL", DEFAULT_MODEL)
            embedder = LocalE5Embedder(
                model_name=model_name,
                batch_size=int(embed_batch_size),
            )
        self.embedder = embedder
        self.analyzer = analyzer or QueryAnalyzer()
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        self.lexical_weight = float(lexical_weight)
        self.embed_batch_size = int(embed_batch_size)

        self._records: List[Dict[str, Any]] = []
        self._vectors: Optional[np.ndarray] = None  # (num_chunks, dim), L2-normalised
        self._vocab_cache: Optional[set] = None
        self._bm25_cache: Optional[_BM25Index] = None

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_documents(
        cls, documents: Iterable[Document], **kwargs: Any
    ) -> "Retriever":
        """Build a retriever in one call: ``Retriever.from_documents([...])``."""
        embedder = kwargs.pop("embedder", None)
        analyzer = kwargs.pop("analyzer", None)
        retriever = cls(embedder=embedder, analyzer=analyzer, **kwargs)
        retriever.add_documents(documents)
        return retriever

    # ------------------------------------------------------------------
    # Basics
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._records)

    @property
    def is_empty(self) -> bool:
        return not self._records

    def stats(self) -> Dict[str, Any]:
        doc_ids = {r["doc_id"] for r in self._records}
        return {
            "num_documents": len(doc_ids),
            "num_chunks": len(self._records),
            "embedder": self.embedder.name,
            "dimension": int(self._vectors.shape[1])
            if self._vectors is not None
            else None,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "lexical_weight": self.lexical_weight,
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return ``[{doc_id, title, chunks, metadata}]`` in insertion order."""
        docs: Dict[str, Dict[str, Any]] = {}
        for record in self._records:
            entry = docs.get(record["doc_id"])
            if entry is None:
                entry = {
                    "doc_id": record["doc_id"],
                    "title": record.get("title", ""),
                    "chunks": 0,
                    "metadata": dict(record["metadata"]),
                }
                docs[record["doc_id"]] = entry
            entry["chunks"] += 1
        return list(docs.values())

    def _invalidate(self) -> None:
        self._schema = None
        self._vocab_cache = None
        self._bm25_cache = None

    def _vocab(self) -> set:
        if self._vocab_cache is None:
            vocab: set = set()
            for record in self._records:
                for token in _ALPHA_WORD_RE.findall(record["text"].lower()):
                    if len(token) >= 2:
                        vocab.add(token)
            self._vocab_cache = vocab
        return self._vocab_cache

    def _bm25(self) -> _BM25Index:
        if self._bm25_cache is None:
            # Headings/sections are useful lexical context even though they
            # are not repeated inside the stored chunk text.
            texts = [
                "\n".join(
                    part
                    for part in (
                        str(record.get("title") or ""),
                        str(record.get("section") or ""),
                        record["text"],
                    )
                    if part
                )
                for record in self._records
            ]
            self._bm25_cache = _BM25Index(texts)
        return self._bm25_cache

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def add_documents(
        self, documents: Iterable[Document], *, replace: bool = True
    ) -> List[str]:
        """Chunk and embed documents.

        With ``replace=True`` (default) any existing chunks with the same
        ``doc_id`` are removed first, so re-indexing a document updates it.
        With ``replace=False`` new chunks are appended even if the id exists.
        Empty/whitespace-only documents produce no chunks (and, with
        ``replace=True``, clear any previous chunks for that id).

        Returns the list of affected document ids.
        """
        prepared: List[
            Tuple[str, List[ChunkData], Dict[str, Any], str, Dict[str, Any]]
        ] = []
        for doc in documents:
            if not isinstance(doc, Document):
                raise TypeError("add_documents expects Document instances")
            doc_id = doc.doc_id if doc.doc_id is not None else make_doc_id(doc.text)
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError("doc_id must be a non-empty string")
            metadata = dict(doc.metadata)
            blocks = _blocks_for_document(doc)
            chunks = chunk_blocks(blocks, self.chunk_size, self.chunk_overlap)
            title = _derive_title(doc.text, metadata, doc_id)
            corr_meta = dict(metadata)
            corr_meta["doc_id"] = doc_id
            corr_meta["title"] = title
            is_corr, strength, markers, label = detect_correction(
                doc.text, title=title, metadata=corr_meta
            )
            correction = {
                "is_correction": bool(is_corr),
                "correction_strength": float(strength),
                "correction_markers": list(markers),
                "correction_label": label,
            }
            prepared.append((doc_id, chunks, metadata, title, correction))
        if not prepared:
            return []

        # If the same doc_id appears multiple times in one batch, the last wins
        # (dict preserves first-insertion order).
        latest: Dict[
            str, Tuple[List[ChunkData], Dict[str, Any], str, Dict[str, Any]]
        ] = {}
        for doc_id, chunks, metadata, title, correction in prepared:
            latest[doc_id] = (chunks, metadata, title, correction)
        affected = list(latest.keys())

        new_records: List[Dict[str, Any]] = []
        passages: List[str] = []
        for doc_id, (chunks, metadata, title, correction) in latest.items():
            table_stats = _compute_table_stats(chunks)
            for chunk_index, chunk in enumerate(chunks):
                fields = chunk.record_fields()
                chunk_stats = None
                if chunk.kind == "table" and chunk.table is not None:
                    key = (
                        str(chunk.section or chunk.table.caption or ""),
                        tuple(str(h) for h in chunk.table.headers),
                    )
                    chunk_stats = table_stats.get(key)
                record: Dict[str, Any] = {
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "title": title,
                    "text": chunk.text,
                    "metadata": metadata,
                    **fields,
                    "table_stats": chunk_stats,
                    "is_correction": bool(correction["is_correction"]),
                    "correction_strength": float(correction["correction_strength"]),
                    "correction_markers": list(correction["correction_markers"]),
                    "correction_label": str(correction["correction_label"]),
                }
                new_records.append(record)
                # Title-prefix only the embedded passage; stored text stays raw.
                passages.append(f"{title}\n{chunk.text}" if title else chunk.text)

        if replace:
            affected_set = set(affected)
            keep_indices = [
                i
                for i, record in enumerate(self._records)
                if record["doc_id"] not in affected_set
            ]
        else:
            keep_indices = list(range(len(self._records)))

        old_records = self._records
        old_vectors = self._vectors

        kept_vectors: Optional[np.ndarray] = None
        if keep_indices:
            if old_vectors is None:  # pragma: no cover - invariant
                raise RuntimeError("index is corrupted: vectors missing")
            kept_vectors = old_vectors[keep_indices]

        new_vectors: Optional[np.ndarray] = None
        if passages:
            raw = self.embedder.embed_passages(passages)
            new_vectors = _l2_normalize_rows(np.asarray(raw, dtype=np.float32))
            if new_vectors.shape[0] != len(passages):
                raise RuntimeError(
                    "embedder returned "
                    f"{new_vectors.shape[0]} vectors for {len(passages)} passages"
                )

        if kept_vectors is not None and new_vectors is not None:
            if kept_vectors.shape[1] != new_vectors.shape[1]:
                raise ValueError(
                    "embedder dimension changed: index has "
                    f"{kept_vectors.shape[1]}, new vectors have {new_vectors.shape[1]}"
                )
            vectors = np.vstack([kept_vectors, new_vectors]).astype(
                np.float32, copy=False
            )
        elif new_vectors is not None:
            vectors = new_vectors
        elif kept_vectors is not None:
            vectors = kept_vectors
        else:
            vectors = None

        self._records = [old_records[i] for i in keep_indices] + new_records
        self._vectors = vectors
        self._invalidate()
        return affected

    def add_text(
        self,
        text: str,
        doc_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        replace: bool = True,
    ) -> str:
        """Add one raw text document and return its document id.

        Markdown headings and pipe tables inside ``text`` are detected
        automatically, so pasted Markdown tables become table-aware chunks.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        resolved_id = doc_id if doc_id is not None else make_doc_id(text)
        self.add_documents(
            [Document(text=text, doc_id=resolved_id, metadata=metadata or {})],
            replace=replace,
        )
        return resolved_id

    def add_file(
        self,
        path: str | os.PathLike,
        doc_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        encoding: str = "utf-8-sig",
        errors: str = "replace",
        replace: bool = True,
    ) -> str:
        """Index a PDF, Markdown or text file.

        PDFs are extracted page by page with ``pdfplumber`` (tables become
        table chunks; every chunk records its page range).  The default
        ``doc_id`` is the file path, so re-adding the same path updates the
        document.
        """
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"document file not found: {file_path}")
        suffix = file_path.suffix.lower()
        if suffix in FORMATS:
            blocks, info, text = extract_blocks(
                file_path, encoding=encoding, errors=errors
            )
            meta = {
                "source": str(file_path),
                "filename": file_path.name,
                "format": suffix[1:],
                **info,
            }
        elif suffix == ".pdf":
            blocks, info, text = extract_blocks(file_path)
            meta: Dict[str, Any] = {
                "source": str(file_path),
                "filename": file_path.name,
                "format": "pdf",
                **info,
                "pages": int(info.get("pages", 0) or 0),
            }
        else:
            text = file_path.read_text(encoding=encoding, errors=errors)
            fmt = "md" if suffix in (".md", ".markdown") else "txt"
            blocks = parse_text_blocks(text, fmt)
            meta = {"source": str(file_path), "filename": file_path.name}
        if metadata:
            meta.update(metadata)
        resolved_id = doc_id if doc_id is not None else file_path.as_posix()
        self.add_documents(
            [Document(text=text, doc_id=resolved_id, metadata=meta, blocks=blocks)],
            replace=replace,
        )
        return resolved_id

    def add_directory(
        self,
        path: str | os.PathLike,
        patterns: Optional[Sequence[str]] = None,
        *,
        recursive: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        encoding: str = "utf-8-sig",
        errors: str = "replace",
        replace: bool = True,
        progress: Any = None,
    ) -> List[str]:
        """Index every matching document under a directory.

        Defaults to ``*.txt``, ``*.md``, ``*.markdown`` and ``*.pdf``.
        Documents get the directory-relative POSIX path as ``doc_id`` and carry
        ``source``, ``path`` and ``format`` in their metadata (PDFs also carry
        ``pages``).  Unreadable PDFs are skipped with a warning so one corrupt
        file does not block a folder import.
        """
        root = Path(path)
        if not root.is_dir():
            raise NotADirectoryError(f"documents directory not found: {root}")
        glob_patterns = tuple(patterns) if patterns else DEFAULT_PATTERNS

        found: set = set()
        for pattern in glob_patterns:
            iterator = root.rglob(pattern) if recursive else root.glob(pattern)
            for candidate in iterator:
                if candidate.is_file():
                    found.add(candidate)
        files = sorted(found, key=lambda p: p.relative_to(root).as_posix())

        docs: List[Document] = []
        for n, file_path in enumerate(files, 1):
            if progress:
                progress(n, len(files))
            relative = file_path.relative_to(root).as_posix()
            suffix = file_path.suffix.lower()
            meta: Dict[str, Any] = {
                "source": str(file_path),
                "path": relative,
                "format": suffix.lstrip(".") or "txt",
            }
            if suffix in FORMATS:
                try:
                    blocks, info, text = extract_blocks(
                        file_path, encoding=encoding, errors=errors
                    )
                    meta.update(info)
                except Exception as exc:
                    LOGGER.warning("Skipping %s: %s", file_path, exc)
                    continue
            elif suffix == ".pdf":
                try:
                    blocks, info, text = extract_blocks(file_path)
                except Exception as exc:
                    LOGGER.warning("Skipping PDF %s: %s", file_path, exc)
                    continue
                meta.update(info)
                meta["pages"] = int(info.get("pages", 0) or 0)
            else:
                text = file_path.read_text(encoding=encoding, errors=errors)
                fmt = "md" if suffix in (".md", ".markdown") else "txt"
                blocks = parse_text_blocks(text, fmt)
            if metadata:
                meta.update(metadata)
            docs.append(
                Document(text=text, doc_id=relative, metadata=meta, blocks=blocks)
            )
        if progress:
            progress(len(files) + 1, len(files))
        return self.add_documents(docs, replace=replace)

    def remove_document(self, doc_id: str) -> bool:
        """Remove every chunk belonging to ``doc_id``.  Returns True if found."""
        keep = [
            i for i, record in enumerate(self._records) if record["doc_id"] != doc_id
        ]
        if len(keep) == len(self._records):
            return False
        self._records = [self._records[i] for i in keep]
        if self._vectors is not None:
            self._vectors = self._vectors[keep] if keep else None
        self._invalidate()
        return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _build_result(
        self,
        index: int,
        rank: int,
        *,
        score: float,
        dense: np.ndarray,
        lexical: np.ndarray,
        correction_boost: np.ndarray,
        best_view_indices: np.ndarray,
        views: Sequence[Any],
        highlight_terms: Sequence[str],
    ) -> SearchResult:
        record = self._records[index]
        title = str(record.get("title", "") or "")
        meta = dict(record.get("metadata") or {})
        page_start = record.get("page_start")
        page_end = record.get("page_end")
        if page_start is not None:
            page_start = int(page_start)
        if page_end is not None:
            page_end = int(page_end)
        kind = str(record.get("kind") or "text")
        section = str(record.get("section") or "")
        source = str(meta.get("source") or "")
        fmt = str(meta.get("format") or "").lower()
        is_pdf = fmt == "pdf" or page_start is not None
        link = source_link(source, page_start, is_pdf=is_pdf)
        citation = format_citation(
            title,
            page_start=page_start,
            page_end=page_end,
            section=section,
            kind=kind,
        )
        table = record.get("table")
        if isinstance(table, dict):
            table = dict(table)
        else:
            table = None
        stats = record.get("table_stats")
        if isinstance(stats, dict):
            stats = dict(stats)
        else:
            stats = None
        is_corr = bool(record.get("is_correction"))
        boost = float(correction_boost[index]) if is_corr else 0.0
        label = str(record.get("correction_label") or "") if is_corr else ""
        highlights = (
            find_highlight_spans(record["text"], highlight_terms)
            if highlight_terms
            else ()
        )
        return SearchResult(
            rank=rank,
            score=float(score),
            dense_score=float(dense[index]),
            lexical_score=float(lexical[index]),
            text=record["text"],
            doc_id=record["doc_id"],
            chunk_index=int(record["chunk_index"]),
            best_view=str(views[int(best_view_indices[index])].kind),
            metadata=meta,
            title=title,
            citation=citation,
            source=source,
            source_link=link,
            page_start=page_start,
            page_end=page_end,
            section=section,
            kind=kind,
            table=table,
            table_stats=stats,
            is_correction=is_corr,
            correction_boost=boost,
            correction_label=label,
            highlights=highlights,
        )

    def add_records(
        self,
        rows: Iterable[Dict[str, Any]],
        doc_id: str,
        *,
        title: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Index flat dictionaries as a single named table."""
        block = records(rows, title or doc_id)
        self.add_documents(
            [
                Document(
                    block.text,
                    doc_id=doc_id,
                    metadata={"title": title or doc_id, **(metadata or {})},
                    blocks=[block],
                )
            ]
        )
        return doc_id

    def ask(self, query: str, **kwargs: Any) -> Answer:
        """Return a structured answer, including for empty input or no evidence."""
        if not isinstance(query, str) or not any(c.isalnum() for c in query):
            return stop(plan_query(""), "invalid_query", "Please enter a question.")
        return self.search(query, include_answer=True, **kwargs).answer or stop(
            plan_query(query)
        )

    def ask_many(self, queries: Iterable[str], **kwargs: Any) -> List[Answer]:
        return [self.ask(q, **kwargs) for q in queries]

    def session(self):
        from .session import Session

        return Session(self)

    def close(self) -> None:
        """Release this index and its cached data."""
        self._vectors = None
        self._records = []
        self._invalidate()
        if isinstance(self.embedder, LocalE5Embedder):
            self.embedder.clear_cache()

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        lexical_weight: Optional[float] = None,
        min_score: Optional[float] = None,
        include_answer: bool = True,
        answer_language: str = "source",
        document_ids: Optional[Sequence[str]] = None,
    ) -> SearchResponse:
        """Retrieve the most relevant chunks and compose an extractive answer.

        Parameters
        ----------
        query:
            English, Hindi/Indic native script, romanized Hinglish/Tanglish/
            Banglish, or code-mixed text.
        top_k:
            Maximum number of chunks to return.
        lexical_weight:
            Per-call override of the enhanced lexical weight; defaults to the
            retriever's.
        min_score:
            Optional minimum final score for returned results (and answer).
        include_answer:
            Compose the deterministic extractive :class:`Answer` (lead with
            highlighted exact-answer spans, key points, steps, table excerpt,
            cited sources).  Set ``False`` for retrieval-only benchmarks.
        """
        started = time.perf_counter()
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        top_k = int(top_k)
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")
        weight = (
            self.lexical_weight if lexical_weight is None else float(lexical_weight)
        )
        if not 0.0 <= weight <= 1.0:
            raise ValueError("lexical_weight must be between 0 and 1")

        analysis: QueryAnalysis = self.analyzer.analyze(
            query, protect_words=self._vocab() or None
        )

        if not self._records or self._vectors is None:
            return SearchResponse(
                query=analysis.query,
                analysis=analysis,
                results=(),
                top_k=top_k,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                answer=None,
            )

        if getattr(self, "_schema", None) is None:
            self._schema = schema(self._records)
        plan = plan_query(analysis.query, *self._schema)
        if not any(c.isalnum() for c in query):
            return SearchResponse(
                query,
                analysis,
                (),
                top_k,
                (time.perf_counter() - started) * 1000,
                stop(plan, "invalid_query", "Please enter a question.")
                if include_answer
                else None,
            )
        scope = set(document_ids) if document_ids is not None else None
        views = analysis.views
        query_vectors = self.embedder.embed_queries([view.text for view in views])
        query_vectors = _l2_normalize_rows(np.asarray(query_vectors, dtype=np.float32))
        if query_vectors.shape[0] != len(views):
            raise RuntimeError(
                "embedder returned "
                f"{query_vectors.shape[0]} vectors for {len(views)} query views"
            )
        if query_vectors.shape[1] != self._vectors.shape[1]:
            raise ValueError(
                "embedder dimension mismatch: index has "
                f"{self._vectors.shape[1]} dims but embedder '{self.embedder.name}' "
                f"produced {query_vectors.shape[1]} dims. Load the index with the "
                "same embedder that built it."
            )

        num_records = len(self._records)
        similarities = query_vectors @ self._vectors.T  # (views, chunks)
        best_view_indices = np.argmax(similarities, axis=0)
        dense = np.max(similarities, axis=0).astype(np.float32)

        # ---- enhanced lexical signal: BM25 + acronym expansion + phrase + coverage
        bm25 = self._bm25()
        q_tokens = _lexical_query_tokens(analysis.query)
        romanized = False
        if not q_tokens:
            # Native-script query (Devanagari, Tamil, Kannada, ...): bridge to
            # the English corpus with deterministic Latin transliteration and
            # fuzzy token matching.  English/Hinglish queries are untouched.
            q_tokens = romanize_query_tokens(analysis.query)
            romanized = bool(q_tokens)
        if q_tokens:
            if romanized:
                weighted_terms = fuzzy_expand_terms(q_tokens, bm25.vocab)
            else:
                weighted_terms = expand_query_tokens(q_tokens)
            raw_bm25 = bm25.score(weighted_terms)
            max_bm25 = float(raw_bm25.max()) if raw_bm25.size else 0.0
            bm25_norm = (
                (raw_bm25 / max_bm25).astype(np.float64)
                if max_bm25 > 0.0
                else np.zeros(num_records, dtype=np.float64)
            )
            unique_tokens = list(dict.fromkeys(q_tokens))
            bigrams = phrase_bigrams(q_tokens)
            if romanized:
                # For each romanized token, the best fuzzy match weight in a
                # chunk's token set (exact = 1.0, stem/one-edit variant < 1.0).
                token_weights = np.zeros(
                    (len(unique_tokens), num_records), dtype=np.float64
                )
                for ti, term in enumerate(unique_tokens):
                    for ci, token_set in enumerate(bm25.doc_token_sets):
                        if term in token_set:
                            token_weights[ti, ci] = 1.0
                            continue
                        best = 0.0
                        for doc_term in token_set:
                            match_weight = fuzzy_token_match(term, doc_term)
                            if match_weight > best:
                                best = match_weight
                                if best >= 0.8:
                                    break
                        token_weights[ti, ci] = best
                term_cov = (
                    token_weights.mean(axis=0)
                    if unique_tokens
                    else np.zeros(num_records)
                )
                if bigrams:
                    phrase_cov = np.zeros(num_records, dtype=np.float64)
                    for ci, bigram_set in enumerate(bm25.doc_bigram_sets):
                        hits = 0.0
                        for first, second in bigrams:
                            best_pair = 0.0
                            for doc_first, doc_second in bigram_set:
                                w1 = fuzzy_token_match(first, doc_first)
                                if w1 <= 0.0:
                                    continue
                                w2 = fuzzy_token_match(second, doc_second)
                                if w2 > 0.0:
                                    best_pair = max(best_pair, min(w1, w2))
                                    if best_pair >= 0.8:
                                        break
                            hits += best_pair
                        phrase_cov[ci] = hits / float(len(bigrams))
                else:
                    phrase_cov = np.zeros(num_records, dtype=np.float64)
            else:
                term_cov = np.array(
                    [
                        sum(1 for term in unique_tokens if term in token_set)
                        / float(len(unique_tokens))
                        for token_set in bm25.doc_token_sets
                    ],
                    dtype=np.float64,
                )
                if bigrams:
                    phrase_cov = np.array(
                        [
                            sum(1 for bigram in bigrams if bigram in bigram_set)
                            / float(len(bigrams))
                            for bigram_set in bm25.doc_bigram_sets
                        ],
                        dtype=np.float64,
                    )
                else:
                    phrase_cov = np.zeros(num_records, dtype=np.float64)
            enhanced = (
                bm25_norm
                + _LEXICAL_PHRASE_WEIGHT * phrase_cov
                + _LEXICAL_COVERAGE_WEIGHT * term_cov
            )
            max_enhanced = float(enhanced.max()) if enhanced.size else 0.0
            if max_enhanced > 0.0:
                lexical = (enhanced / max_enhanced).astype(np.float32)
            else:
                lexical = np.zeros(num_records, dtype=np.float32)
        else:
            lexical = np.zeros(num_records, dtype=np.float32)

        # Native-script queries that found real lexical anchors in the English
        # corpus (scheme names, acronyms, numbers) get a stronger lexical vote:
        # the dense model alone often confuses similar-sounding schemes
        # (Kisan Vikas Patra vs PM-Kisan) across scripts.
        effective_weight = weight
        if romanized and weight > 0.0 and lexical.size and float(lexical.max()) >= 0.5:
            effective_weight = max(weight, 0.25)
        hybrid = (1.0 - effective_weight) * dense + effective_weight * lexical
        corr_flags = np.array(
            [1 if record.get("is_correction") else 0 for record in self._records],
            dtype=np.float64,
        )
        corr_strength = np.array(
            [
                float(record.get("correction_strength") or 0.0)
                if record.get("is_correction")
                else 0.0
                for record in self._records
            ],
            dtype=np.float64,
        )
        # Corrections are preferred only when they are already topically on par
        # with the best ordinary passage: each correction's unboosted hybrid
        # score must be within CORRECTION_GATE_TOLERANCE of the best
        # non-correction score, otherwise an unrelated corrigendum would
        # outrank the passage that actually answers the query.  The boost is
        # multiplicative in headroom (h + b*(1-h)), so it is additive-like in
        # the 0.7-0.95 band, never exceeds 1.0 and preserves ordering among
        # correction passages.
        non_correction = np.where(corr_flags > 0, -1.0, hybrid)
        best_non_correction = float(non_correction.max()) if num_records else 0.0
        gate = np.clip(
            1.0 - (best_non_correction - hybrid) / CORRECTION_GATE_TOLERANCE,
            0.0,
            1.0,
        )
        gate = np.where(corr_flags > 0, gate, 0.0)
        boost_factor = CORRECTION_BOOST * corr_strength * gate
        boosted = hybrid + boost_factor * (1.0 - hybrid)
        correction_boost = (boosted - hybrid).astype(np.float64)

        # Preserve hybrid ordering within each entity tier. Missing IDs still yield search hits
        # for inspection, but never satisfy the answer verifier.
        if plan.entities and weight > 0:
            from .planner import ID, CODE

            mask = np.asarray(
                [
                    bool(
                        set(plan.entities)
                        & {
                            x.upper()
                            for x in ID.findall(r["text"]) + CODE.findall(r["text"])
                        }
                    )
                    for r in self._records
                ]
            )
            if mask.any():
                boosted = np.where(mask, boosted, boosted * 0.72)
        # Sort by final score, then corrections first, then unboosted hybrid
        # (so correction passages tied at the same boosted score keep their
        # topical order), then insertion order.
        order = np.lexsort((np.arange(num_records), -hybrid, -corr_flags, -boosted))

        returned: List[SearchResult] = []
        answer_pool: List[SearchResult] = []
        pool_limit = (
            24
            if (_is_summary_query(analysis.query) or _is_computed_query(analysis.query))
            else (16 if not analysis.query.isascii() else 6)
        )
        evidence = []
        kept = 0
        for flat_index in order:
            index = int(flat_index)
            rec = self._records[index]
            if scope is not None and rec["doc_id"] not in scope:
                continue
            score = float(boosted[index])
            if min_score is not None and score < float(min_score):
                continue
            if kept >= max(pool_limit, top_k) and not (
                rec.get("table")
                or rec.get("kind") == "properties"
                or plan.entities
                or plan.intent == "requirement"
                or re.search(r"\b(?:section|chapter|paragraph)\b", analysis.query, re.I)
            ):
                continue
            kept += 1
            result = self._build_result(
                index,
                kept,
                score=score,
                dense=dense,
                lexical=lexical,
                correction_boost=correction_boost,
                best_view_indices=best_view_indices,
                views=views,
                highlight_terms=q_tokens if kept <= max(top_k, pool_limit) else (),
            )
            evidence.append(result)
            if len(returned) < top_k:
                returned.append(result)
            if include_answer and len(answer_pool) < pool_limit:
                answer_pool.append(result)
            if len(returned) >= top_k and not include_answer:
                break

        answer = None
        if include_answer:

            def fallback():
                return _compose_answer(
                    analysis.query,
                    answer_pool,
                    embedder=self.embedder,
                    query_vectors=query_vectors,
                )

            from .routing import route

            answer = localize(
                route(
                    plan,
                    evidence,
                    fallback,
                    self.embedder
                    if isinstance(self.embedder, LocalE5Embedder)
                    else None,
                ),
                answer_language,
            )

        return SearchResponse(
            query=analysis.query,
            analysis=analysis,
            results=tuple(returned),
            top_k=top_k,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            answer=answer,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | os.PathLike) -> Path:
        """Persist chunks, vectors and a manifest to a directory."""
        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)

        vectors = (
            self._vectors.astype(np.float32, copy=False)
            if self._vectors is not None
            else np.zeros((0, 0), dtype=np.float32)
        )

        tmp_vectors = root / "vectors.tmp.npy"
        np.save(tmp_vectors, vectors)
        os.replace(tmp_vectors, root / "vectors.npy")

        tmp_chunks = root / "chunks.jsonl.tmp"
        with open(tmp_chunks, "w", encoding="utf-8", newline="\n") as handle:
            for record in self._records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_chunks, root / "chunks.jsonl")

        manifest: Dict[str, Any] = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "package_version": PACKAGE_VERSION,
            "embedder": self.embedder.name,
            "dimension": int(vectors.shape[1]) if vectors.shape[1] else None,
            "num_chunks": len(self._records),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "lexical_weight": self.lexical_weight,
            "features": [
                "pdf-tables",
                "page-citations",
                "source-links",
                "correction-priority",
                "extractive-answers",
                "exact-highlights",
            ],
            "saved_at": _now_iso(),
        }
        tmp_manifest = root / "manifest.json.tmp"
        with open(tmp_manifest, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_manifest, root / "manifest.json")
        return root

    @classmethod
    def load(
        cls,
        path: str | os.PathLike,
        embedder: Any = None,
        analyzer: Optional[QueryAnalyzer] = None,
        *,
        lexical_weight: Optional[float] = None,
    ) -> "Retriever":
        """Load an index saved by :meth:`save`.

        The embedder must match the one that built the index (same model /
        ``name``).  If ``embedder`` is omitted the default local E5 embedder
        is configured from ``LIPI_DATA_MODEL`` or the saved model id.
        """
        root = Path(path)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"not a lipi-data index (missing manifest.json): {root}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != FORMAT_NAME:
            raise ValueError(f"unsupported index format: {manifest.get('format')!r}")
        if int(manifest.get("format_version", 0)) != FORMAT_VERSION:
            raise ValueError(
                f"unsupported index format_version {manifest.get('format_version')!r}; "
                f"expected {FORMAT_VERSION} (rebuild the index with this version)"
            )

        records: List[Dict[str, Any]] = []
        chunks_path = root / "chunks.jsonl"
        with open(chunks_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        vectors = np.load(root / "vectors.npy", allow_pickle=False)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("corrupt index: vectors.npy is not a 2-D array")
        if records:
            if vectors.shape[0] != len(records):
                raise ValueError(
                    "corrupt index: chunks.jsonl and vectors.npy disagree on row count "
                    f"({len(records)} vs {vectors.shape[0]})"
                )
            saved_dim = manifest.get("dimension")
            if saved_dim is not None and int(saved_dim) != int(vectors.shape[1]):
                raise ValueError(
                    "corrupt index: manifest dimension does not match vectors.npy "
                    f"({saved_dim} vs {vectors.shape[1]})"
                )

        if embedder is None:
            saved_embedder = manifest.get("embedder") or DEFAULT_MODEL
            model_name = os.environ.get("LIPI_DATA_MODEL", saved_embedder)
            embedder = LocalE5Embedder(model_name=model_name)

        if records and embedder.name != manifest.get("embedder"):
            raise ValueError(
                f"index was built with embedder '{manifest.get('embedder')}' but "
                f"'{embedder.name}' was supplied. Pass the same embedder, e.g. "
                f"Retriever.load(path, embedder=LocalE5Embedder({manifest.get('embedder')!r}))"
            )

        retriever = cls(
            embedder=embedder,
            analyzer=analyzer,
            chunk_size=int(manifest.get("chunk_size", 500)),
            chunk_overlap=int(manifest.get("chunk_overlap", 100)),
            lexical_weight=(
                float(manifest.get("lexical_weight", 0.10))
                if lexical_weight is None
                else float(lexical_weight)
            ),
        )
        if manifest.get("package_version", "").startswith("0.3."):
            decisions = {}
            for r in records:
                if r["doc_id"] not in decisions:
                    decisions[r["doc_id"]] = detect_correction(
                        r["text"], r.get("title", ""), r.get("metadata")
                    )
                flag, strength, markers, label = decisions[r["doc_id"]]
                r.update(
                    is_correction=flag,
                    correction_strength=strength,
                    correction_markers=list(markers),
                    correction_label=label,
                )
        retriever._records = records
        retriever._vectors = vectors if records else None
        retriever._invalidate()
        return retriever
