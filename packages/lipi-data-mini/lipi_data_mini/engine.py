"""
lipi-data-mini (Gen 4) — Fast, Ultra-Light, Variable-Script Retrieval Engine.
Uses ONLY stdlib + lipi-lid + numpy (zero heavy translation deps).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .analyzer import DirectAnswer, TableAnalyzer, compose_answer
from .nlp import (
    ConceptNLP,
    LANGUAGE_SCRIPTS,
    ParsedQuery,
    SUPPORTED_SCRIPTS,
    strip_agglutinative_suffix,
    tokenize,
)


@dataclass
class MiniResponse:
    query: str
    language: str
    language_name: str
    language_conf: float
    detected_scripts: List[str]
    resolved_script: str
    skipped_lid_route: bool
    concepts: List[str]
    fuzzy_matches: List[Tuple[str, str]]
    expanded_query: str
    answer: DirectAnswer
    hits: List[Dict[str, Any]] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LipiDataMini:
    """
    Gen 4 lightweight cross-language retrieval & extractive QA engine.
    Features:
      - Precomputed inverted BM25 index (faster than linear scan)
      - Variable script/lipi support (`script="auto" | "romanized" | "devanagari" | ...`)
      - Multi-script concept glossary + fuzzy typo recovery
      - Optional CSV/table deterministic analytics (SUM/MAX/MIN/AVG)
      - Honest extractive answer composer
    """

    def __init__(
        self,
        docs: Optional[List[Dict[str, Any]]] = None,
        concepts_path: Optional[Path] = None,
        use_lid: bool = True,
    ) -> None:
        self.nlp = ConceptNLP(concepts_path=concepts_path)
        self.use_lid = use_lid
        self._detector = None
        self.docs: List[Dict[str, Any]] = []
        self.tables: List[TableAnalyzer] = []

        # Precomputed inverted BM25 index + flat metadata arrays (fast & tiny RAM)
        self._doc_lens: List[int] = []
        self._avgdl: float = 1.0
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._title_postings: Dict[str, set] = defaultdict(set)
        self._doc_cats: List[str] = []
        self._doc_tbs: List[str] = []
        self._doc_outstanding: List[bool] = []
        self._idf_cache: Dict[str, float] = {}

        if docs is not None:
            self.index_documents(docs)
        else:
            default_docs = Path(__file__).resolve().parent / "data" / "sample_docs.json"
            if not default_docs.exists():
                default_docs = Path(__file__).resolve().parent.parent / "data" / "sample_docs.json"
            if default_docs.exists():
                with open(default_docs, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                normalized_docs = [
                    {
                        "id": d["id"],
                        "title": d["title"],
                        "category": d.get("category", ""),
                        "time_bucket": d.get("time_bucket", ""),
                        "text": f"{d['summary']} {d['details']}",
                    }
                    for d in raw
                ]
                self.index_documents(normalized_docs)

    def load_detector(self) -> None:
        if self.use_lid and self._detector is None:
            from lipi import Lipi

            self._detector = Lipi.load()

    def add_table(self, csv_text: str, name: str = "table.csv") -> TableAnalyzer:
        ta = TableAnalyzer(csv_text, name=name)
        self.tables.append(ta)
        return ta

    def index_documents(self, docs: List[Dict[str, Any]]) -> None:
        """Build a fast inverted BM25 index with precomputed IDF & flat metadata."""
        self.docs = list(docs)
        self._doc_lens = []
        self._postings = defaultdict(list)
        self._title_postings = defaultdict(set)
        self._doc_cats = []
        self._doc_tbs = []
        self._doc_outstanding = []

        for idx, doc in enumerate(self.docs):
            title = str(doc.get("title", ""))
            text = str(doc.get("text", ""))
            self._doc_cats.append(str(doc.get("category", "")).lower())
            self._doc_tbs.append(str(doc.get("time_bucket", "")).lower())
            self._doc_outstanding.append("outstanding" in title.lower())

            for t in set(tokenize(title)):
                self._title_postings[t].add(idx)

            body_toks = tokenize(f"{title} {text}")
            stemmed_extras = [
                strip_agglutinative_suffix(t)
                for t in body_toks
                if strip_agglutinative_suffix(t) != t
            ]
            all_toks = body_toks + stemmed_extras
            self._doc_lens.append(max(1, len(body_toks)))
            for term, freq in Counter(all_toks).items():
                self._postings[term].append((idx, freq))

        n_docs = max(1, len(self.docs))
        self._idf_cache = {
            term: math.log(1.0 + (n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self._postings.items()
        }
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

    def _detect_language(self, query: str) -> Tuple[str, str, float, bool]:
        if not self.use_lid:
            return ("auto", "Auto", 1.0, False)
        self.load_detector()
        det = self._detector.detect(query)
        is_pure_en = det.language == "en" and not det.code_mixed and det.confidence >= 0.72
        return (det.language, det.language_name, float(det.confidence), is_pure_en)

    def search(
        self,
        query: str,
        script: str = "auto",
        top_k: int = 5,
    ) -> MiniResponse:
        q = (query or "").strip()
        if not q:
            return MiniResponse(
                query="",
                language="unknown",
                language_name="Unknown",
                language_conf=0.0,
                detected_scripts=["latin"],
                resolved_script=script if script in SUPPORTED_SCRIPTS and script != "auto" else "romanized",
                skipped_lid_route=True,
                concepts=[],
                fuzzy_matches=[],
                expanded_query="",
                answer=DirectAnswer(
                    found=False,
                    headline="No reliable answer found",
                    explanation="Query was empty.",
                    intent="fact",
                    confidence="NOT_FOUND",
                    score=0.0,
                ),
                hits=[],
                timings_ms={"lid": 0.0, "nlp": 0.0, "bm25": 0.0, "answer": 0.0},
                total_latency_ms=0.0,
            )

        # Stage 1: lipi-lid language routing
        t0 = time.perf_counter()
        lang, lang_name, conf, is_pure_en = self._detect_language(q)
        s1_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Variable-script multi-script NLP + fuzzy matching + intent parsing
        t1 = time.perf_counter()
        parsed: ParsedQuery = self.nlp.parse(q, script=script)
        s2_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 3: Ultra-fast precomputed inverted BM25 retrieval
        t2 = time.perf_counter()
        k1, b = 1.5, 0.75
        avgdl = self._avgdl
        scores: Dict[int, float] = {}
        matched_terms: Dict[int, List[str]] = {}
        doc_lens = self._doc_lens
        postings_map = self._postings
        title_map = self._title_postings
        idf_map = self._idf_cache

        for term in parsed.expanded_terms:
            postings = postings_map.get(term)
            if not postings:
                continue
            idf = idf_map[term]
            title_hits = title_map.get(term)
            for idx, freq in postings:
                tf_part = (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (doc_lens[idx] / avgdl)))
                add = idf * (tf_part + (1.4 if title_hits and idx in title_hits else 0.0))
                scores[idx] = scores.get(idx, 0.0) + add
                ml = matched_terms.get(idx)
                if ml is None:
                    matched_terms[idx] = [term]
                else:
                    ml.append(term)

        # Flat-array concept category & time-bucket precision boosts (only boost when topic/category signal exists)
        cset = set(parsed.concepts)
        t_filter = parsed.time_filter
        want_neg = "neg_missing" in cset
        doc_cats = self._doc_cats
        doc_tbs = self._doc_tbs
        doc_out = self._doc_outstanding
        for idx in range(len(self.docs)):
            has_lex = idx in scores
            cat = doc_cats[idx]
            if cat and cat in cset:
                scores[idx] = scores.get(idx, 0.0) + 4.5
                has_lex = True
            if has_lex and t_filter and doc_tbs[idx] == t_filter:
                scores[idx] = scores.get(idx, 0.0) + 5.0
            if has_lex and want_neg and doc_out[idx]:
                scores[idx] = scores.get(idx, 0.0) + 4.0

        ranked_raw = sorted(
            ((sc, matched_terms.get(idx, ()), self.docs[idx]) for idx, sc in scores.items() if sc > 0),
            key=lambda x: x[0],
            reverse=True,
        )[:top_k]
        s3_ms = (time.perf_counter() - t2) * 1000.0

        # Stage 4: Structured Table Analyzer (if tables attached) or Extractive Answer Composer
        t3 = time.perf_counter()
        answer: Optional[DirectAnswer] = None
        for table in self.tables:
            ta = table.answer(parsed)
            if ta is not None:
                answer = ta
                break
        if answer is None:
            answer = compose_answer(parsed, ranked_raw)
        s4_ms = (time.perf_counter() - t3) * 1000.0

        hits_out = [
            {
                "id": d.get("id", ""),
                "title": d.get("title", ""),
                "category": d.get("category", ""),
                "score": round(sc, 2),
                "matched": sorted(set(m)),
                "text": d.get("text", ""),
            }
            for sc, m, d in ranked_raw
        ]
        total = s1_ms + s2_ms + s3_ms + s4_ms

        return MiniResponse(
            query=q,
            language=lang,
            language_name=lang_name,
            language_conf=round(conf, 4),
            detected_scripts=parsed.detected_scripts,
            resolved_script=parsed.resolved_script,
            skipped_lid_route=is_pure_en,
            concepts=parsed.concepts,
            fuzzy_matches=parsed.fuzzy_matches,
            expanded_query=" ".join(parsed.expanded_terms),
            answer=answer,
            hits=hits_out,
            timings_ms={
                "lid": round(s1_ms, 3),
                "nlp": round(s2_ms, 3),
                "bm25": round(s3_ms, 3),
                "answer": round(s4_ms, 3),
            },
            total_latency_ms=round(total, 3),
        )
