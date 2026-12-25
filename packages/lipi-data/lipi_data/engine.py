"""
lipi-data (Gen 4, v4.0.0) — Advanced Offline Cross-Language Retrieval & Analytics Engine.

Pipeline:
  Stage 1: lipi-lid neural language & code-mix routing (~1.5 ms)
  Stage 2: Multi-script concept NLP + phonetic folding + char 3-gram recovery
  Stage 3: Variable script bridge + confidence-gated selective Argos Translate fallback
  Stage 4: Inverted BM25 + char-similarity fusion
  Stage 5: SQL-like CSV/table analytics (WHERE/GROUP BY/COUNT/SUM/MAX/MIN/AVG)
           OR Rich Structured Answer Composer (scalar, compare % delta, list mini-table)
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lipi_data_mini.engine import normalize_document
from lipi_data_mini.nlp import ConceptNLP, ParsedQuery, strip_agglutinative_suffix, tokenize

from .analytics import AdvancedTableAnalyzer, TableResult
from .composer import RichAnswer, compose_rich_answer
from .ingestion import IndexCache, SUPPORTED_EXTS, clean_messy_text, load_file
from .phonetic import (
    FastPhoneticIndex,
    char_ngrams,
    dice_similarity,
    normalize_messy_query,
)
from .script_bridge import ScriptBridge


@dataclass
class LipiDataResponse:
    query: str
    language: str
    language_name: str
    language_conf: float
    detected_scripts: List[str]
    resolved_script: str
    converted_query: str
    concepts: List[str]
    phonetic_matches: List[Tuple[str, str, float]]
    used_neural_fallback: bool
    expanded_query: str
    answer: RichAnswer
    hits: List[Dict[str, Any]] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LipiData:
    """Gen 4 advanced offline cross-language retrieval, analytics & QA engine."""

    def __init__(
        self,
        docs: Optional[List[Dict[str, Any]]] = None,
        use_lid: bool = True,
        use_cache: bool = False,
    ) -> None:
        self.nlp = ConceptNLP()
        self.phonetic_index = FastPhoneticIndex(self.nlp.ascii_aliases)
        self.bridge = ScriptBridge()
        self.cache = IndexCache() if use_cache else None
        self.use_lid = use_lid
        self._detector = None
        self._argos: Any = None
        self._argos_probed = False

        self.docs: List[Dict[str, Any]] = []
        self.tables: List[AdvancedTableAnalyzer] = []
        self._fabric = None

        # Precomputed inverted BM25 + char 3-gram + fast metadata arrays
        self._doc_lens: List[int] = []
        self._avgdl: float = 1.0
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._title_postings: Dict[str, Set[int]] = defaultdict(set)
        self._title_ngrams: List[set] = []
        self._doc_cats: List[str] = []
        self._doc_tbs: List[str] = []
        self._doc_outstanding: List[bool] = []
        self._vocab: set = set()

        if docs is not None:
            self.index_documents(docs)
        else:
            default_docs = Path(__file__).resolve().parent / "data" / "sample_docs.json"
            if default_docs.exists():
                raw = json.loads(default_docs.read_text(encoding="utf-8"))
                self.index_documents(
                    [
                        {
                            "id": d["id"],
                            "title": d["title"],
                            "category": d.get("category", ""),
                            "time_bucket": d.get("time_bucket", ""),
                            "text": f"{d['summary']} {d['details']}",
                        }
                        for d in raw
                    ]
                )

    def load_detector(self) -> None:
        if self.use_lid and self._detector is None:
            from lipi import Lipi

            self._detector = Lipi.load()

    def _get_argos(self) -> Any:
        if not self._argos_probed:
            self._argos_probed = True
            try:
                import argostranslate.translate as at  # type: ignore

                self._argos = at
            except Exception:
                self._argos = None
        return self._argos

    def index_documents(self, docs: List[Dict[str, Any]]) -> None:
        self._fabric = None
        self.docs = []
        self._doc_lens = []
        self._postings = defaultdict(list)
        self._title_postings = defaultdict(set)
        self._title_ngrams = []
        self._doc_cats = []
        self._doc_tbs = []
        self._doc_outstanding = []

        for idx, raw_doc in enumerate(docs):
            doc = normalize_document(raw_doc, idx=idx)
            title = clean_messy_text(str(doc.get("title", "")))
            text = clean_messy_text(str(doc.get("text", "")))
            doc["title"] = title
            doc["text"] = text
            self.docs.append(doc)

            self._title_ngrams.append(char_ngrams(title, 3))
            self._doc_cats.append(str(doc.get("category", "")).lower())
            self._doc_tbs.append(str(doc.get("time_bucket", "")).lower())
            self._doc_outstanding.append("outstanding" in title.lower())

            for t in set(tokenize(title)):
                self._title_postings[t].add(idx)

            body_toks = tokenize(f"{title} {text}")
            stemmed = [
                strip_agglutinative_suffix(t)
                for t in body_toks
                if strip_agglutinative_suffix(t) != t
            ]
            self._doc_lens.append(max(1, len(body_toks)))
            for term, freq in Counter(body_toks + stemmed).items():
                self._postings[term].append((idx, freq))

        self._vocab = set(self._postings.keys())
        self._vocab_phonetic = FastPhoneticIndex(
            (v, v) for v in self._vocab if v.isascii() and len(v) >= 4
        )
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

    @property
    def fabric(self):
        """Lazily build the Gen 4.1 Knowledge Fabric over indexed documents & tables."""
        if self._fabric is None:
            from lipi_data_mini.fabric import KnowledgeFabric
            kf = KnowledgeFabric()
            kf.build(self.docs)
            for t in self.tables:
                kf.register_table(t.name, "")
            self._fabric = kf
        return self._fabric

    def investigate(self, query: str, script: str = "auto"):
        """Run Gen 4.1 structured QueryIR reasoning over Knowledge Fabric."""
        from lipi_data_mini.fabric import compile_query_ir
        from .reasoners import (
            reason_contradictions,
            reason_entity_facts,
            reason_gaps,
            reason_math_over_facts,
            reason_summary,
            reason_timeline,
        )
        ir = compile_query_ir(query, nlp=self.nlp, script=script)
        if ir.goal == "contradiction":
            return reason_contradictions(self.fabric, ir)
        if ir.goal == "missing_info":
            return reason_gaps(self.fabric, ir)
        if ir.goal == "timeline":
            return reason_timeline(self.fabric, ir)
        if ir.goal == "summarize":
            return reason_summary(self.fabric, ir)
        if ir.goal == "dossier" and ir.required_entities:
            ans = reason_entity_facts(self.fabric, ir, ir.required_entities[0])
            if ans is not None:
                return ans
        if ir.aggregation in ("sum", "avg", "min", "max", "count") and not self.tables:
            ans = reason_math_over_facts(self.fabric, ir)
            if ans is not None:
                return ans
        res = self.search(query, script=script)
        from lipi_data_mini.fabric import EvidenceRef, FabricAnswer
        ev = [
            EvidenceRef(doc_id=str(h.get("id", "")), doc_title=str(h.get("title", "")), span_text=str(h.get("text", "")))
            for h in res.hits[:4]
        ]
        return FabricAnswer(
            found=res.answer.found,
            headline=res.answer.headline,
            explanation=res.answer.explanation,
            verification_label=res.answer.verification_status,
            confidence=0.9 if res.answer.confidence == "HIGH" else (0.0 if not res.answer.found else 0.65),
            query_ir=ir,
            evidence=ev,
            rows=res.answer.rows,
            computation=res.answer.operation,
            closest_passage=getattr(res.answer, "closest_passage", ""),
        )

    def clear_cache(self) -> None:
        """Clear any persisted SHA-256 index cache from disk."""
        if self.cache is not None:
            self.cache.clear_cache()
        else:
            IndexCache().clear_cache()

    def add_table(self, csv_text: str, name: str = "table.csv") -> AdvancedTableAnalyzer:
        ta = AdvancedTableAnalyzer(csv_text, name=name)
        self.tables.append(ta)
        return ta

    def add_file(self, path: str | Path) -> Dict[str, Any]:
        """Ingest a PDF, CSV, TXT, MD, or JSON file (cached by SHA-256, replaces prior copy of same file)."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        if self.cache is not None:
            chunks, raw_csv, from_cache = self.cache.get_or_load(p)
        else:
            chunks, raw_csv = load_file(p)
            from_cache = False
        if raw_csv is not None:
            self.tables = [t for t in self.tables if t.name != p.name]
            self.add_table(raw_csv, name=p.name)
        kept = [d for d in self.docs if d.get("file") != p.name]
        self.index_documents(kept + chunks)
        return {"file": p.name, "chunks": len(chunks), "cached": from_cache, "is_table": raw_csv is not None}

    def add_folder(self, folder: str | Path) -> List[Dict[str, Any]]:
        """Ingest every supported document inside a folder."""
        root = Path(folder)
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {root}")
        added: List[Dict[str, Any]] = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                added.append(self.add_file(p))
        return added

    def _run_bm25_and_fusion(
        self,
        parsed: ParsedQuery,
        extra_terms: List[str],
        top_k: int,
    ) -> List[Tuple[float, List[str], Dict[str, Any]]]:
        all_terms = list(dict.fromkeys(parsed.expanded_terms + extra_terms))
        n_docs = max(1, len(self.docs))
        k1, b = 1.5, 0.75
        scores: Dict[int, float] = defaultdict(float)
        matched: Dict[int, List[str]] = defaultdict(list)

        for term in all_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            title_hits = self._title_postings.get(term)
            for idx, freq in postings:
                dl = self._doc_lens[idx]
                tf_part = (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / self._avgdl)))
                scores[idx] += idf * (tf_part + (1.4 if title_hits and idx in title_hits else 0.0))
                matched[idx].append(term)

        # Fast char 3-gram title boost + precomputed category/time boosts (only boost when lexical hit exists)
        q_ngrams = char_ngrams(" ".join(all_terms), 3)
        cset = set(parsed.concepts)
        t_filter = parsed.time_filter
        want_neg = "neg_missing" in cset
        for idx in range(len(self.docs)):
            if idx not in scores:
                continue
            cat = self._doc_cats[idx]
            if cat and cat in cset:
                scores[idx] += 4.5
            sim = dice_similarity(q_ngrams, self._title_ngrams[idx])
            if sim >= 0.25:
                scores[idx] += sim * 2.5
            if t_filter and self._doc_tbs[idx] == t_filter:
                scores[idx] += 5.0
            if want_neg and self._doc_outstanding[idx]:
                scores[idx] += 4.0

        return sorted(
            ((sc, matched[idx], self.docs[idx]) for idx, sc in scores.items() if sc > 0),
            key=lambda x: x[0],
            reverse=True,
        )[:top_k]

    def search(
        self,
        query: str,
        script: str = "auto",
        top_k: int = 5,
    ) -> LipiDataResponse:
        q_raw = (query or "").strip()
        if not q_raw:
            return LipiDataResponse(
                query="",
                language="unknown",
                language_name="Unknown",
                language_conf=0.0,
                detected_scripts=["latin"],
                resolved_script=script if script != "auto" else "romanized",
                converted_query="",
                concepts=[],
                phonetic_matches=[],
                used_neural_fallback=False,
                expanded_query="",
                answer=RichAnswer(
                    found=False,
                    headline="No reliable answer found",
                    explanation="Query was empty.",
                    intent="fact",
                    confidence="NOT_FOUND",
                    score=0.0,
                ),
                hits=[],
                timings_ms={"lid": 0.0, "nlp_phonetic": 0.0, "script_bm25": 0.0, "answer": 0.0},
                total_latency_ms=0.0,
            )
        q = normalize_messy_query(q_raw) or q_raw

        # Stage 1: lipi-lid neural routing
        t0 = time.perf_counter()
        if self.use_lid:
            self.load_detector()
            det = self._detector.detect(q)
            lang, lang_name, conf = det.language, det.language_name, float(det.confidence)
        else:
            lang, lang_name, conf = "auto", "Auto", 1.0
        s1_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Multi-script concept NLP + O(1) phonetic & consonant-skeleton recovery
        t1 = time.perf_counter()
        parsed = self.nlp.parse(q, script=script)
        phonetic_hits: List[Tuple[str, str, float]] = []
        extra_terms: List[str] = []

        for tok in list(parsed.entity_hints):
            if not tok.isascii() or len(tok) < 3 or tok in self.nlp.stopwords:
                continue
            # Skip already-exact document vocabulary tokens (keeps entities like 'shree'/'diesel' intact)
            if tok in self._vocab:
                continue
            pm = self.phonetic_index.lookup(tok, min_dice=0.60)
            if pm is not None:
                alias, cid, pscore = pm
                if cid not in parsed.concepts:
                    parsed.concepts.append(cid)
                    phonetic_hits.append((tok, f"{alias}->{cid}", pscore))
                    for eng in self.nlp.concepts[cid].get("english", []):
                        for et in tokenize(eng):
                            if et not in parsed.expanded_terms and et not in self.nlp.stopwords:
                                parsed.expanded_terms.append(et)
                                extra_terms.append(et)
        # Re-evaluate intent if phonetic recovery unlocked a money/compare concept
        cset = set(parsed.concepts)
        if parsed.intent == "fact" and (cset & {"receivables", "expenses", "salary", "profit_sales", "tax_gst", "neg_missing"}):
            parsed.intent = "money"
        elif parsed.intent == "fact" and "quantity" in cset:
            parsed.intent = "quantity"
        # Also resolve fuzzy entity typos against document vocabulary (e.g., 'tradrs' -> 'traders')
        if parsed.entity_hints:
            fixed_entities: List[str] = []
            for eh in parsed.entity_hints:
                fixed_entities.append(eh)
                if eh not in self._vocab and eh.isascii() and len(eh) >= 4:
                    ef = self._vocab_phonetic.lookup(eh, min_dice=0.72)
                    if ef is not None:
                        matched_v = ef[0]
                        if matched_v not in extra_terms:
                            extra_terms.append(matched_v)
                            parsed.expanded_terms.append(matched_v)
                            fixed_entities.append(matched_v)
                            phonetic_hits.append((eh, f"{matched_v}(doc)", ef[2]))
            parsed.entity_hints = fixed_entities
        s2_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 3: Variable script conversion + confidence-gated selective neural fallback
        t2 = time.perf_counter()
        converted = self.bridge.convert(q, target_script=script, lang_code=lang)
        ranked = self._run_bm25_and_fusion(parsed, extra_terms, top_k=top_k)

        used_fallback = False
        top_score = ranked[0][0] if ranked else 0.0
        if (not parsed.concepts or top_score < 2.5) and lang != "en":
            argos = self._get_argos()
            if argos is not None:
                try:
                    native_q = self.bridge.convert(q, target_script="native", lang_code=lang)
                    translated = argos.translate(native_q, lang, "en")
                    t_toks = [t for t in tokenize(translated) if t not in self.nlp.stopwords]
                    if t_toks:
                        used_fallback = True
                        extra_terms.extend(t_toks)
                        ranked = self._run_bm25_and_fusion(parsed, extra_terms, top_k=top_k)
                except Exception:
                    pass
        s3_ms = (time.perf_counter() - t2) * 1000.0

        # Stage 4: SQL-like Table Analytics OR Rich Structured Answer Composer
        t3 = time.perf_counter()
        rich_ans: Optional[RichAnswer] = None
        for table in self.tables:
            tr: Optional[TableResult] = table.answer(parsed)
            if tr is not None:
                rich_ans = RichAnswer(
                    found=tr.found,
                    headline=tr.headline,
                    explanation=tr.explanation,
                    intent=tr.intent,
                    confidence="HIGH" if tr.found else "NOT_FOUND",
                    score=100.0 if tr.found else 0.0,
                    source_id=tr.source,
                    source_title=f"Structured table ({tr.operation})",
                    rows=tr.rows,
                    operation=tr.operation,
                    verification_status=tr.verification_status,
                )
                break
        if rich_ans is None:
            rich_ans = compose_rich_answer(parsed, ranked)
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
            for sc, m, d in ranked
        ]
        total = s1_ms + s2_ms + s3_ms + s4_ms

        return LipiDataResponse(
            query=q,
            language=lang,
            language_name=lang_name,
            language_conf=round(conf, 4),
            detected_scripts=parsed.detected_scripts,
            resolved_script=parsed.resolved_script,
            converted_query=converted,
            concepts=parsed.concepts,
            phonetic_matches=phonetic_hits,
            used_neural_fallback=used_fallback,
            expanded_query=" ".join(dict.fromkeys(parsed.expanded_terms + extra_terms)),
            answer=rich_ans,
            hits=hits_out,
            timings_ms={
                "lid": round(s1_ms, 3),
                "nlp_phonetic": round(s2_ms, 3),
                "script_bm25": round(s3_ms, 3),
                "answer": round(s4_ms, 3),
            },
            total_latency_ms=round(total, 3),
        )
