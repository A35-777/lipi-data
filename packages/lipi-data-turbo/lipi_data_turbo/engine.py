"""
lipi-data-turbo (Gen 4 Flagship, v4.0.0) — Orchestrator Engine.
Combines:
  • lipi-lid neural language & code-mix routing
  • Messy-query & messy-document normalization (`lipi-data` Gen 4)
  • Multi-script & South Indian agglutinative concepts (`lipi-data-mini` Gen 4)
  • 3-Signal Hybrid Retrieval (BM25 + NumPy Subword LSA/SVD + optional E5 Neural) with RRF Fusion
  • Multi-Hop Query Decomposer & Reasoning Planner (compound, dossier, timeline, net cashflow)
  • Cross-Document Entity Knowledge Graph (360° Entity Dossiers & Timeline)
  • Multi-Table Relational CSV Auto-JOIN Engine
  • Exact-Span Answer Verifier & Cross-Document Numeric Conflict Detector
  • LRU Query Cache + Batch API + Full Per-Stage Telemetry
"""

from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lipi_data.composer import RichAnswer, compose_rich_answer
from lipi_data.ingestion import IndexCache, SUPPORTED_EXTS, clean_messy_text, load_file
from lipi_data.phonetic import FastPhoneticIndex, normalize_messy_query
from lipi_data.script_bridge import ScriptBridge
from lipi_data_mini.analyzer import MONEY_RE
from lipi_data_mini.engine import normalize_document
from lipi_data_mini.nlp import ConceptNLP, tokenize

from .doc_intelligence import DocumentReport, analyze_document, extract_embedded_tables
from .executive_formatter import ExecutiveOutput, build_executive_output
from .flagship_nlp import ConversationMemory, SemanticSignals, extract_semantic_signals
from .hybrid import HybridRetriever
from .joins import MultiTableEngine
from .knowledge import EntityDossier, KnowledgeGraph
from .planner import QueryPlan, plan_query
from .verifier import ConflictAlert, VerificationReport, verify_answer


def _parse_money(raw: str) -> Optional[float]:
    s = re.sub(r"[₹$,\s]|Rs\.?|INR|USD|EUR|€", "", raw, flags=re.IGNORECASE).strip()
    try:
        return float(s)
    except ValueError:
        return None


@dataclass
class TurboResponse:
    query: str
    plan_mode: str
    language: str
    language_name: str
    language_conf: float
    detected_scripts: List[str]
    resolved_script: str
    active_retrievers: List[str]
    cache_hit: bool
    answer: RichAnswer
    verification: VerificationReport
    executive: Optional[ExecutiveOutput] = None
    semantic_signals: Optional[SemanticSignals] = None
    sub_answers: List[Dict[str, Any]] = field(default_factory=list)
    dossier: Optional[EntityDossier] = None
    timeline: List[Dict[str, Any]] = field(default_factory=list)
    hits: List[Dict[str, Any]] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0

    def render_executive(self) -> str:
        return self.executive.render() if self.executive is not None else self.answer.headline

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LipiDataTurbo:
    """Flagship Gen 4 offline cross-language retrieval, reasoning & analytics engine."""

    def __init__(
        self,
        docs: Optional[List[Dict[str, Any]]] = None,
        use_lid: bool = True,
        use_cache: bool = False,
        enable_neural: bool = False,
        lru_size: int = 128,
        lsa_dim: int = 48,
    ) -> None:
        self.nlp = ConceptNLP()
        self.phonetic_index = FastPhoneticIndex(self.nlp.ascii_aliases)
        self.bridge = ScriptBridge()
        self.file_cache = IndexCache() if use_cache else None
        self.hybrid = HybridRetriever(lsa_dim=lsa_dim, enable_neural=enable_neural)
        self.graph = KnowledgeGraph()
        self.tables = MultiTableEngine()
        self.memory = ConversationMemory()
        self.doc_reports: Dict[str, DocumentReport] = {}

        self.use_lid = use_lid
        self._detector = None
        self.lru_size = lru_size
        self._lru: OrderedDict[Tuple[str, str, int], TurboResponse] = OrderedDict()
        self.docs: List[Dict[str, Any]] = []
        self._vocab_phonetic = FastPhoneticIndex([])
        self._fabric = None
        self._investigator = None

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
                            "date": d.get("date", ""),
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

    def index_documents(self, docs: List[Dict[str, Any]]) -> None:
        self._fabric = None
        cleaned: List[Dict[str, Any]] = []
        self.doc_reports = {}
        for idx, raw_doc in enumerate(docs):
            d = normalize_document(raw_doc, idx=idx)
            raw_txt = str(d.get("text", ""))
            raw_title = str(d.get("title", f"Doc {idx+1}"))
            doc_id = str(d.get("id", f"DOC-{idx+1}"))
            # Analyze raw structure BEFORE flattening line breaks
            rep = analyze_document(doc_id, raw_title, raw_txt)
            self.doc_reports[doc_id] = rep
            # Auto-register any embedded pipe tables found inside PDF/TXT docs!
            for t_idx, csv_str in enumerate(rep.embedded_tables_csv):
                self.tables.add_table(csv_str, name=f"{doc_id}:table{t_idx+1}")
            d["title"] = clean_messy_text(raw_title)
            d["text"] = clean_messy_text(raw_txt)
            d["doc_type"] = rep.doc_type
            cleaned.append(d)
        self.docs = cleaned
        self.hybrid.fit(self.docs)
        self.graph.build(self.docs)
        self._vocab_phonetic = FastPhoneticIndex(
            (v, v) for v in self.hybrid.vocab if v.isascii() and len(v) >= 4
        )
        self._lru.clear()

    def analyze_text(self, title: str, raw_text: str, doc_id: str = "CUSTOM") -> DocumentReport:
        """Run full Document Intelligence report on any raw document string."""
        return analyze_document(doc_id, title, raw_text)

    def analyze_document(self, doc_id: str) -> Optional[DocumentReport]:
        """Return precomputed Document Intelligence report for an indexed document."""
        return self.doc_reports.get(doc_id)

    def risk_report(self) -> List[Dict[str, str]]:
        """Collect all detected risks, overdue items, low-stock alerts & warnings across every doc."""
        alerts: List[Dict[str, str]] = []
        for doc_id, rep in self.doc_reports.items():
            for r in rep.risks_and_alerts:
                alerts.append({"doc_id": doc_id, "type": rep.doc_type, "alert": r})
        return alerts

    def reset_conversation(self) -> None:
        self.memory.reset()

    def ask(self, query: str, script: str = "auto", top_k: int = 5) -> TurboResponse:
        """Multi-turn conversational query using coreference memory."""
        return self.search(query, script=script, top_k=top_k, use_memory=True)

    @property
    def fabric(self):
        """Lazily build the Gen 4.1 Knowledge Fabric over indexed documents & tables."""
        if self._fabric is None:
            from lipi_data_mini.fabric import KnowledgeFabric
            kf = KnowledgeFabric()
            kf.build(self.docs)
            for tname in self.tables.tables:
                kf.register_table(tname, "")
            self._fabric = kf
        return self._fabric

    def investigate(self, query: str, script: str = "auto"):
        """Execute the bounded Gen 4.1 Adaptive Investigation Loop with full trace."""
        if self._investigator is None:
            from .investigator import Investigator
            self._investigator = Investigator(self)
        return self._investigator.investigate(query, script=script)

    def clear_cache(self) -> None:
        """Clear any persisted SHA-256 index cache from disk."""
        if self.file_cache is not None:
            self.file_cache.clear_cache()
        else:
            IndexCache().clear_cache()

    def add_table(self, csv_text: str, name: str) -> None:
        self.tables.add_table(csv_text, name=name)
        self._lru.clear()

    def add_file(self, path: str | Path) -> Dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        if self.file_cache is not None:
            chunks, raw_csv, from_cache = self.file_cache.get_or_load(p)
        else:
            chunks, raw_csv = load_file(p)
            from_cache = False
        if raw_csv is not None:
            self.add_table(raw_csv, name=p.name)
        kept = [d for d in self.docs if d.get("file") != p.name]
        self.index_documents(kept + chunks)
        return {"file": p.name, "chunks": len(chunks), "cached": from_cache, "is_table": raw_csv is not None}

    def add_folder(self, folder: str | Path) -> List[Dict[str, Any]]:
        root = Path(folder)
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {root}")
        out = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                out.append(self.add_file(p))
        return out

    def dossier(self, entity: str) -> EntityDossier:
        return self.graph.dossier(entity)

    def timeline(self, limit: int = 12) -> List[Dict[str, Any]]:
        return self.graph.timeline(limit=limit)

    def _run_single_hop(
        self,
        q_norm: str,
        script: str,
        top_k: int,
        signals: Optional[SemanticSignals] = None,
    ) -> Tuple[RichAnswer, VerificationReport, List[Tuple[float, List[str], Dict[str, Any]]], List[str], Any]:
        parsed = self.nlp.parse(q_norm, script=script)
        extra_terms: List[str] = []

        # Inject zero-overlap paraphrase concepts & terms from Flagship NLP
        if signals is not None:
            # Paraphrase intent overrides noisy single-word alias (e.g. 'paise kahan uda' -> expenses, not receivables)
            if "expenses" in signals.paraphrase_concepts and "receivables" not in signals.paraphrase_concepts:
                parsed.concepts = [c for c in parsed.concepts if c != "receivables"]
                parsed.expanded_terms = [t for t in parsed.expanded_terms if t not in ("receivables", "outstanding", "unpaid", "overdue", "payment", "payments")]
            for pc in signals.paraphrase_concepts:
                if pc not in parsed.concepts:
                    parsed.concepts.append(pc)
            for pt in signals.paraphrase_terms:
                if pt not in parsed.expanded_terms and pt not in self.nlp.stopwords:
                    parsed.expanded_terms.append(pt)
                    extra_terms.append(pt)
            for cc in signals.used_context_concepts:
                if cc not in parsed.concepts:
                    parsed.concepts.append(cc)
            if signals.used_context_entity:
                for et in tokenize(signals.used_context_entity):
                    if et not in parsed.entity_hints:
                        parsed.entity_hints.append(et)
                    if et not in parsed.expanded_terms:
                        parsed.expanded_terms.append(et)
                        extra_terms.append(et)

        # Precise intent override for duration questions ("kitne din", "how many days")
        q_low = q_norm.lower()
        if any(p in q_low for p in ("kitne din", "kitna din", "how many days", "days overdue")):
            parsed.intent = "quantity"
            for tok in ("days", "day"):
                if tok not in parsed.raw_nouns:
                    parsed.raw_nouns.append(tok)
                if tok not in parsed.expanded_terms:
                    parsed.expanded_terms.append(tok)
                    extra_terms.append(tok)

        # When asking about risks/low stock ("running low on shelf"), prioritize alert lines over document totals
        if "status_alert" in parsed.concepts and any(w in q_low for w in ("low", "reorder", "alert", "running low", "khatam")):
            for tok in ("below", "reorder", "threshold", "low"):
                if tok not in parsed.raw_nouns:
                    parsed.raw_nouns.append(tok)
                if tok not in parsed.expanded_terms:
                    parsed.expanded_terms.append(tok)
                    extra_terms.append(tok)

        for tok in list(parsed.entity_hints):
            if not tok.isascii() or len(tok) < 3 or tok in self.nlp.stopwords:
                continue
            if tok in self.hybrid.vocab:
                continue
            pm = self.phonetic_index.lookup(tok, min_dice=0.60)
            if pm is not None:
                _alias, cid, _sc = pm
                if cid not in parsed.concepts:
                    parsed.concepts.append(cid)
                    for eng in self.nlp.concepts[cid].get("english", []):
                        for et in tokenize(eng):
                            if et not in parsed.expanded_terms and et not in self.nlp.stopwords:
                                parsed.expanded_terms.append(et)
                                extra_terms.append(et)

        cset = set(parsed.concepts)
        if parsed.intent == "fact" and (cset & {"receivables", "expenses", "salary", "profit_sales", "tax_gst", "neg_missing"}):
            parsed.intent = "money"
        elif parsed.intent == "fact" and "quantity" in cset:
            parsed.intent = "quantity"
        # Ensure duration queries always stay "quantity" (so 'kitne din' returns '42 days', not '₹2,45,000')
        if any(p in q_low for p in ("kitne din", "kitna din", "how many days", "days overdue")):
            parsed.intent = "quantity"
        # Ensure low-stock/reorder alert queries prefer unit counts over header totals
        if "status_alert" in cset and "inventory" in cset and any(w in q_low for w in ("low", "reorder", "running low", "khatam")):
            parsed.intent = "quantity"
            for tok in ("bags", "below", "reorder"):
                if tok not in parsed.raw_nouns:
                    parsed.raw_nouns.append(tok)

        if parsed.entity_hints:
            fixed: List[str] = []
            for eh in parsed.entity_hints:
                fixed.append(eh)
                if eh not in self.hybrid.vocab and eh.isascii() and len(eh) >= 4:
                    ef = self._vocab_phonetic.lookup(eh, min_dice=0.72)
                    if ef is not None:
                        mv = ef[0]
                        if mv not in extra_terms:
                            extra_terms.append(mv)
                            parsed.expanded_terms.append(mv)
                            fixed.append(mv)
            parsed.entity_hints = fixed

        all_terms = list(dict.fromkeys(parsed.expanded_terms + extra_terms))
        ranked, retrievers = self.hybrid.search(
            terms=all_terms,
            raw_query=q_norm,
            concepts=parsed.concepts,
            time_filter=parsed.time_filter,
            top_k=max(top_k, 6),
        )

        # Multi-table Auto-JOIN analytics first if applicable
        tr = self.tables.answer(parsed)
        if tr is not None:
            ans = RichAnswer(
                found=tr.found,
                headline=tr.headline,
                explanation=tr.explanation,
                intent=tr.intent,
                confidence="VERIFIED" if tr.found else "ABSTAIN",
                score=100.0 if tr.found else 0.0,
                source_id=tr.source,
                source_title=f"Relational Table ({tr.operation})",
                rows=tr.rows,
                operation=tr.operation,
                verification_status=tr.verification_status,
            )
            ver = verify_answer(ans.headline, tr.found, ans.score, ranked, tr.intent, is_computed=tr.found)
            return ans, ver, ranked[:top_k], retrievers + ["relational_join"], parsed

        ans = compose_rich_answer(parsed, ranked)
        is_comp = ans.operation in ("COMPARE",)
        ver = verify_answer(ans.headline, ans.found, ans.score, ranked, ans.intent, is_computed=is_comp)
        if ver.conflicts:
            ans.confidence = "CONFLICT"
        elif ver.label == "VERIFIED" and ans.found:
            ans.confidence = "VERIFIED"
        return ans, ver, ranked[:top_k], retrievers, parsed

    def _synthesize_net_cash(self) -> Tuple[RichAnswer, VerificationReport, List[Tuple[float, List[str], Dict[str, Any]]]]:
        """Multi-hop financial formula: Net Cash = Payments Collected - Latest Expenses (abstains on conflicting/ambiguous records)."""
        collected_curr: List[Tuple[float, str, Dict[str, Any]]] = []
        collected_any: List[Tuple[float, str, Dict[str, Any]]] = []
        expenses_curr: List[Tuple[float, str, Dict[str, Any]]] = []
        expenses_any: List[Tuple[float, str, Dict[str, Any]]] = []
        for doc in self.docs:
            tl = doc.get("title", "").lower()
            m = MONEY_RE.search(doc.get("text", ""))
            if not m:
                continue
            val = _parse_money(m.group(0))
            if val is None:
                continue
            if "payments received" in tl or "collected" in doc.get("text", "").lower():
                if doc.get("time_bucket") == "current_month":
                    collected_curr.append((val, m.group(0), doc))
                collected_any.append((val, m.group(0), doc))
            if doc.get("category") in ("expenses", "purchases_expenses"):
                if doc.get("time_bucket") == "current_month":
                    expenses_curr.append((val, m.group(0), doc))
                expenses_any.append((val, m.group(0), doc))

        col_pool = collected_curr or collected_any
        exp_pool = expenses_curr or expenses_any
        if not col_pool or not exp_pool:
            ans = RichAnswer(
                found=False, headline="Insufficient data",
                explanation="Need both a collected payments record and an expenses record.",
                intent="net_cash", confidence="ABSTAIN", score=0.0, operation="MULTI_HOP",
            )
            return ans, VerificationReport(True, 0.0, "ABSTAIN"), []
        if len({round(v, 2) for v, _, _ in col_pool}) >= 2:
            conflict_desc = " vs ".join(f"{d.get('id')}={r}" for _, r, d in col_pool)
            ans = RichAnswer(
                found=False, headline="Ambiguous collection records",
                explanation=f"Multiple distinct collection records found ({conflict_desc}); abstaining from net cash arithmetic.",
                intent="net_cash", confidence="CONFLICT", score=0.0, operation="MULTI_HOP_CONFLICT",
            )
            return ans, VerificationReport(True, 0.0, "CONFLICT"), []
        if len({round(v, 2) for v, _, _ in exp_pool}) >= 2:
            conflict_desc = " vs ".join(f"{d.get('id')}={r}" for _, r, d in exp_pool)
            ans = RichAnswer(
                found=False, headline="Ambiguous expense records",
                explanation=f"Conflicting expense records found ({conflict_desc}); abstaining from net cash arithmetic.",
                intent="net_cash", confidence="CONFLICT", score=0.0, operation="MULTI_HOP_CONFLICT",
            )
            return ans, VerificationReport(True, 0.0, "CONFLICT"), []

        collected = (col_pool[0][0], col_pool[0][1])
        collected_doc = col_pool[0][2]

        exp_val, exp_raw, expenses_doc = exp_pool[0]
        net = collected[0] - exp_val
        sign = "+" if net >= 0 else "-"
        headline = f"{sign}₹{abs(net):,.0f}"
        rows = [
            {"Component": f"Collected ({collected_doc['id']})", "Amount": collected[1]},
            {"Component": f"Expenses ({expenses_doc['id']})", "Amount": f"-{exp_raw}"},
            {"Component": "Net Cash Position", "Amount": headline},
        ]
        ans = RichAnswer(
            found=True,
            headline=headline,
            explanation=f"Net cash position = Collected ({collected[1]}) − Expenses ({exp_raw}) = {headline}.",
            intent="net_cash",
            confidence="VERIFIED",
            score=95.0,
            source_id=f"{collected_doc['id']} + {expenses_doc['id']}",
            source_title="Multi-hop cross-document synthesis",
            key_figures=[collected[1], exp_raw, headline],
            rows=rows,
            operation="MULTI_HOP_SYNTH",
        )
        hits = [(95.0, ["collected"], collected_doc), (90.0, ["expenses"], expenses_doc)]
        ver = VerificationReport(True, 0.96, "VERIFIED")
        return ans, ver, hits

    def search(self, query: str, script: str = "auto", top_k: int = 5, use_memory: bool = False) -> TurboResponse:
        q_raw = (query or "").strip()
        if not q_raw:
            empty_ans = RichAnswer(
                found=False,
                headline="No reliable answer found",
                explanation="Query was empty.",
                intent="fact",
                confidence="ABSTAIN",
                score=0.0,
            )
            empty_ver = VerificationReport(True, 0.0, "ABSTAIN", [])
            return TurboResponse(
                query="",
                plan_mode="single",
                language="unknown",
                language_name="Unknown",
                language_conf=0.0,
                detected_scripts=["latin"],
                resolved_script=script if script != "auto" else "romanized",
                active_retrievers=[],
                cache_hit=False,
                answer=empty_ans,
                verification=empty_ver,
                executive=build_executive_output(
                    headline=empty_ans.headline,
                    explanation=empty_ans.explanation,
                    verify_label="ABSTAIN",
                    calibrated_conf=0.0,
                    grounded=True,
                    source_id="",
                    source_title="",
                    conflicts=[],
                    table_text="",
                    intent="fact",
                ),
                total_latency_ms=0.0,
            )
        cache_key = (q_raw.lower(), script.lower(), top_k)
        if not use_memory and cache_key in self._lru:
            t0 = time.perf_counter()
            cached = self._lru.pop(cache_key)
            self._lru[cache_key] = cached
            ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return replace(cached, cache_hit=True, total_latency_ms=ms)

        # Stage 0: Flagship NLP semantic signals (paraphrase bridge, negation, follow-up coreference)
        known_ents = list(self.graph.canonical_names.values())
        signals = extract_semantic_signals(
            q_raw,
            memory=self.memory if use_memory else None,
            known_entities=known_ents,
        )
        effective_q = signals.rewritten_query or q_raw

        # Stage 1: lipi-lid + query plan
        t0 = time.perf_counter()
        q_norm = normalize_messy_query(effective_q) or effective_q
        if self.use_lid:
            self.load_detector()
            det = self._detector.detect(q_norm)
            lang, lang_name, conf = det.language, det.language_name, float(det.confidence)
        else:
            lang, lang_name, conf = "auto", "Auto", 1.0
        s1_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        plan: QueryPlan = plan_query(q_raw)
        s_plan_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        sub_answers: List[Dict[str, Any]] = []
        dossier_obj: Optional[EntityDossier] = None
        timeline_rows: List[Dict[str, Any]] = []
        retrievers: List[str] = ["bm25", "lsa_dense"]
        ranked: List[Tuple[float, List[str], Dict[str, Any]]] = []
        parsed_scripts = self.nlp.parse(q_norm, script=script)

        if plan.mode == "dossier" and plan.target_entity:
            dossier_obj = self.graph.dossier(plan.target_entity)
            retrievers = ["knowledge_graph"]
            rows = [
                {"Doc": f["doc_id"], "Fact": f["fact"][:72]}
                for f in dossier_obj.facts[:8]
            ]
            ans = RichAnswer(
                found=dossier_obj.found,
                headline=f"{dossier_obj.entity}: {dossier_obj.fact_count} fact(s) in {dossier_obj.doc_count} doc(s)" if dossier_obj.found else "Entity not found",
                explanation=dossier_obj.summary(),
                intent="dossier",
                confidence="VERIFIED" if dossier_obj.found else "ABSTAIN",
                score=100.0 if dossier_obj.found else 0.0,
                source_id="GRAPH",
                source_title=f"Knowledge Graph ({dossier_obj.doc_count} linked docs)",
                key_figures=dossier_obj.money_values[:3] + dossier_obj.quantities[:3],
                rows=rows,
                operation="ENTITY_DOSSIER",
            )
            ver = VerificationReport(True, 0.97 if dossier_obj.found else 0.0, "VERIFIED" if dossier_obj.found else "ABSTAIN")

        elif plan.mode == "timeline":
            timeline_rows = self.graph.timeline(limit=12)
            retrievers = ["knowledge_graph"]
            rows = [{"Date": e["date"], "Doc": e["doc_id"], "Event": e["title"][:44]} for e in timeline_rows[:10]]
            ans = RichAnswer(
                found=bool(timeline_rows),
                headline=f"{len(timeline_rows)} dated event(s)",
                explanation=f"Chronological timeline spanning {timeline_rows[0]['date']} to {timeline_rows[-1]['date']}." if timeline_rows else "No dated events indexed.",
                intent="timeline",
                confidence="VERIFIED" if timeline_rows else "ABSTAIN",
                score=100.0 if timeline_rows else 0.0,
                source_id="TIMELINE",
                source_title="Cross-document event timeline",
                rows=rows,
                operation="TIMELINE",
            )
            ver = VerificationReport(True, 0.98 if timeline_rows else 0.0, "VERIFIED" if timeline_rows else "ABSTAIN")

        elif plan.mode == "net_cash":
            ans, ver, ranked = self._synthesize_net_cash()
            retrievers = ["multi_hop_planner"]

        elif plan.mode == "compound":
            parts_headlines = []
            parts_exp = []
            all_rows = []
            for sq in plan.sub_queries:
                sq_norm = normalize_messy_query(sq) or sq
                sa, sv, sr, ret, _ = self._run_single_hop(sq_norm, script=script, top_k=2)
                sub_answers.append({"query": sq, "answer": sa.headline, "detail": sa.explanation, "confidence": sv.label, "source": sa.source_id})
                parts_headlines.append(sa.headline)
                parts_exp.append(f"[{sq}] → {sa.headline} ({sa.source_id})")
                all_rows.append({"Sub-Query": sq[:34], "Answer": sa.headline, "Source": sa.source_id})
                ranked.extend(sr[:1])
                retrievers = list(dict.fromkeys(retrievers + ret))
            any_found = any(s["confidence"] != "ABSTAIN" for s in sub_answers)
            all_verified = all(s["confidence"] == "VERIFIED" for s in sub_answers)
            v_label = "VERIFIED" if all_verified else ("MEDIUM" if any_found else "ABSTAIN")
            v_conf = 0.94 if all_verified else (0.62 if any_found else 0.0)
            ans = RichAnswer(
                found=any_found,
                headline="  |  ".join(parts_headlines),
                explanation=" ; ".join(parts_exp),
                intent="compound",
                confidence=v_label,
                score=92.0 if any_found else 0.0,
                source_id="MULTI",
                source_title=f"Compound query ({len(sub_answers)} hops)",
                rows=all_rows,
                operation="COMPOUND_MULTI_HOP",
            )
            ver = VerificationReport(any_found, v_conf, v_label)

        else:
            ans, ver, ranked, retrievers, parsed_scripts = self._run_single_hop(
                q_norm, script=script, top_k=top_k, signals=signals
            )
            if signals.paraphrase_concepts and "paraphrase_bridge" not in retrievers:
                retrievers = ["paraphrase_bridge"] + retrievers

        # Update conversation memory when in multi-turn ask() mode
        active_ent = next(
            (ent for ent in known_ents if len(ent) >= 3 and ent.lower() in q_raw.lower()),
            signals.used_context_entity,
        )
        if use_memory:
            self.memory.update(
                entity=active_ent,
                concepts=list(dict.fromkeys(parsed_scripts.concepts + signals.paraphrase_concepts)),
                intent=ans.intent,
                doc_id=ans.source_id if ans.found else None,
            )

        # Build Executive Output card
        exec_out = build_executive_output(
            headline=ans.headline,
            explanation=ans.explanation,
            verify_label=ver.label,
            calibrated_conf=ver.calibrated_confidence,
            grounded=ver.grounded,
            source_id=ans.source_id,
            source_title=ans.source_title,
            conflicts=[c.message for c in ver.conflicts],
            table_text=ans.format_table() if ans.rows else "",
            intent=ans.intent,
            entity=active_ent,
            has_negation=signals.has_negation,
            used_context_entity=signals.used_context_entity,
        )

        s_exec_ms = (time.perf_counter() - t2) * 1000.0
        total = s1_ms + s_plan_ms + s_exec_ms

        resp = TurboResponse(
            query=q_raw,
            plan_mode=plan.mode,
            language=lang,
            language_name=lang_name,
            language_conf=round(conf, 4),
            detected_scripts=parsed_scripts.detected_scripts,
            resolved_script=parsed_scripts.resolved_script,
            active_retrievers=retrievers,
            cache_hit=False,
            answer=ans,
            verification=ver,
            executive=exec_out,
            semantic_signals=signals,
            sub_answers=sub_answers,
            dossier=dossier_obj,
            timeline=timeline_rows,
            hits=[
                {"id": d.get("id", ""), "title": d.get("title", ""), "score": round(sc, 2), "matched": sorted(set(m)), "text": d.get("text", "")}
                for sc, m, d in ranked
            ],
            timings_ms={
                "lid": round(s1_ms, 3),
                "plan": round(s_plan_ms, 3),
                "exec": round(s_exec_ms, 3),
            },
            total_latency_ms=round(total, 3),
        )
        if not use_memory:
            self._lru[cache_key] = resp
            if len(self._lru) > self.lru_size:
                self._lru.popitem(last=False)
        return resp

    def search_batch(self, queries: List[str], script: str = "auto") -> List[TurboResponse]:
        return [self.search(q, script=script) for q in queries]
