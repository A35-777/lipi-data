"""
Lipi Data Gen 4.1 — Structured Natural-Language Query IR Compiler.
Compiles English, Hindi, Hinglish, South Indian, and native-script queries
into a typed QueryIR consumed by all reasoning and investigation modules.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from ..nlp import ConceptNLP, ParsedQuery, tokenize
from .schema import QueryIR

_RANGE_RE = re.compile(
    r"\bbetween\s+(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s+and\s+(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_CMP_RE = re.compile(
    r"\b(more\s+than|greater\s+than|above|over|at\s+least|less\s+than|below|under|at\s+most|se\s+zyada|se\s+kam)\s+(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_GROUP_BY_RE = re.compile(r"\b(?:by|per|group\s+by)\s+([a-z0-9_]+)", re.IGNORECASE)
_WISE_RE = re.compile(r"\b([a-z0-9_]+)[\s-]+wise\b", re.IGNORECASE)


def _extract_numeric_predicate(ql: str) -> Optional[Dict[str, Any]]:
    mr = _RANGE_RE.search(ql)
    if mr:
        lo = float(mr.group(1).replace(",", ""))
        hi = float(mr.group(2).replace(",", ""))
        return {"op": "between", "low": min(lo, hi), "high": max(lo, hi)}
    mc = _CMP_RE.search(ql)
    if mc:
        phrase = mc.group(1).lower()
        val = float(mc.group(2).replace(",", ""))
        if phrase in ("more than", "greater than", "above", "over", "se zyada"):
            op = ">"
        elif phrase == "at least":
            op = ">="
        elif phrase in ("less than", "below", "under", "se kam"):
            op = "<"
        else:
            op = "<="
        return {"op": op, "value": val}
    return None


def compile_query_ir(
    query: str,
    nlp: Optional[ConceptNLP] = None,
    script: str = "auto",
    language: str = "auto",
) -> QueryIR:
    """Compile a raw natural-language query into a structured QueryIR."""
    engine_nlp = nlp or ConceptNLP()
    parsed: ParsedQuery = engine_nlp.parse(query or "", script=script)
    c = parsed.constraints
    ql = (query or "").strip().lower()

    # Determine high-level investigation goal
    if any(p in ql for p in ("inconsisten", "contradict", "conflict", "discrepanc", "mismatch")):
        goal = "contradiction"
    elif any(p in ql for p in ("missing info", "missing data", "what is missing", "gaps", "incomplete")):
        goal = "missing_info"
    elif any(p in ql for p in ("timeline", "chronology", "chronological", "event log", "history of events")):
        goal = "timeline"
    elif any(p in ql for p in ("everything about", "all about", "details about", "dossier for", "profile of")) or "ke baare mein" in ql:
        goal = "dossier"
    elif any(p in ql for p in ("summarize", "summary", "overview", "financial position")):
        goal = "summarize"
    elif any(p in ql for p in ("compare", " vs ", "difference", "tulna", "antara", "comparison")):
        goal = "compare"
    elif any(p in ql for p in ("list all", "show all", "which invoices", "which customers", "which products")):
        goal = "list"
    elif parsed.intent in ("max", "min", "avg") or any(p in ql for p in ("sum of", "total ", "how many rows", "count ", "average", "kul ")):
        goal = "aggregate"
    else:
        goal = "lookup"

    # Aggregation op
    agg: Optional[str] = None
    group_hint: Optional[str] = None
    mg = _GROUP_BY_RE.search(ql) or _WISE_RE.search(ql)
    if mg:
        group_hint = mg.group(1).lower()
        agg = "group_by"
    elif parsed.intent == "max":
        agg = "max"
    elif parsed.intent == "min":
        agg = "min"
    elif parsed.intent == "avg" or any(k in ql for k in ("average", "avg", "mean", "ausat")):
        agg = "avg"
    elif any(k in ql for k in ("how many rows", "count ", "kitne row", "kitne record")):
        agg = "count"
    elif any(k in ql for k in ("sum of", "total ", "kul ")):
        agg = "sum"

    return QueryIR(
        raw_query=(query or "").strip(),
        goal=goal,
        answer_type=c.answer_type,
        concepts=list(parsed.concepts),
        required_ids=list(c.required_ids),
        required_entities=list(c.required_entities),
        required_years=list(c.required_years),
        required_months=list(c.required_months),
        time_period=c.time_period,
        has_negation=c.has_negation,
        negated_phrase=c.negated_phrase,
        numeric_predicate=_extract_numeric_predicate(ql),
        aggregation=agg,
        group_by_hint=group_hint,
        raw_tokens=tokenize(query or ""),
        content_terms=list(parsed.content_terms),
        expanded_terms=list(parsed.expanded_terms),
        language=language,
        script=parsed.resolved_script,
    )
