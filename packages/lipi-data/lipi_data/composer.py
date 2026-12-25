"""
lipi-data (Gen 4) — Rich Structured Answer Composer.
Produces:
  - Direct scalar answer (quantity, money, date, entity)
  - Ranked list / mini-table rows for "list/show/all/overdue/compare" queries
  - Period-over-period delta / % change comparisons (e.g. Nov vs Dec expenses)
  - Honest NOT_FOUND when confidence is below threshold
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from lipi_data_mini.analyzer import DATE_RE, MONEY_RE, QTY_RE, compose_answer
from lipi_data_mini.nlp import ParsedQuery


def _money_to_float(raw: str) -> Optional[float]:
    s = re.sub(r"[₹$€£,\s]|Rs\.?|INR|USD|EUR|GBP", "", raw, flags=re.IGNORECASE).strip()
    try:
        return float(s)
    except ValueError:
        return None


def _currency_symbol(raw: str) -> str:
    r = raw.strip()
    if r.startswith("$") or re.match(r"^USD", r, re.I):
        return "$"
    if r.startswith("€") or re.match(r"^EUR", r, re.I):
        return "€"
    if r.startswith("£") or re.match(r"^GBP", r, re.I):
        return "£"
    return "₹"


@dataclass
class RichAnswer:
    found: bool
    headline: str
    explanation: str
    intent: str
    confidence: str          # HIGH | MEDIUM | LOW | NOT_FOUND
    score: float
    source_id: str = ""
    source_title: str = ""
    key_figures: List[str] = field(default_factory=list)
    related_facts: List[str] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    operation: str = "EXTRACTIVE"
    closest_passage: str = ""
    verification_status: str = "UNVERIFIED"
    missing_constraints: List[str] = field(default_factory=list)
    conflicts: List[Dict[str, Any]] = field(default_factory=list)

    def format_table(self) -> str:
        """Render rows as a crisp ASCII mini-table for CLI output."""
        if not self.rows:
            return ""
        cols = list(self.rows[0].keys())
        widths = {
            c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in self.rows))
            for c in cols
        }
        hdr = " | ".join(str(c).ljust(widths[c]) for c in cols)
        sep = "-+-".join("-" * widths[c] for c in cols)
        body = [
            " | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols)
            for r in self.rows
        ]
        return "\n".join([hdr, sep] + body)


def compose_rich_answer(
    parsed: ParsedQuery,
    hits: List[Tuple[float, List[str], Dict[str, Any]]],
    min_score: float = 3.0,
) -> RichAnswer:
    ql = parsed.raw.lower()

    # 1. Comparison query: e.g., "compare nov vs dec expenses" / "compare previous vs current month"
    is_compare = any(w in ql for w in ("compare", " vs ", "difference", "tulna", "antara", "comparison"))
    if is_compare and len(hits) >= 2:
        items: List[Tuple[str, float, str, str]] = []
        seen_ids = set()
        for _sc, _m, doc in hits[:6]:
            did = str(doc.get("id", ""))
            if did and did in seen_ids:
                continue
            m = MONEY_RE.search(doc.get("text", ""))
            if m:
                val = _money_to_float(m.group(0))
                if val is not None:
                    seen_ids.add(did)
                    items.append((doc.get("title", did), val, m.group(0), str(doc.get("category", "")).lower()))
        # Prefer comparing two records from the same category when available
        if len(items) >= 2:
            cat0 = items[0][3]
            same_cat = [it for it in items if cat0 and it[3] == cat0]
            pair = same_cat[:2] if len(same_cat) >= 2 else items[:2]
            a_lbl, a_val, a_raw, _ = pair[0]
            b_lbl, b_val, b_raw, _ = pair[1]
            sym = _currency_symbol(a_raw)
            diff = a_val - b_val
            pct = (diff / b_val * 100.0) if b_val else 0.0
            sign = "+" if diff >= 0 else ""
            return RichAnswer(
                found=True,
                headline=f"{sign}{sym}{abs(diff):,.0f} ({sign}{pct:.1f}%)",
                explanation=f"{a_lbl}: {a_raw} vs {b_lbl}: {b_raw} (delta: {sign}{sym}{abs(diff):,.0f}, {sign}{pct:.1f}%).",
                intent="compare",
                confidence="HIGH",
                score=90.0,
                source_id="MULTI",
                source_title="Cross-document comparison",
                key_figures=[a_raw, b_raw],
                rows=[
                    {"Document": a_lbl[:38], "Amount": a_raw},
                    {"Document": b_lbl[:38], "Amount": b_raw},
                ],
                operation="COMPARE",
            )

    # 2. Standard high-precision extractive answer via mini composer
    base = compose_answer(parsed, hits, min_score=min_score)
    if base.headline:
        base.headline = re.sub(r"[,.;:\s]+$", "", base.headline)
    base.key_figures = [re.sub(r"[,.;:\s]+$", "", k) for k in base.key_figures]

    # 2b. Metadata-free cross-document conflict detection (for money queries)
    conflicts: List[Dict[str, Any]] = []
    if base.found and base.intent == "money" and len(hits) >= 2:
        doc_vals: List[Tuple[str, str, float, str]] = []
        seen_doc_ids = set()
        for sc, matched, doc in hits[:4]:
            did = str(doc.get("id", ""))
            if did in seen_doc_ids:
                continue
            m = MONEY_RE.search(doc.get("text", ""))
            if m:
                val = _money_to_float(m.group(0))
                if val is not None and sc >= hits[0][0] * 0.55:
                    seen_doc_ids.add(did)
                    doc_vals.append((did, str(doc.get("title", did)), val, m.group(0)))
        if len(doc_vals) >= 2:
            v0 = doc_vals[0][2]
            v1 = doc_vals[1][2]
            # Flag conflict if two equally relevant docs give materially different totals for same topic/period
            same_tb = (hits[0][2].get("time_bucket", "") == hits[1][2].get("time_bucket", ""))
            same_cat = (hits[0][2].get("category", "") == hits[1][2].get("category", ""))
            if same_tb and same_cat and abs(v0 - v1) / max(1.0, max(v0, v1)) > 0.01:
                conflicts = [
                    {"doc_id": doc_vals[0][0], "title": doc_vals[0][1], "value": doc_vals[0][3]},
                    {"doc_id": doc_vals[1][0], "title": doc_vals[1][1], "value": doc_vals[1][3]},
                ]
                return RichAnswer(
                    found=True,
                    headline=f"CONFLICT: {doc_vals[0][3]} vs {doc_vals[1][3]}",
                    explanation=(
                        f"Conflicting figures found across documents: "
                        f"{doc_vals[0][1]} reports {doc_vals[0][3]}, while {doc_vals[1][1]} reports {doc_vals[1][3]}."
                    ),
                    intent="conflict",
                    confidence="LOW",
                    score=base.score,
                    source_id=f"{doc_vals[0][0]} | {doc_vals[1][0]}",
                    source_title="Conflicting source records",
                    key_figures=[doc_vals[0][3], doc_vals[1][3]],
                    rows=[
                        {"Document": doc_vals[0][1][:40], "Reported": doc_vals[0][3]},
                        {"Document": doc_vals[1][1][:40], "Reported": doc_vals[1][3]},
                    ],
                    operation="CONFLICT_DETECTED",
                    verification_status="CONFLICT",
                    conflicts=conflicts,
                )

    # 3. Enrich list / breakdown queries with structured rows
    rows: List[Dict[str, Any]] = []
    is_list = any(w in ql for w in ("list", "all ", "breakdown", "show all", "details", "sabhi", "saare"))
    if base.found and (is_list or base.intent in ("entity", "max", "min")) and hits:
        top_text = hits[0][2].get("text", "")
        # Extract "Name (ID): ₹Amount" or "Freight & Diesel ₹2,14,000 (44%)" style items
        for m in re.finditer(
            r"([A-Z][A-Za-z0-9\s&-]{2,32}(?:\([^)]+\))?)\s*:?\s*((?:₹|Rs\.?|INR|\$|€|£)\s?\d[\d,]*(?:\.\d+)?(?:\s*\(\d+(?:\.\d+)?%\))?)",
            top_text,
        ):
            item_lbl = m.group(1).strip().strip("-,.")
            if item_lbl.lower() in ("breakdown", "total operating expenses of", "total"):
                continue
            rows.append({"Item": item_lbl, "Value": m.group(2).strip()})
        # Or SKU quantities like "Cement Grade A: 860 bags"
        if not rows:
            for m in re.finditer(
                r"([A-Z][A-Za-z0-9\s-]{2,24})\s*:\s*(\d[\d,]*\s*(?:bags?|rolls?|units?))",
                top_text,
            ):
                rows.append({"Item": m.group(1).strip(), "Quantity": m.group(2).strip()})

    return RichAnswer(
        found=base.found,
        headline=base.headline,
        explanation=base.explanation,
        intent=base.intent,
        confidence=base.confidence,
        score=base.score,
        source_id=base.source_id,
        source_title=base.source_title,
        key_figures=base.key_figures,
        related_facts=base.related_facts,
        rows=rows[:8],
        operation="LIST_TABLE" if rows else ("ABSTAIN" if not base.found else "EXTRACTIVE"),
        closest_passage=getattr(base, "closest_passage", ""),
        verification_status="VERIFIED" if base.found and base.confidence in ("HIGH", "MEDIUM") else getattr(base, "verification_status", "ABSTAIN"),
        missing_constraints=getattr(base, "missing_constraints", []),
        conflicts=conflicts,
    )
