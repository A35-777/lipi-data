"""
lipi-data-mini (Gen 4) — Deterministic Data Analyzer & Answer Composer.
Handles:
  1. Structured table/CSV aggregation (SUM, MAX, MIN, AVG, COUNT)
  2. Sentence-level extractive QA for PDF/TXT/unstructured text
  3. Clean natural answer composition with honest "not found" fallback
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .nlp import ParsedQuery, tokenize

MONEY_RE = re.compile(
    r"(?:₹|Rs\s*\.?|INR|\$|USD|EUR|€)\s*(?:\d{4,}(?:\.\d+)?|\d{1,3}(?:\s*,\s*\d{2,3})*(?:\.\d+)?)(?:\s?(?:L|Cr|K|M|B|lakh|lakhs|crore|crores|thousand|million|billion))?",
    re.IGNORECASE,
)
QTY_RE = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:bags?|units?|trucks?|rolls?|boxes?|items?|pcs?|pieces?|kg|kgs?|tons?|liters?|litres?|%|percent|days?|hours?|mins?|invoices?|orders?|pos?|skus?|accounts?|employees?|people|members?|users?|years?|months?|weeks?)\b",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2}(?:,?\s*\d{4})?|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*(?:\s+\d{4})?|\d{1,2}:\d{2}\s*(?:AM|PM)|due in \d+ days?|\d+ days? overdue)\b",
    re.IGNORECASE,
)


def _normalize_currency_display(raw: str) -> str:
    """Turn 'Rs . 4 , 86 , 200' or 'INR 140000' into clean '₹4,86,200' / '₹1,40,000' with zero extra RAM."""
    s = re.sub(r"^(?:₹|Rs\s*\.?|INR)\s*", "₹", raw.strip(), flags=re.IGNORECASE)
    if s.startswith("₹"):
        num_part = re.sub(r"\s+", "", s[1:]).rstrip(",.;:")
        m = re.match(r"^(\d+)(\.\d+)?(.*)$", num_part)
        if m and len(m.group(1)) > 3:
            digits = m.group(1)
            last3, rest = digits[-3:], digits[:-3]
            groups = []
            while len(rest) > 2:
                groups.append(rest[-2:])
                rest = rest[:-2]
            if rest:
                groups.append(rest)
            return "₹" + ",".join(reversed(groups)) + "," + last3 + (m.group(2) or "") + (m.group(3) or "")
        return "₹" + num_part
    return raw.strip()


def split_sentences(text: str) -> List[str]:
    clean = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    raw_lines = [ln.strip() for ln in re.split(r"[\r\n]+", clean) if ln.strip()]
    out: List[str] = []
    for ln in raw_lines:
        # Protect 'Rs.' from being split as a sentence boundary
        ln_safe = re.sub(r"\bRs\s*\.\s*", "₹", ln, flags=re.IGNORECASE)
        ln_safe = re.sub(r"\bINR\s+", "₹", ln_safe, flags=re.IGNORECASE)
        if "|" in ln_safe:
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", ln_safe.replace(" | ", " — ")) if p.strip()]
        else:
            parts = re.split(
                r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bNo)(?<!\bLtd)(?<!\bPvt)(?<!\bInc)(?<!\bSt)(?<=[.!?])\s+(?=[A-Z0-9₹$£€\u0900-\u0DFF])|;\s+",
                ln_safe,
            )
        for p in parts:
            p = re.sub(r"\s+", " ", p).strip()
            if len(p) < 8:
                continue
            sub = re.split(r",\s+(?=[A-Z][A-Za-z0-9\s&-]{2,30}(?:\([^)]+\))?\s*[:₹$])", p)
            if len(sub) > 1:
                out.extend(s.strip() for s in sub if len(s.strip()) >= 8)
            else:
                out.append(p)
    return out


def _parse_number(val: str) -> Optional[float]:
    if val is None:
        return None
    s = re.sub(r"[₹$€£,\s]|Rs\.?|INR|USD|EUR|GBP", "", str(val), flags=re.IGNORECASE).strip()
    try:
        return float(s)
    except ValueError:
        return None


@dataclass
class DirectAnswer:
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


class TableAnalyzer:
    """Lightweight deterministic CSV/tabular query runner (SUM, MAX, MIN, AVG, COUNT)."""

    def __init__(self, csv_text: str, name: str = "table.csv") -> None:
        self.name = name
        reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff").strip()))
        self.columns = [c.lstrip("\ufeff").strip() for c in (reader.fieldnames or [])]
        self.rows: List[Dict[str, str]] = [
            {k.lstrip("\ufeff").strip(): v for k, v in r.items() if k is not None}
            for r in reader
        ]
        self.numeric_cols: List[str] = []
        for col in self.columns:
            vals = [_parse_number(r.get(col, "")) for r in self.rows if r.get(col, "").strip()]
            if vals and sum(v is not None for v in vals) >= max(1, int(len(vals) * 0.7)):
                self.numeric_cols.append(col)

    def answer(self, parsed: ParsedQuery) -> Optional[DirectAnswer]:
        if not self.rows or not self.numeric_cols:
            return None
        q_tokens = set(parsed.expanded_terms + parsed.raw_nouns)
        target_col = None
        best_ov = 0
        for col in self.numeric_cols:
            col_toks = set(tokenize(col))
            ov = len(col_toks & q_tokens)
            if ov > best_ov:
                best_ov = ov
                target_col = col
        if target_col is None:
            return None

        nums = [
            (r, _parse_number(r.get(target_col, "")))
            for r in self.rows
        ]
        valid = [(r, v) for r, v in nums if v is not None]
        if not valid:
            return None

        values = [v for _, v in valid]
        ql = parsed.raw.lower()
        if any(p in ql for p in ("how many rows", "count ", "kitne row", "kitne record")):
            return DirectAnswer(
                found=True,
                headline=f"{len(self.rows)}",
                explanation=f"Table {self.name} contains {len(self.rows)} row(s).",
                intent="count",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
            )
        if parsed.intent == "max":
            row, v = max(valid, key=lambda x: x[1])
            label = next(iter(row.values()), "row")
            return DirectAnswer(
                found=True,
                headline=f"{v:,.2f}".rstrip("0").rstrip("."),
                explanation=f"Highest {target_col} is {v:,.2f}".rstrip("0").rstrip(".") + f" ({label}).",
                intent="max",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
            )
        if parsed.intent == "min":
            row, v = min(valid, key=lambda x: x[1])
            label = next(iter(row.values()), "row")
            return DirectAnswer(
                found=True,
                headline=f"{v:,.2f}".rstrip("0").rstrip("."),
                explanation=f"Lowest {target_col} is {v:,.2f}".rstrip("0").rstrip(".") + f" ({label}).",
                intent="min",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
            )
        if parsed.intent == "avg":
            avg = sum(values) / len(values)
            return DirectAnswer(
                found=True,
                headline=f"{avg:,.2f}",
                explanation=f"Average {target_col} across {len(values)} rows is {avg:,.2f}.",
                intent="avg",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
            )
        if parsed.intent in ("quantity", "money"):
            total = sum(values)
            fmt = f"{total:,.2f}".rstrip("0").rstrip(".")
            return DirectAnswer(
                found=True,
                headline=fmt,
                explanation=f"Total {target_col} across {len(values)} rows is {fmt}.",
                intent=parsed.intent,
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
            )
        return None


def compose_answer(
    parsed: ParsedQuery,
    hits: List[Tuple[float, List[str], Dict[str, Any]]],
    min_score: float = 3.0,
) -> DirectAnswer:
    """
    Zero-LLM deterministic extractive answer composer.
    Scores individual sentences inside top BM25 hits and composes a clean answer.
    """
    if not hits:
        return DirectAnswer(
            found=False,
            headline="No reliable answer found",
            explanation="None of the indexed documents matched this query.",
            intent=parsed.intent,
            confidence="NOT_FOUND",
            score=0.0,
        )

    q_set = set(parsed.expanded_terms)
    raw_nouns = set(parsed.raw_nouns)
    entity_hints = [e for e in parsed.entity_hints if len(e) >= 3]
    candidates: List[Tuple[float, str, Dict[str, Any]]] = []

    for bm25_score, _matched, doc in hits[:5]:
        text = doc.get("text", "")
        title = doc.get("title", "")
        title_l = title.lower()
        sents = split_sentences(text) or [text]

        for sent in sents:
            s_l = sent.lower()
            if s_l.startswith("tags:") or s_l.count(",") >= 6:
                continue
            s_toks = set(tokenize(sent))
            overlap = q_set & s_toks
            raw_ov = raw_nouns & s_toks
            sc = bm25_score * 0.55 + len(overlap) * 2.0 + len(raw_ov) * 3.0

            # Strong boost when user names a specific entity/SKU/invoice/category (e.g. "Shree Traders", "Resin-B", "Freight")
            entity_hits = sum(1 for eh in entity_hints if eh in s_l)
            if entity_hits:
                sc += entity_hits * 7.5

            has_money = bool(MONEY_RE.search(sent))
            has_qty = bool(QTY_RE.search(sent))
            has_date = bool(DATE_RE.search(sent))
            is_heading = len(sent.split()) <= 7 and not (has_money or has_qty or has_date)

            if parsed.intent in ("money", "max", "min", "avg"):
                if has_money:
                    sc += 8.0
                elif parsed.intent == "money" and is_heading:
                    sc -= 5.0
            if parsed.intent == "quantity":
                if has_qty:
                    sc += 8.0
                    for rn in raw_nouns:
                        if re.search(rf"\b\d[\d,]*\s+{re.escape(rn)}\b", s_l):
                            sc += 5.5
                elif is_heading:
                    sc -= 5.0
            if parsed.intent == "date":
                if has_date:
                    sc += 7.0
                elif is_heading:
                    sc -= 4.0

            # Time-filter alignment (skip if user asked for a specific entity line item)
            if not entity_hints:
                if parsed.time_filter == "previous_month" and ("previous month" in title_l or "november" in title_l or "november" in s_l):
                    sc += 6.5
                elif parsed.time_filter == "current_month" and ("current month" in title_l or "december" in title_l or "mtd" in s_l):
                    sc += 6.0
                elif parsed.time_filter == "yesterday" and ("yesterday" in title_l or "yesterday" in s_l):
                    sc += 6.5
                elif parsed.time_filter == "today" and ("today" in title_l or "today" in s_l):
                    sc += 5.5

            if "receivables" in parsed.concepts and ("outstanding" in title_l or "overdue" in title_l):
                sc += 4.0

            candidates.append((sc, sent, doc))

    if not candidates:
        return DirectAnswer(
            found=False,
            headline="No reliable answer found",
            explanation="Matched documents contained no clean answer sentence.",
            intent=parsed.intent,
            confidence="NOT_FOUND",
            score=0.0,
        )

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_sc, best_sent, best_doc = candidates[0]

    if best_sc < min_score:
        return DirectAnswer(
            found=False,
            headline="No reliable answer found",
            explanation=f"Closest excerpt scored too low ({best_sc:.2f}).",
            intent=parsed.intent,
            confidence="NOT_FOUND",
            score=round(best_sc, 2),
        )

    # Extract concise headline fact
    headline = ""
    key_figures: List[str] = []
    if parsed.intent == "money":
        key_figures = [_normalize_currency_display(m.group(0)) for m in MONEY_RE.finditer(best_sent)]
        headline = key_figures[0] if key_figures else ""
    elif parsed.intent == "quantity":
        all_q = [m.group(0).strip() for m in QTY_RE.finditer(best_sent)]
        prioritized = [qv for qv in all_q if any(rn in qv.lower() for rn in raw_nouns)]
        key_figures = prioritized or all_q
        headline = key_figures[0] if key_figures else ""
    elif parsed.intent == "date":
        key_figures = [m.group(0).strip() for m in DATE_RE.finditer(best_sent)]
        headline = key_figures[0] if key_figures else ""
    else:
        key_figures = (
            [m.group(0).strip() for m in MONEY_RE.finditer(best_sent)]
            + [m.group(0).strip() for m in QTY_RE.finditer(best_sent)]
        )[:3]
        headline = key_figures[0] if key_figures else ""

    if not headline:
        headline = best_sent if len(best_sent) <= 95 else best_sent[:92].rsplit(" ", 1)[0] + "…"

    related: List[str] = []
    seen_s = {best_sent}
    for _sc, sent, _doc in candidates[1:]:
        if sent in seen_s or len(sent) < 12:
            continue
        if parsed.intent == "money" and not MONEY_RE.search(sent):
            continue
        if parsed.intent == "quantity" and not QTY_RE.search(sent):
            continue
        seen_s.add(sent)
        related.append(sent)
        if len(related) >= 2:
            break

    conf = "HIGH" if best_sc >= 13.0 and key_figures else ("MEDIUM" if best_sc >= 7.0 else "LOW")
    return DirectAnswer(
        found=True,
        headline=headline,
        explanation=best_sent,
        intent=parsed.intent,
        confidence=conf,
        score=round(best_sc, 2),
        source_id=str(best_doc.get("id", "")),
        source_title=str(best_doc.get("title", "")),
        key_figures=key_figures[:4],
        related_facts=related,
    )
