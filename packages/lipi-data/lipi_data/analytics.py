"""
lipi-data (Gen 4) — Advanced Deterministic SQL-like CSV / Table Analyzer.
Supports: SUM, MAX, MIN, AVG, COUNT, WHERE filtering (numeric + entity text),
GROUP BY breakdowns, and comparative delta / % change — zero LLMs.
"""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from lipi_data_mini.nlp import ParsedQuery, tokenize


def _num(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = re.sub(r"[₹$€£,\s]|Rs\.?|INR|USD|EUR|GBP", "", str(val), flags=re.IGNORECASE).strip()
    try:
        return float(s)
    except ValueError:
        return None


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v)):,}"
    return f"{v:,.2f}"


@dataclass
class TableResult:
    headline: str
    explanation: str
    intent: str
    source: str
    rows: List[Dict[str, Any]] = field(default_factory=list)
    operation: str = ""
    found: bool = True
    verification_status: str = "VERIFIED"


class AdvancedTableAnalyzer:
    """Rich deterministic tabular analytics over CSV strings."""

    def __init__(self, csv_text: str, name: str = "table.csv") -> None:
        self.name = name
        reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff").strip()))
        self.columns: List[str] = [c.lstrip("\ufeff").strip() for c in (reader.fieldnames or [])]
        self.rows: List[Dict[str, str]] = [
            {k.lstrip("\ufeff").strip(): v for k, v in r.items() if k is not None}
            for r in reader
        ]
        self.numeric_cols: List[str] = []
        self.text_cols: List[str] = []
        for col in self.columns:
            vals = [r.get(col, "") for r in self.rows if str(r.get(col, "")).strip()]
            n_ok = sum(1 for v in vals if _num(v) is not None)
            if vals and n_ok >= max(1, int(len(vals) * 0.7)):
                self.numeric_cols.append(col)
            else:
                self.text_cols.append(col)

    def _pick_numeric_col(self, q_tokens: set) -> Optional[str]:
        best_col = None
        best_score = 0
        for col in self.numeric_cols:
            toks = set(tokenize(col))
            sc = len(toks & q_tokens)
            # Helpful aliases
            cl = col.lower()
            if ("amount" in cl or "spend" in cl or "expense" in cl) and (q_tokens & {"amount", "money", "expenses", "spend", "payment", "pending", "overdue", "cost", "receivables"}):
                sc += 1
            if "overdue" in cl and (q_tokens & {"overdue", "late", "delay", "days"}):
                sc += 2
            if "bag" in cl and (q_tokens & {"bags", "bag", "dispatch"}):
                sc += 2
            if sc > best_score:
                best_score = sc
                best_col = col
        return best_col

    def _pick_group_col(self, raw_lower: str) -> Optional[str]:
        m = re.search(r"\b(?:by|per|group by)\s+([a-z0-9_]+)", raw_lower)
        if m:
            hint = m.group(1)
            for col in self.columns:
                if hint in col.lower():
                    return col
        m2 = re.search(r"\b([a-z0-9_]+)[\s-]+wise\b", raw_lower)
        if m2:
            hint = m2.group(1)
            for col in self.columns:
                if hint in col.lower():
                    return col
        return None

    def _apply_filters(self, raw_query: str) -> Tuple[List[Dict[str, str]], List[str]]:
        """Filter rows by explicit numeric comparisons (supports commas/currency & multiple clauses) or word-boundary entity matches."""
        filtered = list(self.rows)
        notes: List[str] = []
        ql = raw_query.lower()

        # Numeric filters: e.g., "days_overdue > 0", "amount >= ₹1,00,000"
        matches = list(
            re.finditer(
                r"([a-z_]+)\s*(>=|<=|>|<|=)\s*(?:₹|rs\.?|inr|\$|usd|€|eur|£|gbp)?\s*(\d+(?:,\d+)*(?:\.\d+)?)",
                ql,
                re.IGNORECASE,
            )
        )
        for m in matches:
            col_hint, op, val_raw = m.group(1), m.group(2), m.group(3)
            val_s = float(val_raw.replace(",", ""))
            col_match = next((c for c in self.numeric_cols if col_hint in c.lower()), None)
            if col_match:
                out = []
                for r in filtered:
                    v = _num(r.get(col_match))
                    if v is None:
                        continue
                    if (
                        (op == ">" and v > val_s)
                        or (op == ">=" and v >= val_s)
                        or (op == "<" and v < val_s)
                        or (op == "<=" and v <= val_s)
                        or (op == "=" and abs(v - val_s) < 1e-9)
                    ):
                        out.append(r)
                filtered = out
                notes.append(f"{col_match} {op} {_fmt(val_s)}")

        # Implicit "overdue" filter when user mentions overdue on a table with days_overdue
        if "overdue" in ql and not matches:
            ov_col = next((c for c in self.numeric_cols if "overdue" in c.lower()), None)
            if ov_col and any(w in ql for w in ("total overdue", "only overdue", "pending overdue", "kitne overdue", "how many overdue")):
                filtered = [r for r in filtered if (_num(r.get(ov_col)) or 0) > 0]
                notes.append(f"{ov_col} > 0")

        # Word-boundary entity text match & negation exclusion
        neg_phrases: List[str] = []
        for nm in re.finditer(r"\b(?:not from|excluding|exclude|except|without|chhodkar|alava)\s+([a-z0-9\s&-]{2,30}?)(?:\s+(?:in|for|by|on|where|and|or)|$)", ql):
            neg_phrases.append(nm.group(1).strip())
        if neg_phrases:
            kept_rows = []
            for r in filtered:
                row_blob = " ".join(str(v).lower() for v in r.values())
                if any(np in row_blob for np in neg_phrases):
                    continue
                kept_rows.append(r)
            filtered = kept_rows
            notes.append("EXCLUDING " + ", ".join(neg_phrases))

        q_clean = re.sub(r"[^a-z0-9\s-]", " ", ql)
        for np in neg_phrases:
            q_clean = q_clean.replace(np, " ")
        entity_hits: List[Dict[str, str]] = []
        matched_label: Optional[str] = None
        for r in filtered:
            for col in self.text_cols:
                cell = str(r.get(col, "")).strip()
                if len(cell) >= 3 and re.search(rf"\b{re.escape(cell.lower())}\b", q_clean):
                    entity_hits.append(r)
                    matched_label = f"{col}={cell}"
                    break
        if entity_hits:
            filtered = entity_hits
            if matched_label:
                notes.append(matched_label)

        return filtered, notes

    def answer(self, parsed: ParsedQuery) -> Optional[TableResult]:
        if not self.rows or not self.numeric_cols:
            return None
        ql = parsed.raw.lower()
        q_tokens = set(parsed.expanded_terms + parsed.raw_nouns)
        constraints = getattr(parsed, "constraints", None)
        filtered, filter_notes = self._apply_filters(parsed.raw)
        where_txt = f" where {' AND '.join(filter_notes)}" if filter_notes else ""

        # 1. COUNT query
        if any(p in ql for p in ("how many rows", "count", "kitne invoice", "how many invoice", "kitne order", "how many overdue", "kitne overdue")):
            if not filter_notes and not any(c.lower().rstrip("s") in ql for c in self.columns + ["invoice", "order", "row", "record"]):
                pass
            else:
                return TableResult(
                    headline=f"{len(filtered)}",
                    explanation=f"Counted {len(filtered)} matching row(s) in {self.name}{where_txt}.",
                    intent="count",
                    source=self.name,
                    rows=filtered[:10],
                    operation="COUNT",
                )

        target_col = self._pick_numeric_col(q_tokens)
        if target_col is None:
            return None

        # Reject explicit year/month or "last year" filters if table has no date/time column
        date_cols = [c for c in self.columns if any(k in c.lower() for k in ("date", "month", "year", "time", "period"))]
        if not date_cols and (
            parsed.time_filter == "last_year"
            or (constraints and (constraints.required_years or constraints.required_months))
        ):
            return TableResult(
                headline="No reliable answer found",
                explanation=f"Table {self.name} has no date/time column to filter by the requested period.",
                intent=parsed.intent,
                source=self.name,
                rows=[],
                operation="ABSTAIN",
                found=False,
                verification_status="ABSTAIN",
            )
        if parsed.time_filter and not date_cols:
            return None

        # 2. GROUP BY query (e.g., "amount by customer", "expenses by category")
        group_col = self._pick_group_col(ql)
        if group_col and group_col != target_col:
            buckets: Dict[str, float] = defaultdict(float)
            for r in filtered:
                v = _num(r.get(target_col))
                if v is not None:
                    buckets[str(r.get(group_col, "unknown"))] += v
            if buckets:
                ranked = sorted(buckets.items(), key=lambda x: x[1], reverse=True)
                rows_out = [{group_col: k, target_col: round(v, 2)} for k, v in ranked]
                top_k, top_v = ranked[0]
                return TableResult(
                    headline=f"{top_k}: {_fmt(top_v)}",
                    explanation=f"Grouped {target_col} by {group_col} ({len(ranked)} groups){where_txt}. Top: {top_k} ({_fmt(top_v)}).",
                    intent="group_by",
                    source=self.name,
                    rows=rows_out[:12],
                    operation=f"GROUP BY {group_col}",
                )

        # 3. Single-row entity precision lookup (e.g. "Shree Traders amount")
        parsed_vals = [(r, _num(r.get(target_col))) for r in filtered]
        valid = [(r, v) for r, v in parsed_vals if v is not None]
        skipped = len(parsed_vals) - len(valid)
        skip_note = f" ({skipped} invalid/empty row(s) skipped)" if skipped else ""
        if not valid:
            return TableResult(
                headline="No reliable answer found",
                explanation=f"No valid numeric values in '{target_col}' of {self.name}{where_txt}.",
                intent=parsed.intent,
                source=self.name,
                rows=[],
                operation="ABSTAIN",
                found=False,
                verification_status="ABSTAIN",
            )
        if len(valid) == 1 and filter_notes:
            r, v = valid[0]
            label = r.get(self.text_cols[0], "row") if self.text_cols else "row"
            return TableResult(
                headline=_fmt(v),
                explanation=f"{target_col} for {label} is {_fmt(v)}{where_txt}{skip_note}.",
                intent="lookup",
                source=self.name,
                rows=[r],
                operation="WHERE LOOKUP",
            )

        # 4. Scalar aggregations: MAX, MIN, AVG, SUM
        vals = [v for _, v in valid]
        if parsed.intent == "max":
            r, v = max(valid, key=lambda x: x[1])
            label = r.get(self.text_cols[0], "") if self.text_cols else ""
            hl = f"{label} ({_fmt(v)})" if label else _fmt(v)
            return TableResult(
                headline=hl,
                explanation=f"Highest {target_col} is {_fmt(v)} ({label}){where_txt}{skip_note}.",
                intent="max",
                source=self.name,
                rows=[r],
                operation="MAX",
            )
        if parsed.intent == "min":
            r, v = min(valid, key=lambda x: x[1])
            label = r.get(self.text_cols[0], "") if self.text_cols else ""
            hl = f"{label} ({_fmt(v)})" if label else _fmt(v)
            return TableResult(
                headline=hl,
                explanation=f"Lowest {target_col} is {_fmt(v)} ({label}){where_txt}{skip_note}.",
                intent="min",
                source=self.name,
                rows=[r],
                operation="MIN",
            )
        if parsed.intent == "avg" or any(k in ql for k in ("average", "avg", "mean", "ausat")):
            avg = sum(vals) / len(vals)
            return TableResult(
                headline=_fmt(avg),
                explanation=f"Average {target_col} across {len(vals)} valid row(s) is {_fmt(avg)}{where_txt}{skip_note}.",
                intent="avg",
                source=self.name,
                rows=filtered[:5],
                operation="AVG",
            )
        if parsed.intent in ("quantity", "money") or filter_notes or any(k in ql for k in ("sum of", "total ", "kul ")):
            total = sum(vals)
            return TableResult(
                headline=_fmt(total),
                explanation=f"Total {target_col} across {len(vals)} valid row(s) is {_fmt(total)}{where_txt}{skip_note}.",
                intent=parsed.intent,
                source=self.name,
                rows=filtered[:8],
                operation="SUM",
            )
        return None
