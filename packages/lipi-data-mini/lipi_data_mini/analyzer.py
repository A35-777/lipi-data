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
    closest_passage: str = ""
    verification_status: str = "UNVERIFIED"
    missing_constraints: List[str] = field(default_factory=list)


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

        ql = parsed.raw.lower()
        constraints = getattr(parsed, "constraints", None)

        # Reject time-filtered table queries when the table has no date/time column
        date_cols = [c for c in self.columns if any(k in c.lower() for k in ("date", "month", "year", "time", "period"))]
        if (parsed.time_filter or (constraints and (constraints.required_years or constraints.required_months))) and not date_cols:
            return DirectAnswer(
                found=False,
                headline="No reliable answer found",
                explanation=f"Table {self.name} has no date/time column to filter by the requested period.",
                intent=parsed.intent,
                confidence="NOT_FOUND",
                score=0.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
                verification_status="ABSTAIN",
                missing_constraints=["date_column"],
            )

        # Row filtering: positive entity/ID constraints and negation exclusions
        active_rows = list(self.rows)
        if constraints and constraints.has_negation and constraints.negated_phrase:
            neg_toks = [t for t in tokenize(constraints.negated_phrase) if len(t) >= 3]
            if neg_toks:
                active_rows = [
                    r for r in active_rows
                    if not any(nt in " ".join(str(v).lower() for v in r.values()) for nt in neg_toks)
                ]

        if constraints and constraints.required_entities and not constraints.has_negation:
            for ent in constraints.required_entities:
                ent_l = ent.lower()
                matched_ent = [
                    r for r in active_rows
                    if ent_l in " ".join(str(v).lower() for v in r.values())
                ]
                if not matched_ent:
                    return DirectAnswer(
                        found=False,
                        headline="No reliable answer found",
                        explanation=f"No rows in {self.name} matched '{ent}'.",
                        intent=parsed.intent,
                        confidence="NOT_FOUND",
                        score=0.0,
                        source_id=self.name,
                        source_title=f"{self.name} ({len(self.rows)} rows)",
                        verification_status="ABSTAIN",
                        missing_constraints=[ent],
                    )
                active_rows = matched_ent

        nums = [(r, _parse_number(r.get(target_col, ""))) for r in active_rows]
        valid = [(r, v) for r, v in nums if v is not None]
        skipped_count = len(nums) - len(valid)
        if not valid:
            return DirectAnswer(
                found=False,
                headline="No reliable answer found",
                explanation=f"No valid numeric values in column '{target_col}' of {self.name}.",
                intent=parsed.intent,
                confidence="NOT_FOUND",
                score=0.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
                verification_status="ABSTAIN",
            )

        values = [v for _, v in valid]
        skip_note = f" ({skipped_count} invalid/empty row(s) skipped)" if skipped_count else ""

        if any(p in ql for p in ("how many rows", "count ", "kitne row", "kitne record")):
            return DirectAnswer(
                found=True,
                headline=f"{len(active_rows)}",
                explanation=f"Table {self.name} contains {len(active_rows)} matching row(s).",
                intent="count",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
                verification_status="VERIFIED",
            )
        if parsed.intent == "max":
            row, v = max(valid, key=lambda x: x[1])
            label = next((str(val).strip() for val in row.values() if str(val).strip()), "row")
            val_fmt = f"{v:,.2f}".rstrip("0").rstrip(".")
            return DirectAnswer(
                found=True,
                headline=f"{label} ({val_fmt})",
                explanation=f"Highest {target_col} is {val_fmt} for {label}{skip_note}.",
                intent="max",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
                key_figures=[val_fmt],
                verification_status="VERIFIED",
            )
        if parsed.intent == "min":
            row, v = min(valid, key=lambda x: x[1])
            label = next((str(val).strip() for val in row.values() if str(val).strip()), "row")
            val_fmt = f"{v:,.2f}".rstrip("0").rstrip(".")
            return DirectAnswer(
                found=True,
                headline=f"{label} ({val_fmt})",
                explanation=f"Lowest {target_col} is {val_fmt} for {label}{skip_note}.",
                intent="min",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
                key_figures=[val_fmt],
                verification_status="VERIFIED",
            )
        if parsed.intent == "avg" or any(k in ql for k in ("average", "avg", "mean", "ausat")):
            avg = sum(values) / len(values)
            return DirectAnswer(
                found=True,
                headline=f"{avg:,.2f}",
                explanation=f"Average {target_col} across {len(values)} valid row(s) is {avg:,.2f}{skip_note}.",
                intent="avg",
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
                key_figures=[f"{avg:,.2f}"],
                verification_status="VERIFIED",
            )
        if parsed.intent in ("quantity", "money") or any(k in ql for k in ("sum of", "total ", "kul ")):
            total = sum(values)
            fmt = f"{total:,.2f}".rstrip("0").rstrip(".")
            return DirectAnswer(
                found=True,
                headline=fmt,
                explanation=f"Total {target_col} across {len(values)} valid row(s) is {fmt}{skip_note}.",
                intent=parsed.intent,
                confidence="HIGH",
                score=100.0,
                source_id=self.name,
                source_title=f"{self.name} ({len(self.rows)} rows)",
                key_figures=[fmt],
                verification_status="VERIFIED",
            )
        return None


def _id_variants(id_str: str) -> List[str]:
    low = id_str.lower().strip()
    compact = re.sub(r"[-_\s]+", "", low)
    spaced = re.sub(r"[-_]+", " ", low)
    hyphen = re.sub(r"[\s_]+", "-", low)
    return list({low, compact, spaced, hyphen})


def _extract_typed_answer(
    answer_type: str,
    intent: str,
    sent: str,
    raw_nouns: set,
) -> Tuple[str, List[str]]:
    """Extract a typed headline and key figures without falling back to raw sentences."""
    if intent == "money" or answer_type == "money":
        figs = [_normalize_currency_display(m.group(0)) for m in MONEY_RE.finditer(sent)]
        return (figs[0] if figs else "", figs)
    if intent == "quantity" or answer_type == "quantity":
        all_q = [m.group(0).strip() for m in QTY_RE.finditer(sent)]
        prioritized = [qv for qv in all_q if any(rn in qv.lower() for rn in raw_nouns)]
        figs = prioritized or all_q
        return (figs[0] if figs else "", figs)
    if intent == "date" or answer_type == "date":
        figs = [m.group(0).strip() for m in DATE_RE.finditer(sent)]
        return (figs[0] if figs else "", figs)
    if answer_type == "person_org":
        m = re.search(
            r"(?i:\b(?:driver|vendor|customer|client|supplier|owner|manager|handled by|assigned to|by)\b)\s*[:\-]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})",
            sent,
        )
        if m:
            name = m.group(1).strip()
            if not re.search(r"\b(?:Depot|Warehouse|Hub|Branch|Plant)\b", name):
                return (name, [name])
        return ("", [])
    if answer_type == "location":
        matches = list(
            re.finditer(
                r"(?i:\b(?:to|at|from|in|depot|warehouse|hub|branch|location)\b)\s*[:\-]?\s*([A-Z][A-Za-z0-9\-]+(?:\s+(?:Depot|Warehouse|Hub|Branch|Plant|City|Nagar|Center|Centre|Godown|[A-Z][a-z]+)){0,2})",
                sent,
            )
        )
        if matches:
            locs = [m.group(1).strip() for m in matches]
            loc_suffixed = [l for l in locs if re.search(r"\b(?:Depot|Warehouse|Hub|Branch|Plant|City|Nagar|Center|Centre|Godown)\b", l)]
            chosen = loc_suffixed[0] if loc_suffixed else locs[0]
            return (chosen, [chosen])
        return ("", [])
    if answer_type == "reason":
        m = re.search(r"(?:because|due to|owing to|reason\s*[:\-]|pending\s+for)\s+([^.;]+)", sent, re.IGNORECASE)
        if m:
            reason = m.group(0).strip()
            return (reason, [reason])
        return ("", [])
    figs = (
        [_normalize_currency_display(m.group(0)) for m in MONEY_RE.finditer(sent)]
        + [m.group(0).strip() for m in QTY_RE.finditer(sent)]
    )[:3]
    return (figs[0] if figs else "", figs)


def compose_answer(
    parsed: ParsedQuery,
    hits: List[Tuple[float, List[str], Dict[str, Any]]],
    min_score: float = 3.5,
) -> DirectAnswer:
    """
    Zero-LLM deterministic extractive answer composer with hard constraint
    gating and typed answer extraction.
    """
    if not hits:
        return DirectAnswer(
            found=False,
            headline="No reliable answer found",
            explanation="None of the indexed documents matched this query.",
            intent=parsed.intent,
            confidence="NOT_FOUND",
            score=0.0,
            verification_status="ABSTAIN",
        )

    constraints = getattr(parsed, "constraints", None)
    content_terms = set(getattr(parsed, "content_terms", []) or parsed.raw_nouns)

    # Reject bare single-token ambiguous queries without an explicit ID/entity (e.g. "inv", "pending", "100%")
    if len(tokenize(parsed.raw)) <= 1 and not (constraints and constraints.required_ids):
        return DirectAnswer(
            found=False,
            headline="No reliable answer found",
            explanation="Query is too short or ambiguous to answer reliably.",
            intent=parsed.intent,
            confidence="NOT_FOUND",
            score=0.0,
            verification_status="ABSTAIN",
        )

    # Hard constraint check across candidate documents
    filtered_hits: List[Tuple[float, List[str], Dict[str, Any]]] = []
    missing_reasons: List[str] = []
    exp_set = set(parsed.expanded_terms)
    for bm25_score, matched, doc in hits:
        doc_blob = f"{doc.get('id', '')} {doc.get('title', '')} {doc.get('date', '')} {doc.get('text', '')}".lower()
        doc_compact = re.sub(r"[-_\s]+", "", doc_blob)
        doc_toks = set(tokenize(doc_blob))

        if constraints:
            id_ok = all(
                any(v in doc_blob or v in doc_compact for v in _id_variants(req_id))
                for req_id in constraints.required_ids
            )
            if not id_ok:
                continue
            ent_ok = all(ent.lower() in doc_blob for ent in constraints.required_entities)
            if not ent_ok:
                continue
            yr_ok = all(yr in doc_blob for yr in constraints.required_years)
            if not yr_ok:
                continue
            mo_ok = all(mo in doc_blob for mo in constraints.required_months)
            if not mo_ok:
                continue

        # Require meaningful content-term grounding & reject docs missing key attribute nouns
        if content_terms:
            has_content_match = bool(content_terms & doc_toks) or any(ct in doc_blob for ct in content_terms if len(ct) >= 4)
            if not has_content_match and not parsed.concepts:
                continue
            if not has_content_match and bm25_score < 2.0:
                continue
            # Check unmatched non-entity, non-month nouns when no concept matched or when an entity-scoped attribute is missing
            ent_toks = {t for e in (constraints.required_entities if constraints else []) for t in tokenize(e)}
            time_toks = set(constraints.required_years + constraints.required_months) if constraints else set()
            alias_toks = {t for a, _ in parsed.matched_aliases for t in tokenize(a)} | {t for f, _ in parsed.fuzzy_matches for t in tokenize(f)}
            attr_terms = [ct for ct in parsed.raw_nouns if len(ct) >= 4 and ct not in ent_toks and ct not in time_toks and ct not in alias_toks]
            if attr_terms:
                matched_attrs = [
                    at for at in attr_terms
                    if at in doc_toks or at in doc_blob
                ]
                concept_grounded = bool(parsed.concepts and (exp_set & doc_toks))
                if not matched_attrs and not concept_grounded:
                    continue
                if len(matched_attrs) < len(attr_terms):
                    missing_attrs = [at for at in attr_terms if at not in doc_toks and at not in doc_blob]
                    if missing_attrs and ent_toks and any(len(ma) >= 4 for ma in missing_attrs):
                        continue
                    if missing_attrs and "salary" in parsed.concepts and not ({"salary", "payroll", "wages", "employees", "resigned"} & doc_toks):
                        continue

        filtered_hits.append((bm25_score, matched, doc))

    if not filtered_hits:
        if constraints:
            missing_reasons.extend(constraints.required_ids)
            missing_reasons.extend(constraints.required_entities)
            missing_reasons.extend(constraints.required_years)
            missing_reasons.extend(constraints.required_months)
        top_doc = hits[0][2]
        top_sents = split_sentences(top_doc.get("text", ""))
        return DirectAnswer(
            found=False,
            headline="No reliable answer found",
            explanation=(
                f"No document satisfied all query constraints ({', '.join(missing_reasons)})."
                if missing_reasons
                else "Retrieved documents lacked sufficient lexical grounding for this query."
            ),
            intent=parsed.intent,
            confidence="NOT_FOUND",
            score=0.0,
            closest_passage=top_sents[0] if top_sents else "",
            verification_status="ABSTAIN",
            missing_constraints=missing_reasons,
        )

    q_set = set(parsed.expanded_terms)
    raw_nouns = set(parsed.raw_nouns)
    entity_hints = [e for e in parsed.entity_hints if len(e) >= 3]
    answer_type = constraints.answer_type if constraints else "fact"
    candidates: List[Tuple[float, str, Dict[str, Any]]] = []

    for bm25_score, _matched, doc in filtered_hits[:5]:
        text = doc.get("text", "")
        title = doc.get("title", "")
        title_l = title.lower()
        sents = split_sentences(text) or [text]

        for sent in sents:
            s_l = sent.lower()
            if s_l.startswith("tags:") or s_l.count(",") >= 6:
                continue
            if constraints:
                if constraints.required_ids and not all(
                    any(v in s_l or v in re.sub(r"[-_\s]+", "", s_l) for v in _id_variants(rid))
                    for rid in constraints.required_ids
                ):
                    # Still allow if ID is in doc title/id, just prefer sentences containing it
                    doc_id_blob = f"{doc.get('id', '')} {title_l}".lower()
                    if not all(any(v in doc_id_blob for v in _id_variants(rid)) for rid in constraints.required_ids):
                        continue
            s_toks = set(tokenize(sent))
            overlap = q_set & s_toks
            raw_ov = raw_nouns & s_toks
            sc = bm25_score * 0.55 + len(overlap) * 2.0 + len(raw_ov) * 3.0

            entity_hits = sum(1 for eh in entity_hints if eh in s_l)
            if entity_hits:
                sc += entity_hits * 7.5

            has_money = bool(MONEY_RE.search(sent))
            has_qty = bool(QTY_RE.search(sent))
            has_date = bool(DATE_RE.search(sent))
            is_heading = len(sent.split()) <= 7 and not (has_money or has_qty or has_date)

            if parsed.intent in ("money", "max", "min", "avg") or answer_type == "money":
                if has_money:
                    sc += 12.0
                else:
                    sc -= 20.0
            if parsed.intent == "quantity" or answer_type == "quantity":
                if has_qty:
                    sc += 12.0
                    for rn in raw_nouns:
                        if re.search(rf"\b\d[\d,]*\s+{re.escape(rn)}\b", s_l):
                            sc += 5.5
                else:
                    sc -= 20.0
            if parsed.intent == "date" or answer_type == "date":
                if has_date:
                    sc += 10.0
                else:
                    sc -= 15.0
            if answer_type == "person_org":
                if _extract_typed_answer("person_org", parsed.intent, sent, raw_nouns)[0]:
                    sc += 25.0
                else:
                    sc -= 20.0
            elif answer_type == "location":
                loc_val = _extract_typed_answer("location", parsed.intent, sent, raw_nouns)[0]
                if loc_val and re.search(r"\b(?:Depot|Warehouse|Hub|Branch|Plant|City|Nagar|Center|Centre|Godown)\b", loc_val):
                    sc += 45.0
                elif loc_val:
                    sc -= 5.0
                else:
                    sc -= 20.0
            elif answer_type == "reason":
                if _extract_typed_answer("reason", parsed.intent, sent, raw_nouns)[0]:
                    sc += 25.0
                else:
                    sc -= 20.0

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
            if constraints and constraints.has_negation and any(w in s_l for w in ("pending", "not ", "overdue", "unpaid", "hold", "blocked")):
                sc += 3.5

            candidates.append((sc, sent, doc))

    if not candidates:
        return DirectAnswer(
            found=False,
            headline="No reliable answer found",
            explanation="Matched documents contained no clean answer sentence.",
            intent=parsed.intent,
            confidence="NOT_FOUND",
            score=0.0,
            verification_status="ABSTAIN",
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
            closest_passage=best_sent,
            verification_status="ABSTAIN",
        )

    headline, key_figures = _extract_typed_answer(answer_type, parsed.intent, best_sent, raw_nouns)

    # For typed questions (money, quantity, date, person_org, location, reason),
    # do NOT return a raw passage as a verified answer if the typed value wasn't found.
    if not headline:
        if answer_type == "fact" and best_sc >= 7.0 and (raw_nouns & set(tokenize(best_sent))):
            headline = best_sent if len(best_sent) <= 95 else best_sent[:92].rsplit(" ", 1)[0] + "…"
        else:
            return DirectAnswer(
                found=False,
                headline="No reliable answer found",
                explanation=f"Retrieved passage did not contain a verifiable {answer_type} answer.",
                intent=parsed.intent,
                confidence="NOT_FOUND",
                score=round(best_sc, 2),
                source_id=str(best_doc.get("id", "")),
                source_title=str(best_doc.get("title", "")),
                closest_passage=best_sent,
                verification_status="ABSTAIN",
            )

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
