"""
Lipi Data Gen 4.1 — Document Perception & Structural Reconstruction.
Reconstructs normalized text, headings/sections, embedded pipe/tab tables,
normalized currency values, quantities, dates, identifiers, entities,
and traceable character-offset EvidenceRefs — zero LLMs.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any, Dict, List, Optional, Tuple

from ..analyzer import DATE_RE, MONEY_RE, QTY_RE, _parse_number, split_sentences
from ..engine import normalize_document
from .schema import DocumentRecord, EvidenceRef, StructuredFact, TemporalEvent

_ID_RE = re.compile(r"\b(?:INV|PO|SO|TRK|DSP|REC|EXP|COL|ORD|SKU|LR|CN|BIL|DOC|REF)[-_\s]?\d{1,6}(?:-\d{1,6})?\b", re.IGNORECASE)
_CAP_NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:&|and|[A-Z][a-z]+)){1,3})\b")
_HEADING_RE = re.compile(r"^\s*(?:#{1,4}\s+|([A-Z][A-Za-z0-9\s&/-]{2,50}):\s*$)")
_STATUS_RE = re.compile(r"\b(overdue|unpaid|pending|delayed|held|blocked|paid|received|dispatched|low[- ]stock|below reorder)\b", re.IGNORECASE)
_MONTH_NUM = {
    "jan": "01", "january": "01", "feb": "02", "february": "02",
    "mar": "03", "march": "03", "apr": "04", "april": "04",
    "may": "05", "jun": "06", "june": "06", "jul": "07", "july": "07",
    "aug": "08", "august": "08", "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10", "nov": "11", "november": "11", "dec": "12", "december": "12",
}
_ENTITY_STOP_FIRST = {
    "The", "This", "That", "Total", "Issued", "Payment", "Current", "Previous",
    "Yesterday", "Today", "Scheduled", "Assigned", "Dispatched", "Operating",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Page", "Invoice", "Truck",
    "Outstanding", "Freight", "Warehouse", "Logistics", "Dispatch", "Pending",
    "Custom", "Driver", "Sales", "Report",
}


def _detect_currency_unit(raw: str) -> str:
    r = raw.strip()
    if r.startswith("$") or re.match(r"^USD", r, re.I):
        return "USD"
    if r.startswith("€") or re.match(r"^EUR", r, re.I):
        return "EUR"
    if r.startswith("£") or re.match(r"^GBP", r, re.I):
        return "GBP"
    return "INR"


def _date_sort_key(date_str: str, time_bucket: str) -> str:
    low = date_str.lower()
    m_iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", low)
    if m_iso:
        return f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
    yr_m = re.search(r"\b(20\d{2})\b", low)
    yr = yr_m.group(1) if yr_m else "0000"
    mo = "00"
    for name, num in _MONTH_NUM.items():
        if re.search(rf"\b{name}\b", low):
            mo = num
            break
    day_m = re.search(r"\b([0-2]?\d|3[01])\b", low)
    day = f"{int(day_m.group(1)):02d}" if (day_m and day_m.group(1) != yr) else "01"
    if mo != "00":
        return f"{yr}-{mo}-{day}"
    bucket_order = {"previous_month": "1999-11-01", "yesterday": "1999-12-22", "today": "1999-12-23", "current_month": "1999-12-01"}
    return bucket_order.get(time_bucket, "0000-00-00")


def _extract_embedded_tables(raw_text: str) -> List[str]:
    """Recover pipe-separated tables embedded inside plain/PDF text as CSV strings."""
    tables: List[str] = []
    block: List[List[str]] = []
    for ln in raw_text.splitlines():
        s = ln.strip()
        if "|" in s:
            cols = [c.strip() for c in s.split("|") if c.strip()]
            if len(cols) >= 2 and not all(set(c) <= set("-: ") for c in cols):
                block.append(cols)
                continue
        if len(block) >= 2:
            buf = io.StringIO()
            w = csv.writer(buf)
            width = max(len(r) for r in block)
            for r in block:
                w.writerow(r + [""] * (width - len(r)))
            tables.append(buf.getvalue())
        block = []
    if len(block) >= 2:
        buf = io.StringIO()
        w = csv.writer(buf)
        width = max(len(r) for r in block)
        for r in block:
            w.writerow(r + [""] * (width - len(r)))
        tables.append(buf.getvalue())
    return tables


def _extract_sections(text: str) -> List[Dict[str, str]]:
    sections: List[Dict[str, str]] = []
    cur_heading = "Body"
    cur_lines: List[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if _HEADING_RE.match(s) and len(s) <= 60:
            if cur_lines:
                sections.append({"heading": cur_heading, "text": " ".join(cur_lines)})
                cur_lines = []
            cur_heading = s.lstrip("#").rstrip(":").strip()
        else:
            cur_lines.append(s)
    if cur_lines:
        sections.append({"heading": cur_heading, "text": " ".join(cur_lines)})
    return sections


def _extract_entities(text: str) -> List[str]:
    out: List[str] = []
    seen = set()
    for m in _CAP_NAME_RE.finditer(text):
        cand = m.group(1).strip()
        parts = cand.split()
        while parts and parts[0] in _ENTITY_STOP_FIRST:
            parts.pop(0)
        if len(parts) < 2:
            continue
        cleaned = " ".join(parts)
        key = cleaned.lower()
        if key not in seen and len(cleaned) >= 4:
            seen.add(key)
            out.append(cleaned)
    return out


def perceive_document(raw_doc: Dict[str, Any], idx: int = 0) -> DocumentRecord:
    """
    Transform any raw document dict into a structurally reconstructed DocumentRecord
    containing atomic StructuredFacts, entities, identifiers, events, and provenance.
    """
    norm = normalize_document(raw_doc, idx=idx)
    doc_id = norm["id"]
    title = norm["title"]
    text = norm["text"]
    category = norm.get("category", "")
    time_bucket = norm.get("time_bucket", "")
    date_label = str(raw_doc.get("date") or "")

    embedded_tables = _extract_embedded_tables(text)
    sections = _extract_sections(text)
    combined = f"{title}\n{text}"
    identifiers = list(dict.fromkeys(m.group(0).strip().upper().replace(" ", "-") for m in _ID_RE.finditer(combined)))
    entities = _extract_entities(combined)

    facts: List[StructuredFact] = []
    events: List[TemporalEvent] = []
    sents = split_sentences(text) or ([text] if text else [])
    cursor = 0
    f_idx = 0

    for sent in sents:
        s_clean = sent.strip()
        if not s_clean:
            continue
        start = text.find(s_clean, cursor)
        if start < 0:
            start = max(0, text.find(s_clean))
        end = start + len(s_clean)
        cursor = max(cursor, end)

        sent_ids = list(dict.fromkeys(m.group(0).strip().upper().replace(" ", "-") for m in _ID_RE.finditer(s_clean)))
        sent_ents = _extract_entities(s_clean)
        subject = sent_ids[0] if sent_ids else (sent_ents[0] if sent_ents else title)
        ev = EvidenceRef(
            doc_id=doc_id,
            doc_title=title,
            span_text=s_clean,
            start_char=start,
            end_char=end,
            section=sections[0]["heading"] if sections else "Body",
        )

        # Extract money facts
        for m in MONEY_RE.finditer(s_clean):
            raw_m = m.group(0).strip()
            val = _parse_number(raw_m)
            if val is not None:
                f_idx += 1
                facts.append(
                    StructuredFact(
                        fact_id=f"{doc_id}:f{f_idx}",
                        doc_id=doc_id,
                        fact_type="money",
                        subject=subject,
                        predicate="amount_reported",
                        value_raw=raw_m,
                        value_num=val,
                        unit=_detect_currency_unit(raw_m),
                        date_iso=date_label or None,
                        time_bucket=time_bucket,
                        category=category,
                        entities=sent_ents or entities[:2],
                        identifiers=sent_ids or identifiers[:2],
                        evidence=ev,
                    )
                )

        # Extract quantity facts
        for m in QTY_RE.finditer(s_clean):
            raw_q = m.group(0).strip()
            val_m = re.match(r"([\d,]+(?:\.\d+)?)\s*(.+)", raw_q)
            val_num = _parse_number(val_m.group(1)) if val_m else None
            unit = val_m.group(2).strip().lower() if val_m else ""
            f_idx += 1
            facts.append(
                StructuredFact(
                    fact_id=f"{doc_id}:f{f_idx}",
                    doc_id=doc_id,
                    fact_type="quantity",
                    subject=subject,
                    predicate="quantity_reported",
                    value_raw=raw_q,
                    value_num=val_num,
                    unit=unit,
                    date_iso=date_label or None,
                    time_bucket=time_bucket,
                    category=category,
                    entities=sent_ents or entities[:2],
                    identifiers=sent_ids or identifiers[:2],
                    evidence=ev,
                )
            )

        # Extract status facts
        st_m = _STATUS_RE.search(s_clean)
        if st_m:
            f_idx += 1
            facts.append(
                StructuredFact(
                    fact_id=f"{doc_id}:f{f_idx}",
                    doc_id=doc_id,
                    fact_type="status",
                    subject=subject,
                    predicate="status",
                    value_raw=st_m.group(1).lower(),
                    time_bucket=time_bucket,
                    category=category,
                    entities=sent_ents or entities[:2],
                    identifiers=sent_ids or identifiers[:2],
                    evidence=ev,
                )
            )

        # Extract driver/owner attribution facts
        attr_m = re.search(r"(?i:\b(driver|vendor|customer|supplier|manager)\b)\s*[:\-]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})", s_clean)
        if attr_m:
            role, person = attr_m.group(1).lower(), attr_m.group(2).strip()
            if not re.search(r"\b(?:Depot|Warehouse|Hub|Branch|Plant)\b", person):
                f_idx += 1
                facts.append(
                    StructuredFact(
                        fact_id=f"{doc_id}:f{f_idx}",
                        doc_id=doc_id,
                        fact_type="attribution",
                        subject=subject,
                        predicate=role,
                        value_raw=person,
                        time_bucket=time_bucket,
                        category=category,
                        entities=list(dict.fromkeys(sent_ents + [person])),
                        identifiers=sent_ids or identifiers[:2],
                        evidence=ev,
                    )
                )

        # Extract temporal events
        dt_m = DATE_RE.search(s_clean)
        if dt_m or (not events and (date_label or time_bucket)):
            lbl = dt_m.group(0).strip() if dt_m else (date_label or time_bucket)
            events.append(
                TemporalEvent(
                    event_id=f"{doc_id}:e{len(events) + 1}",
                    doc_id=doc_id,
                    date_label=lbl,
                    sort_key=_date_sort_key(f"{lbl} {title}", time_bucket),
                    summary=s_clean[:160],
                    entities=sent_ents or entities[:2],
                    identifiers=sent_ids or identifiers[:2],
                    evidence=ev,
                )
            )

    missing_fields: List[str] = []
    if not date_label and not any(f.date_iso for f in facts) and not DATE_RE.search(combined):
        missing_fields.append("date")
    if not category:
        missing_fields.append("category")
    if not any(f.fact_type == "money" for f in facts) and category in ("sales_billing", "receivables", "purchases_expenses", "payables"):
        missing_fields.append("monetary_total")

    return DocumentRecord(
        doc_id=doc_id,
        title=title,
        category=category,
        time_bucket=time_bucket,
        date_label=date_label,
        normalized_text=text,
        sections=sections,
        embedded_tables_csv=embedded_tables,
        facts=facts,
        entities=entities,
        identifiers=identifiers,
        events=events,
        missing_fields=missing_fields,
        raw_metadata={k: v for k, v in raw_doc.items() if k not in ("text", "details")},
    )
