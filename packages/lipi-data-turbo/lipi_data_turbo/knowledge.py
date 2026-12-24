"""
lipi-data-turbo (Gen 4 Flagship) — Automatic Cross-Document Entity Knowledge Graph
& Chronological Event Timeline.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from lipi_data_mini.analyzer import DATE_RE, MONEY_RE, QTY_RE, split_sentences

# Entity extractors: IDs (INV-882, PO-4410, TRK-104), SKUs (Resin-B, Cement Grade A), Capitalized Orgs
_RE_ID = re.compile(r"\b(?:INV|PO|TRK|DSP|REC|EXP|SKU|SO|ORD)-\d{2,6}(?:-\d+)?\b", re.IGNORECASE)
_RE_SKU = re.compile(r"\b(?:Polymer\s+Resin-[A-Z]|Resin-[A-Z]|Cement\s+Grade\s+[A-Z]|Packaging\s+Rolls)\b", re.IGNORECASE)
_RE_ORG = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
)
_ORG_STOP = {
    "Total Operating", "Current Month", "Previous Month", "Current Inventory",
    "Yesterday Dispatch", "Today Dispatch", "Recent Payments", "Incoming Purchase",
    "Purchase Orders", "Warehouse Stock", "Overdue Payments", "Dispatch Records",
    "Dispatch Schedule", "Outstanding Receivables", "Monthly Expenses", "Top Route",
    "Morning Slot", "Afternoon Slot", "Low Stock", "Next Restock", "Zero Transit",
    "Gurgaon Warehouse", "Noida Depot", "Faridabad Plant", "Manesar Hub",
    "Delhi Ncr", "Polymer Resin", "Cement Grade", "Packaging Rolls",
}


def _parse_sort_date(raw: str) -> Optional[str]:
    """Convert common date strings into ISO YYYY-MM-DD for timeline sorting."""
    raw = raw.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", raw):
        return raw
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%b %d", "%B %d"):
        try:
            dt = datetime.strptime(raw.replace("  ", " "), fmt)
            yr = dt.year if dt.year != 1900 else 2026
            return f"{yr:04d}-{dt.month:02d}-{dt.day:02d}"
        except ValueError:
            continue
    return None


@dataclass
class EntityDossier:
    entity: str
    found: bool
    doc_count: int
    fact_count: int
    facts: List[Dict[str, Any]] = field(default_factory=list)
    money_values: List[str] = field(default_factory=list)
    quantities: List[str] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    linked_ids: List[str] = field(default_factory=list)

    def summary(self) -> str:
        if not self.found:
            return f"No linked records found for '{self.entity}'."
        parts = [f"Found {self.fact_count} fact(s) across {self.doc_count} document(s) for {self.entity}."]
        if self.money_values:
            parts.append(f"Amounts: {', '.join(self.money_values[:4])}.")
        if self.quantities:
            parts.append(f"Quantities: {', '.join(self.quantities[:4])}.")
        if self.dates:
            parts.append(f"Dates: {', '.join(self.dates[:4])}.")
        return " ".join(parts)


class KnowledgeGraph:
    """Automatic entity/ID/SKU/date/metric cross-document graph."""

    def __init__(self) -> None:
        self.entities: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.canonical_names: Dict[str, str] = {}
        self.events: List[Dict[str, Any]] = []

    def build(self, docs: List[Dict[str, Any]]) -> None:
        self.entities = defaultdict(list)
        self.canonical_names = {}
        self.events = []

        for doc in docs:
            doc_id = str(doc.get("id", ""))
            title = str(doc.get("title", ""))
            text = str(doc.get("text", ""))
            doc_date = str(doc.get("date", ""))
            sents = split_sentences(f"{title}. {text}") or [text]

            if doc_date:
                iso = _parse_sort_date(doc_date)
                if iso:
                    self.events.append(
                        {"date": iso, "doc_id": doc_id, "title": title, "summary": sents[0][:140]}
                    )

            for sent in sents:
                found_keys: Set[Tuple[str, str]] = set()
                for m in _RE_ID.finditer(sent):
                    val = m.group(0).upper()
                    found_keys.add((val.lower(), val))
                for m in _RE_SKU.finditer(sent):
                    val = m.group(0).strip()
                    found_keys.add((val.lower(), val))
                for m in _RE_ORG.finditer(sent):
                    val = m.group(1).strip()
                    if val not in _ORG_STOP and not any(val.startswith(s.split()[0]) for s in ("Month", "Year", "Total", "Current", "Previous", "Next", "Zero", "Low")):
                        found_keys.add((val.lower(), val))

                if not found_keys:
                    continue

                money = [m.group(0).strip() for m in MONEY_RE.finditer(sent)]
                qty = [m.group(0).strip() for m in QTY_RE.finditer(sent)]
                dates = [m.group(0).strip() for m in DATE_RE.finditer(sent)]
                ids = [m.group(0).upper() for m in _RE_ID.finditer(sent)]

                # Add inline dated events
                for d in dates:
                    iso = _parse_sort_date(d)
                    if iso:
                        self.events.append(
                            {"date": iso, "doc_id": doc_id, "title": title, "summary": sent[:140]}
                        )

                rec = {
                    "doc_id": doc_id,
                    "title": title,
                    "fact": sent,
                    "money": money,
                    "qty": qty,
                    "dates": dates,
                    "ids": ids,
                }
                for key, display in found_keys:
                    self.canonical_names.setdefault(key, display)
                    self.entities[key].append(rec)

        # Deduplicate & sort chronological timeline
        seen_ev: Set[Tuple[str, str, str]] = set()
        deduped = []
        for ev in sorted(self.events, key=lambda x: x["date"]):
            sig = (ev["date"], ev["doc_id"], ev["summary"][:60])
            if sig not in seen_ev:
                seen_ev.add(sig)
                deduped.append(ev)
        self.events = deduped

    def dossier(self, entity_query: str) -> EntityDossier:
        """Return a 360-degree cross-document dossier for an entity, SKU, or ID."""
        ql = entity_query.strip().lower()
        if not ql:
            return EntityDossier(entity=entity_query, found=False, doc_count=0, fact_count=0)

        matched_facts: List[Dict[str, Any]] = []
        seen_facts: Set[Tuple[str, str]] = set()
        canon = entity_query.strip()

        for key, recs in self.entities.items():
            if ql == key or ql in key or (len(key) >= 4 and key in ql):
                canon = self.canonical_names.get(key, canon)
                for r in recs:
                    sig = (r["doc_id"], r["fact"])
                    if sig not in seen_facts:
                        seen_facts.add(sig)
                        matched_facts.append(r)

        if not matched_facts:
            return EntityDossier(entity=entity_query, found=False, doc_count=0, fact_count=0)

        docs = {f["doc_id"] for f in matched_facts}
        money = list(dict.fromkeys(m for f in matched_facts for m in f["money"]))
        qty = list(dict.fromkeys(q for f in matched_facts for q in f["qty"]))
        dates = list(dict.fromkeys(d for f in matched_facts for d in f["dates"]))
        ids = list(dict.fromkeys(i for f in matched_facts for i in f["ids"]))

        return EntityDossier(
            entity=canon,
            found=True,
            doc_count=len(docs),
            fact_count=len(matched_facts),
            facts=matched_facts,
            money_values=money,
            quantities=qty,
            dates=dates,
            linked_ids=ids,
        )

    def timeline(self, limit: int = 12) -> List[Dict[str, Any]]:
        return self.events[:limit]
