"""
lipi-data-turbo (Gen 4 Flagship) — Multi-Hop Query Decomposer & Reasoning Planner.
Detects:
  - Entity 360° dossier requests ("everything about X", "X ke baare mein sab")
  - Chronological timeline requests ("timeline", "history", "chronology")
  - Cross-document arithmetic ("net cashflow", "net balance", "cash left")
  - Compound multi-part queries ("Kal kitne bags nikle aur kitna maal bacha hai?")
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

_RE_DOSSIER = re.compile(
    r"(?:everything about|all about|details about|dossier for|profile of|about)\s+([A-Za-z0-9\s-]{3,40})",
    re.IGNORECASE,
)
_RE_DOSSIER_HI = re.compile(
    r"([A-Za-z0-9\s-]{3,35})\s+ke\s+baare\s+mein",
    re.IGNORECASE,
)
_RE_SPLIT_COMPOUND = re.compile(r"\s+(?:and|aur|also|plus|&|तथा|और)\s+", re.IGNORECASE)


@dataclass
class QueryPlan:
    mode: str                 # single | dossier | timeline | net_cash | compound
    target_entity: Optional[str] = None
    sub_queries: List[str] = field(default_factory=list)


def plan_query(query: str) -> QueryPlan:
    q = query.strip()
    ql = q.lower()

    # 1. Chronological timeline
    if any(w in ql for w in ("timeline", "chronology", "chronological", "event log", "history of events")):
        return QueryPlan(mode="timeline")

    # 2. Cross-document Entity 360° Dossier
    m = _RE_DOSSIER.search(q)
    if m:
        ent = re.sub(r"[?!.,]+$", "", m.group(1)).strip()
        return QueryPlan(mode="dossier", target_entity=ent)
    m2 = _RE_DOSSIER_HI.search(q)
    if m2:
        ent = re.sub(r"[?!.,]+$", "", m2.group(1)).strip()
        return QueryPlan(mode="dossier", target_entity=ent)

    # 3. Cross-doc arithmetic synthesis (net cashflow = collected - expenses)
    if any(p in ql for p in ("net cash", "cashflow", "cash flow", "net balance", "cash left", "collected minus expenses", "net position")):
        return QueryPlan(mode="net_cash")

    # 4. Compound multi-part question (skip comparisons like "nov vs dec")
    if " vs " not in ql and "compare" not in ql:
        parts = [p.strip(" ?!") for p in _RE_SPLIT_COMPOUND.split(q) if len(p.strip()) >= 5]
        # Only decompose if at least 2 parts look like real questions/intents (not "Freight and Diesel")
        if len(parts) >= 2 and sum(
            1
            for p in parts
            if any(
                w in p.lower()
                for w in ("kitna", "kitne", "how", "what", "when", "kal", "aaj", "pichle", "payment", "kharcha", "maal", "bags", "stock", "expense", "dispatch", "gst", "leave")
            )
        ) >= 2:
            return QueryPlan(mode="compound", sub_queries=parts[:4])

    return QueryPlan(mode="single", sub_queries=[q])
