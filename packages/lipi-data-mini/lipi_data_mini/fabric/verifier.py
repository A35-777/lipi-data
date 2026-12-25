"""
Lipi Data Gen 4.1 — Independent Evidence-First Verifier & Contradiction Analyzer.
Verifies candidate claims against explicit EvidenceRefs, QueryIR constraints,
and cross-document monetary/factual contradictions (both tagged & untagged).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from .knowledge_fabric import KnowledgeFabric
from .schema import Claim, Contradiction, EvidenceRef, QueryIR, StructuredFact


def _norm_span(text: str) -> str:
    s = re.sub(r"(?:rs\.?|inr)", "₹", text.lower(), flags=re.IGNORECASE)
    return re.sub(r"[,\s]+", "", s)


def detect_fabric_contradictions(
    fabric: KnowledgeFabric,
    query_ir: QueryIR | None = None,
) -> List[Contradiction]:
    """
    Scan structured monetary facts across documents in the Knowledge Fabric
    and detect contradictions both WITH metadata (category + time_bucket)
    and WITHOUT metadata (shared topic/entity/title tokens).
    """
    money_facts = fabric.facts_for_type("money")
    if len(money_facts) < 2:
        return []

    # Take primary (largest) monetary fact per document to avoid comparing line-item breakdowns against totals
    primary_by_doc: Dict[str, StructuredFact] = {}
    for f in money_facts:
        if f.value_num is None or f.value_num <= 0:
            continue
        prev = primary_by_doc.get(f.doc_id)
        if prev is None or (f.value_num > (prev.value_num or 0)):
            primary_by_doc[f.doc_id] = f

    if len(primary_by_doc) < 2:
        return []

    # Optional scoping to query terms when called from a specific query
    docs_pool = list(primary_by_doc.values())
    if query_ir and query_ir.content_terms:
        qt = set(query_ir.content_terms)
        scoped = []
        for f in docs_pool:
            rec = fabric.documents.get(f.doc_id)
            blob = f"{rec.title if rec else ''} {f.evidence.span_text if f.evidence else ''}".lower()
            if any(t in blob for t in qt if len(t) >= 3):
                scoped.append(f)
        if len(scoped) >= 2:
            docs_pool = scoped

    groups: Dict[Tuple[str, str], List[StructuredFact]] = {}
    for f in docs_pool:
        key = (f.category or "untagged", f.time_bucket or "untagged")
        groups.setdefault(key, []).append(f)

    contradictions: List[Contradiction] = []
    c_idx = 0
    for (cat, tb), items in groups.items():
        if len(items) < 2:
            continue
        vals = [f.value_num for f in items if f.value_num is not None]
        if len({round(v, 2) for v in vals}) < 2:
            continue
        hi, lo = max(vals), min(vals)
        if abs(hi - lo) / max(1.0, hi) <= 0.01:
            continue
        # For untagged pairs, ensure they share at least one meaningful word in their evidence/title
        if cat == "untagged":
            r0 = fabric.documents.get(items[0].doc_id)
            r1 = fabric.documents.get(items[1].doc_id)
            t0 = set(re.findall(r"[a-z]{4,}", f"{r0.title if r0 else ''} {items[0].evidence.span_text if items[0].evidence else ''}".lower()))
            t1 = set(re.findall(r"[a-z]{4,}", f"{r1.title if r1 else ''} {items[1].evidence.span_text if items[1].evidence else ''}".lower()))
            if not (t0 & t1):
                continue

        c_idx += 1
        vals_info = [
            {
                "doc_id": f.doc_id,
                "title": f.evidence.doc_title if f.evidence else f.doc_id,
                "value": f.value_raw,
            }
            for f in items
        ]
        ev_refs: List[EvidenceRef] = [f.evidence for f in items if f.evidence is not None]
        summary = " vs ".join(f"{v['doc_id']}={v['value']}" for v in vals_info)
        contradictions.append(
            Contradiction(
                contradiction_id=f"CONF-{c_idx}",
                topic=f"{cat} ({tb})",
                severity="HIGH" if abs(hi - lo) / max(1.0, hi) > 0.15 else "MEDIUM",
                description=f"Conflicting monetary totals detected for {cat} ({tb}): {summary}.",
                values=vals_info,
                evidence=ev_refs,
            )
        )
    return contradictions


def verify_claim(
    claim: Claim,
    query_ir: QueryIR,
    contradictions: List[Contradiction] | None = None,
) -> Tuple[str, float, bool]:
    """
    Independently verify a candidate Claim against its EvidenceRefs, QueryIR
    constraints, and detected contradictions.

    Returns: (label, calibrated_confidence, grounded)
    Labels: VERIFIED | SUPPORTED_INCOMPLETE | CONFLICT | FOUND_IN_SOURCE | ABSTAIN
    """
    if not claim.headline or claim.headline.lower().startswith("no reliable") or claim.missing_constraints:
        return ("ABSTAIN", 0.0, False)

    if contradictions:
        return ("CONFLICT", 0.42, bool(claim.evidence))

    if claim.is_computed:
        if claim.evidence:
            return ("VERIFIED", 0.96, True)
        return ("SUPPORTED_INCOMPLETE", 0.65, False)

    h_norm = _norm_span(re.sub(r"[,.;:\s]+$", "", claim.headline))
    grounded = any(
        h_norm and (h_norm in _norm_span(ev.span_text) or claim.headline.lower() in ev.span_text.lower())
        for ev in claim.evidence
    )
    if not grounded:
        return ("ABSTAIN", 0.15, False)

    # Ensure required IDs appear in at least one evidence span or doc title
    for req_id in query_ir.required_ids:
        rk = re.sub(r"[-_\s]+", "", req_id.lower())
        if not any(rk in re.sub(r"[-_\s]+", "", f"{ev.doc_id} {ev.doc_title} {ev.span_text}".lower()) for ev in claim.evidence):
            return ("ABSTAIN", 0.1, False)

    score_norm = min(1.0, max(0.0, claim.raw_score / 20.0))
    conf = round(min(0.98, max(0.35, score_norm * 0.65 + 0.30)), 3)
    if conf >= 0.75:
        return ("VERIFIED", conf, True)
    return ("FOUND_IN_SOURCE", conf, True)
