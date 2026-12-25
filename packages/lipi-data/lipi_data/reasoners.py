"""
Lipi Data Gen 4.1 (Base) — Specialized Cognitive Reasoners over KnowledgeFabric:
  - MathematicalReasoner (sum, avg, min, max, count, delta)
  - TemporalReasoner (chronological timeline & period-scoped events)
  - ContradictionReasoner (tagged & metadata-free monetary conflicts)
  - GapReasoner (missing dates, categories, monetary totals)
  - EntityReasoner (360° entity facts & evidence)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from lipi_data_mini.fabric import (
    Claim,
    Contradiction,
    EvidenceRef,
    FabricAnswer,
    KnowledgeFabric,
    QueryIR,
    detect_fabric_contradictions,
    verify_claim,
)


def reason_contradictions(fabric: KnowledgeFabric, query_ir: QueryIR) -> FabricAnswer:
    conflicts = detect_fabric_contradictions(fabric, query_ir=query_ir)
    if not conflicts:
        return FabricAnswer(
            found=True,
            headline="No contradictions detected",
            explanation="Scanned structured monetary facts across all indexed documents; no conflicting totals found.",
            verification_label="VERIFIED",
            confidence=0.90,
            query_ir=query_ir,
            contradictions=[],
        )
    ev: List[EvidenceRef] = []
    rows: List[Dict[str, Any]] = []
    for c in conflicts:
        ev.extend(c.evidence)
        for v in c.values:
            rows.append({"Topic": c.topic, "Doc": v["doc_id"], "Reported": v["value"]})
    return FabricAnswer(
        found=True,
        headline=f"{len(conflicts)} contradiction(s) detected",
        explanation=" ".join(c.description for c in conflicts),
        verification_label="CONFLICT",
        confidence=0.92,
        query_ir=query_ir,
        evidence=ev,
        contradictions=conflicts,
        rows=rows,
    )


def reason_gaps(fabric: KnowledgeFabric, query_ir: QueryIR) -> FabricAnswer:
    gaps = fabric.corpus_gaps()
    if not gaps:
        return FabricAnswer(
            found=True,
            headline="No missing fields detected",
            explanation="All indexed documents contain inferred or explicit dates, categories, and expected figures.",
            verification_label="VERIFIED",
            confidence=0.90,
            query_ir=query_ir,
        )
    rows = [
        {"Doc": g["doc_id"], "Title": g["title"][:40], "Missing": ", ".join(g["missing_fields"])}
        for g in gaps
    ]
    return FabricAnswer(
        found=True,
        headline=f"{len(gaps)} document(s) have missing fields",
        explanation="Missing metadata/fields identified across indexed documents: "
        + "; ".join(f"{g['doc_id']} ({', '.join(g['missing_fields'])})" for g in gaps[:6]),
        verification_label="VERIFIED",
        confidence=0.93,
        query_ir=query_ir,
        rows=rows,
        missing_information=[f"{g['doc_id']}: {', '.join(g['missing_fields'])}" for g in gaps],
    )


def reason_timeline(fabric: KnowledgeFabric, query_ir: QueryIR) -> FabricAnswer:
    events = fabric.events
    if not events:
        return FabricAnswer(
            found=False,
            headline="No temporal events found",
            explanation="Indexed documents did not contain dated events or period metadata.",
            verification_label="ABSTAIN",
            confidence=0.0,
            query_ir=query_ir,
        )
    rows = [
        {"Date": e.date_label, "Doc": e.doc_id, "Event": e.summary[:72]}
        for e in events[:12]
    ]
    ev = [e.evidence for e in events[:12] if e.evidence is not None]
    return FabricAnswer(
        found=True,
        headline=f"{len(events)} chronological event(s)",
        explanation=f"Ordered {len(events)} dated event(s) across {len({e.doc_id for e in events})} document(s).",
        verification_label="VERIFIED",
        confidence=0.94,
        query_ir=query_ir,
        evidence=ev,
        rows=rows,
    )


def reason_summary(fabric: KnowledgeFabric, query_ir: QueryIR) -> FabricAnswer:
    money_facts = [f for f in fabric.facts_for_type("money") if f.value_num is not None]
    conflicts = detect_fabric_contradictions(fabric)
    gaps = fabric.corpus_gaps()
    rows: List[Dict[str, Any]] = []
    ev: List[EvidenceRef] = []
    seen_docs = set()
    for f in money_facts:
        if f.doc_id in seen_docs:
            continue
        seen_docs.add(f.doc_id)
        rec = fabric.documents.get(f.doc_id)
        rows.append({
            "Doc": f.doc_id,
            "Category": f.category or "untagged",
            "Amount": f.value_raw,
            "Title": (rec.title if rec else "")[:36],
        })
        if f.evidence:
            ev.append(f.evidence)
    stat = fabric.summary()
    lbl = "CONFLICT" if conflicts else ("VERIFIED" if ev else "FOUND_IN_SOURCE")
    return FabricAnswer(
        found=bool(fabric.documents),
        headline=f"{stat['documents']} docs · {stat['facts']} facts · {len(conflicts)} conflict(s)",
        explanation=(
            f"Knowledge Fabric holds {stat['documents']} documents, {stat['facts']} structured facts, "
            f"{stat['entities']} entities, {stat['edges']} graph edges, {len(conflicts)} contradiction(s), "
            f"and {len(gaps)} document(s) with missing metadata."
        ),
        verification_label=lbl,
        confidence=0.92 if not conflicts else 0.72,
        query_ir=query_ir,
        evidence=ev[:10],
        contradictions=conflicts,
        rows=rows[:10],
        missing_information=[f"{g['doc_id']}: {', '.join(g['missing_fields'])}" for g in gaps[:6]],
    )


def reason_entity_facts(fabric: KnowledgeFabric, query_ir: QueryIR, entity_name: str) -> Optional[FabricAnswer]:
    node = fabric.resolve_entity(entity_name)
    if node is None:
        return None
    facts = fabric.facts_for_entity(entity_name)
    if not facts:
        return None
    ev = [f.evidence for f in facts if f.evidence is not None]
    rows = [
        {"Doc": f.doc_id, "Type": f.fact_type, "Predicate": f.predicate, "Value": f.value_raw}
        for f in facts[:12]
    ]
    claim = Claim(
        statement=f"{node.canonical_name}: {len(facts)} fact(s) across {len(node.doc_ids)} doc(s)",
        headline=f"{node.canonical_name}: {len(facts)} fact(s)",
        claim_type="entity_dossier",
        evidence=ev,
        is_computed=True,
    )
    lbl, conf, _ = verify_claim(claim, query_ir)
    return FabricAnswer(
        found=True,
        headline=claim.headline,
        explanation=f"Resolved entity '{node.canonical_name}' (aliases: {', '.join(node.aliases[:4])}) across documents: {', '.join(node.doc_ids[:6])}.",
        verification_label=lbl,
        confidence=conf,
        query_ir=query_ir,
        evidence=ev[:10],
        rows=rows,
    )


def reason_math_over_facts(fabric: KnowledgeFabric, query_ir: QueryIR) -> Optional[FabricAnswer]:
    """Perform deterministic SUM/AVG/MIN/MAX/COUNT over Knowledge Fabric monetary facts."""
    if query_ir.aggregation not in ("sum", "avg", "min", "max", "count"):
        return None
    facts = [f for f in fabric.facts_for_type("money") if f.value_num is not None]
    if not facts:
        return None

    # Scope by required entities or IDs if specified
    scoped = facts
    if query_ir.required_ids:
        rk_list = [r.lower().replace("-", "").replace(" ", "") for r in query_ir.required_ids]
        scoped = [
            f for f in scoped
            if any(rk in "".join(f.identifiers).lower().replace("-", "") for rk in rk_list)
        ]
    if query_ir.required_entities and not query_ir.has_negation:
        scoped = [
            f for f in scoped
            if any(ent.lower() in f"{' '.join(f.entities)} {f.evidence.span_text if f.evidence else ''}".lower() for ent in query_ir.required_entities)
        ]
    if query_ir.has_negation and query_ir.negated_phrase:
        neg = query_ir.negated_phrase.lower()
        scoped = [
            f for f in scoped
            if neg not in f"{' '.join(f.entities)} {f.evidence.span_text if f.evidence else ''}".lower()
        ]
    if not scoped:
        return None

    vals = [f.value_num for f in scoped if f.value_num is not None]
    if not vals:
        return None
    agg = query_ir.aggregation
    if agg == "count":
        result_val = float(len(vals))
        hl = f"{len(vals)}"
        formula = f"COUNT({len(vals)} matching monetary fact(s))"
    elif agg == "sum":
        result_val = sum(vals)
        hl = f"₹{result_val:,.0f}" if abs(result_val - round(result_val)) < 1e-6 else f"₹{result_val:,.2f}"
        formula = " + ".join(f.value_raw for f in scoped[:6])
    elif agg == "avg":
        result_val = sum(vals) / len(vals)
        hl = f"₹{result_val:,.2f}"
        formula = f"SUM({len(vals)} values) / {len(vals)}"
    elif agg == "max":
        best_f = max(scoped, key=lambda x: x.value_num or 0)
        hl = f"{best_f.subject} ({best_f.value_raw})"
        formula = f"MAX across {len(vals)} facts"
    else:
        best_f = min(scoped, key=lambda x: x.value_num or 0)
        hl = f"{best_f.subject} ({best_f.value_raw})"
        formula = f"MIN across {len(vals)} facts"

    ev = [f.evidence for f in scoped[:10] if f.evidence is not None]
    conflicts = detect_fabric_contradictions(fabric, query_ir=query_ir)
    claim = Claim(
        statement=f"{agg.upper()} = {hl}",
        headline=hl,
        claim_type=agg,
        evidence=ev,
        is_computed=True,
        computation_formula=formula,
    )
    lbl, conf, _ = verify_claim(claim, query_ir, contradictions=conflicts)
    return FabricAnswer(
        found=True,
        headline=hl,
        explanation=f"Computed {agg.upper()} across {len(vals)} structured fact(s): {formula}.",
        verification_label=lbl,
        confidence=conf,
        query_ir=query_ir,
        evidence=ev,
        contradictions=conflicts,
        computation=formula,
    )
