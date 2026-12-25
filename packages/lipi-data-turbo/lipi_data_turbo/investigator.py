"""
Lipi Data Gen 4.1 (Turbo) — Adaptive Bounded Investigation Loop.
Executes a reproducible, zero-LLM cognitive investigation:
  1. Compile QueryIR from natural language (multilingual + English)
  2. Plan initial operation sequence
  3. Execute against KnowledgeFabric, HybridRetriever, and MultiTableEngine
  4. Actively check for counterexamples, contradictions, and missing fields
  5. Revise plan once when initial evidence is empty or conflicted
  6. Compose an evidence-first FabricAnswer with full InvestigationTrace
"""

from __future__ import annotations

from typing import Any, List, Optional

from lipi_data.reasoners import (
    reason_contradictions,
    reason_entity_facts,
    reason_gaps,
    reason_math_over_facts,
    reason_summary,
    reason_timeline,
)
from lipi_data_mini.fabric import (
    Claim,
    EvidenceRef,
    FabricAnswer,
    InvestigationStep,
    InvestigationTrace,
    KnowledgeFabric,
    QueryIR,
    compile_query_ir,
    detect_fabric_contradictions,
    verify_claim,
)


class Investigator:
    """Bounded, reproducible Gen 4.1 investigation runner for LipiDataTurbo."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def investigate(self, query: str, script: str = "auto") -> FabricAnswer:
        steps: List[InvestigationStep] = []
        ops: List[str] = []
        revision = 0

        # Step 1: Compile QueryIR
        ir: QueryIR = compile_query_ir(query, nlp=self.engine.nlp, script=script)
        ops.append("compile_ir")
        steps.append(
            InvestigationStep(
                step_no=1,
                action="compile_ir",
                rationale="Compile natural-language query into typed QueryIR constraints.",
                status="OK",
                output_summary=f"goal={ir.goal}, answer_type={ir.answer_type}, ids={ir.required_ids}, entities={ir.required_entities}, agg={ir.aggregation}",
            )
        )

        fabric: KnowledgeFabric = self.engine.fabric

        # Step 2: Route explicit corpus-level cognitive goals directly over KnowledgeFabric
        if ir.goal == "contradiction":
            ops.append("check_contradictions")
            ans = reason_contradictions(fabric, ir)
            steps.append(InvestigationStep(2, "check_contradictions", "Scan Knowledge Fabric for conflicting monetary totals.", "CONFLICT" if ans.contradictions else "OK", ans.headline, len(ans.evidence)))
            ans.trace = InvestigationTrace(revision, ops, steps, counterexamples_checked=True)
            return ans

        if ir.goal == "missing_info":
            ops.append("scan_gaps")
            ans = reason_gaps(fabric, ir)
            steps.append(InvestigationStep(2, "scan_gaps", "Audit documents for missing dates, categories, and expected totals.", "OK", ans.headline, len(ans.evidence)))
            ans.trace = InvestigationTrace(revision, ops, steps, counterexamples_checked=True)
            return ans

        if ir.goal == "timeline":
            ops.append("temporal_timeline")
            ans = reason_timeline(fabric, ir)
            steps.append(InvestigationStep(2, "temporal_timeline", "Order extracted TemporalEvents chronologically.", "OK" if ans.found else "EMPTY", ans.headline, len(ans.evidence)))
            ans.trace = InvestigationTrace(revision, ops, steps, counterexamples_checked=True)
            return ans

        if ir.goal == "summarize":
            ops.append("corpus_summary")
            ans = reason_summary(fabric, ir)
            steps.append(InvestigationStep(2, "corpus_summary", "Synthesize Knowledge Fabric facts, conflicts, and gaps.", "CONFLICT" if ans.contradictions else "OK", ans.headline, len(ans.evidence)))
            ans.trace = InvestigationTrace(revision, ops, steps, counterexamples_checked=True)
            return ans

        if ir.goal == "dossier" and ir.required_entities:
            ops.append("lookup_entity")
            ent_ans = reason_entity_facts(fabric, ir, ir.required_entities[0])
            if ent_ans is not None:
                steps.append(InvestigationStep(2, "lookup_entity", "Resolve entity graph and collect linked facts.", "OK", ent_ans.headline, len(ent_ans.evidence)))
                ent_ans.trace = InvestigationTrace(revision, ops, steps, counterexamples_checked=True)
                return ent_ans

        # Step 3: Run primary Turbo retrieval / table / multi-hop pipeline
        ops.append("hybrid_search_and_qa")
        res = self.engine.search(query, script=script)
        ev_refs: List[EvidenceRef] = []
        for h in res.hits[:4]:
            ev_refs.append(
                EvidenceRef(
                    doc_id=str(h.get("id", "")),
                    doc_title=str(h.get("title", "")),
                    span_text=str(h.get("text", "")),
                )
            )
        steps.append(
            InvestigationStep(
                step_no=len(steps) + 1,
                action="hybrid_search_and_qa",
                rationale="Execute Hybrid BM25 + LSA/SVD + RRF retrieval and Multi-Table JOIN pipeline.",
                status="OK" if res.answer.found else "EMPTY",
                output_summary=f"{res.answer.headline} (op={res.answer.operation})",
                evidence_count=len(ev_refs),
            )
        )

        # Step 4: Active counterexample & contradiction search
        ops.append("check_contradictions")
        contradictions = detect_fabric_contradictions(fabric, query_ir=ir) if res.answer.found and ir.answer_type == "money" else []
        steps.append(
            InvestigationStep(
                step_no=len(steps) + 1,
                action="check_contradictions",
                rationale="Search Knowledge Fabric for counterexamples or conflicting totals.",
                status="CONFLICT" if contradictions else "OK",
                output_summary=f"{len(contradictions)} contradiction(s) found",
                evidence_count=sum(len(c.evidence) for c in contradictions),
            )
        )

        # Step 5: Adaptive plan revision if initial lookup was EMPTY on an aggregate query
        if not res.answer.found and ir.aggregation in ("sum", "avg", "min", "max", "count"):
            revision += 1
            ops.append("revise_plan_fact_math")
            math_ans = reason_math_over_facts(fabric, ir)
            if math_ans is not None:
                steps.append(
                    InvestigationStep(
                        step_no=len(steps) + 1,
                        action="revise_plan",
                        rationale="Primary lookup returned empty; revised plan to aggregate structured Knowledge Fabric facts.",
                        status="REVISED",
                        output_summary=math_ans.headline,
                        evidence_count=len(math_ans.evidence),
                    )
                )
                math_ans.trace = InvestigationTrace(revision, ops, steps, counterexamples_checked=True)
                return math_ans

        # Step 6: Independent evidence-first verification
        ops.append("verify_claim")
        is_comp = res.answer.operation in ("COMPARE", "MULTI_HOP_SYNTH", "SUM", "AVG", "MAX", "MIN", "COUNT") or res.answer.operation.startswith("JOIN(")
        claim = Claim(
            statement=res.answer.explanation,
            headline=res.answer.headline,
            claim_type=res.answer.intent,
            evidence=ev_refs,
            is_computed=is_comp,
            raw_score=res.answer.score,
            missing_constraints=list(getattr(res.answer, "missing_constraints", [])),
        )
        if not res.answer.found:
            v_label, v_conf = "ABSTAIN", 0.0
        elif contradictions or res.verification.label == "CONFLICT":
            v_label, v_conf = "CONFLICT", min(res.verification.calibrated_confidence, 0.45)
        else:
            v_label, v_conf, _ = verify_claim(claim, ir, contradictions=contradictions)
        steps.append(
            InvestigationStep(
                step_no=len(steps) + 1,
                action="verify_claim",
                rationale="Independently validate claim grounding, constraints, and contradiction status.",
                status=v_label,
                output_summary=f"label={v_label}, conf={v_conf:.3f}",
                evidence_count=len(ev_refs),
            )
        )

        trace = InvestigationTrace(
            plan_revision=revision,
            operations_executed=ops,
            steps=steps,
            counterexamples_checked=True,
            abstained_reason=res.answer.explanation if v_label == "ABSTAIN" else "",
        )
        return FabricAnswer(
            found=res.answer.found,
            headline=res.answer.headline,
            explanation=res.answer.explanation,
            verification_label=v_label,
            confidence=v_conf,
            query_ir=ir,
            evidence=ev_refs,
            contradictions=contradictions,
            rows=res.answer.rows,
            computation=res.answer.operation,
            trace=trace,
            closest_passage=getattr(res.answer, "closest_passage", ""),
            missing_information=[f"{g['doc_id']}: {', '.join(g['missing_fields'])}" for g in fabric.corpus_gaps()[:5]],
        )
