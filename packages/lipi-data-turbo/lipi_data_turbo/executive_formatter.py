"""
lipi-data-turbo (Gen 4 Flagship) — Executive Output Composer & Renderer.
Turns raw answers into crisp, executive-ready structured briefs with:
  • Direct Headline + Clean Narrative Synthesis
  • Verification Badge + Grounding Audit + Risk/Conflict Callouts
  • Structured Mini-Table / Breakdown
  • Smart Contextual Follow-Up Suggestions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ExecutiveOutput:
    headline: str
    narrative: str
    verification_badge: str
    grounded: bool
    source_citation: str
    warnings: List[str] = field(default_factory=list)
    table_text: str = ""
    follow_ups: List[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"╔══ ANSWER [{self.verification_badge}] ══════════════════════════════════",
            f"║  {self.headline}",
            f"║  {self.narrative}",
        ]
        if self.warnings:
            lines.append("║")
            for w in self.warnings:
                lines.append(f"║  ⚠ {w}")
        if self.table_text:
            lines.append("║")
            for row in self.table_text.splitlines():
                lines.append(f"║  {row}")
        if self.source_citation:
            lines.append("║")
            lines.append(f"║  Source: {self.source_citation}")
        if self.follow_ups:
            lines.append(f"║  Next:   {'  |  '.join(self.follow_ups[:3])}")
        lines.append("╚" + "═" * 62)
        return "\n".join(lines)


def suggest_follow_ups(intent: str, entity: Optional[str], doc_type: str = "") -> List[str]:
    if entity:
        return [
            f"Everything about {entity}",
            f"How many days overdue is {entity}?",
        ]
    if intent in ("money", "expenses"):
        return [
            "Compare previous month vs current month expenses",
            "List breakdown of expenses",
            "What is our net cash position?",
        ]
    if intent in ("quantity", "dispatch"):
        return [
            "Today's dispatch schedule",
            "Kitna maal bacha hai?",
            "Show timeline of events",
        ]
    if doc_type == "inventory_report":
        return ["Everything about Polymer Resin-B", "When is the next restock?"]
    return [
        "What is our net cash position?",
        "Any urgent risks or alerts?",
        "Show timeline of events",
    ]


def build_executive_output(
    headline: str,
    explanation: str,
    verify_label: str,
    calibrated_conf: float,
    grounded: bool,
    source_id: str,
    source_title: str,
    conflicts: List[str],
    table_text: str,
    intent: str,
    entity: Optional[str] = None,
    has_negation: bool = False,
    used_context_entity: Optional[str] = None,
) -> ExecutiveOutput:
    badge = f"{verify_label} · {int(round(calibrated_conf * 100))}%"
    if used_context_entity:
        narrative = f"[Follow-up on {used_context_entity}] {explanation}"
    else:
        narrative = explanation
    warnings = list(conflicts)
    if has_negation and verify_label not in ("ABSTAIN", "VERIFIED"):
        warnings.append("Negation detected in query — verify exclusion criteria manually.")
    citation = f"{source_id} — {source_title}" if source_id else ""
    return ExecutiveOutput(
        headline=headline,
        narrative=narrative,
        verification_badge=badge,
        grounded=grounded,
        source_citation=citation,
        warnings=warnings,
        table_text=table_text,
        follow_ups=suggest_follow_ups(intent, entity),
    )
