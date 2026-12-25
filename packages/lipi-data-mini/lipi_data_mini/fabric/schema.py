"""
Lipi Data Gen 4.1 — Shared Typed Representations for the Knowledge Fabric.
All cognitive stages communicate exclusively through these dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EvidenceRef:
    """Traceable provenance pointer back to an exact source span."""
    doc_id: str
    doc_title: str
    span_text: str
    start_char: int = 0
    end_char: int = 0
    section: str = ""
    table_name: str = ""
    row_index: Optional[int] = None


@dataclass
class StructuredFact:
    """Atomic, typed fact extracted during document perception."""
    fact_id: str
    doc_id: str
    fact_type: str               # money | quantity | date | status | attribution | relation | table_row
    subject: str
    predicate: str
    value_raw: str
    value_num: Optional[float] = None
    unit: str = ""               # INR | USD | EUR | GBP | bags | units | tons | drums | days | ...
    date_iso: Optional[str] = None
    time_bucket: str = ""
    category: str = ""
    entities: List[str] = field(default_factory=list)
    identifiers: List[str] = field(default_factory=list)
    evidence: Optional[EvidenceRef] = None


@dataclass
class EntityNode:
    """Canonical entity resolved across documents, aliases, and minor typos."""
    entity_id: str
    canonical_name: str
    entity_type: str = "org_or_item"  # org | person | location | id_ref | unknown
    aliases: List[str] = field(default_factory=list)
    doc_ids: List[str] = field(default_factory=list)
    fact_ids: List[str] = field(default_factory=list)


@dataclass
class RelationEdge:
    """Directed edge in the Knowledge Fabric graph."""
    src_id: str
    relation: str
    dst_id: str
    doc_id: str
    evidence_text: str = ""


@dataclass
class TemporalEvent:
    """Chronologically indexed event linked to source evidence."""
    event_id: str
    doc_id: str
    date_label: str
    sort_key: str               # YYYY-MM-DD or YYYY-MM or bucket key
    summary: str
    entities: List[str] = field(default_factory=list)
    identifiers: List[str] = field(default_factory=list)
    evidence: Optional[EvidenceRef] = None


@dataclass
class DocumentRecord:
    """Reconstructed perception output for a single document."""
    doc_id: str
    title: str
    category: str
    time_bucket: str
    date_label: str
    normalized_text: str
    sections: List[Dict[str, str]] = field(default_factory=list)
    embedded_tables_csv: List[str] = field(default_factory=list)
    facts: List[StructuredFact] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    identifiers: List[str] = field(default_factory=list)
    events: List[TemporalEvent] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryIR:
    """Structured Intermediate Representation compiled from a natural-language query."""
    raw_query: str
    goal: str                    # lookup | aggregate | compare | list | timeline | dossier | contradiction | missing_info | summarize
    answer_type: str             # money | quantity | date | person_org | location | reason | fact
    concepts: List[str] = field(default_factory=list)
    required_ids: List[str] = field(default_factory=list)
    required_entities: List[str] = field(default_factory=list)
    required_years: List[str] = field(default_factory=list)
    required_months: List[str] = field(default_factory=list)
    time_period: Optional[str] = None
    has_negation: bool = False
    negated_phrase: Optional[str] = None
    numeric_predicate: Optional[Dict[str, Any]] = None  # {"op": ">", "value": 50000}
    aggregation: Optional[str] = None                   # sum | avg | min | max | count | group_by
    group_by_hint: Optional[str] = None
    raw_tokens: List[str] = field(default_factory=list)
    content_terms: List[str] = field(default_factory=list)
    expanded_terms: List[str] = field(default_factory=list)
    language: str = "auto"
    script: str = "auto"


@dataclass
class Claim:
    """A single candidate conclusion backed by explicit evidence."""
    statement: str
    headline: str
    claim_type: str
    evidence: List[EvidenceRef] = field(default_factory=list)
    is_computed: bool = False
    computation_formula: str = ""
    raw_score: float = 0.0
    missing_constraints: List[str] = field(default_factory=list)


@dataclass
class Contradiction:
    """Detected numeric or factual conflict across documents."""
    contradiction_id: str
    topic: str
    severity: str                # HIGH | MEDIUM
    description: str
    values: List[Dict[str, str]] = field(default_factory=list)
    evidence: List[EvidenceRef] = field(default_factory=list)


@dataclass
class InvestigationStep:
    """Single logged step inside the bounded Gen 4.1 investigation loop."""
    step_no: int
    action: str                  # compile_ir | lookup_entity | query_table | compute_math | check_contradictions | revise_plan | verify_claim
    rationale: str
    status: str                  # OK | EMPTY | CONFLICT | REVISED | ABSTAIN
    output_summary: str
    evidence_count: int = 0


@dataclass
class InvestigationTrace:
    """Full reproducible trace of a Gen 4.1 investigation."""
    plan_revision: int
    operations_executed: List[str] = field(default_factory=list)
    steps: List[InvestigationStep] = field(default_factory=list)
    counterexamples_checked: bool = False
    abstained_reason: str = ""


@dataclass
class FabricAnswer:
    """Evidence-first verified answer returned by Gen 4.1 investigation engines."""
    found: bool
    headline: str
    explanation: str
    verification_label: str      # VERIFIED | SUPPORTED_INCOMPLETE | CONFLICT | FOUND_IN_SOURCE | ABSTAIN
    confidence: float            # 0.0 - 1.0 calibrated
    query_ir: QueryIR
    evidence: List[EvidenceRef] = field(default_factory=list)
    contradictions: List[Contradiction] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    computation: str = ""
    trace: Optional[InvestigationTrace] = None
    closest_passage: str = ""
    missing_information: List[str] = field(default_factory=list)
