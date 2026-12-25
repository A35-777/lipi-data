"""
Lipi Data Gen 4.1 — Shared Cognitive Knowledge Fabric (Zero-LLM, Offline).

Provides defined typed representations and modular stages shared by:
  - lipi-data-mini (lightweight fabric indexing + grounded QA)
  - lipi-data      (specialized math/relational/temporal/contradiction reasoners)
  - lipi-data-turbo (adaptive bounded investigation loop + counterexample search)
"""

from .knowledge_fabric import KnowledgeFabric
from .perception import perceive_document
from .query_compiler import compile_query_ir
from .schema import (
    Claim,
    Contradiction,
    DocumentRecord,
    EntityNode,
    EvidenceRef,
    FabricAnswer,
    InvestigationStep,
    InvestigationTrace,
    QueryIR,
    RelationEdge,
    StructuredFact,
    TemporalEvent,
)
from .verifier import detect_fabric_contradictions, verify_claim

__all__ = [
    "KnowledgeFabric",
    "perceive_document",
    "compile_query_ir",
    "detect_fabric_contradictions",
    "verify_claim",
    "DocumentRecord",
    "StructuredFact",
    "EntityNode",
    "RelationEdge",
    "TemporalEvent",
    "EvidenceRef",
    "Claim",
    "Contradiction",
    "QueryIR",
    "InvestigationStep",
    "InvestigationTrace",
    "FabricAnswer",
]
