"""
lipi-data-turbo (Gen 4 Flagship, v4.0.1) — Hybrid BM25 + Pure-NumPy LSA/SVD + RRF,
Entity Knowledge Graph, Multi-Hop Planner, Multi-Table Auto-JOIN, Conflict Verifier,
and optional neural embeddings / translation via `lipi-data-turbo setup`.
"""

from .doc_intelligence import DocumentReport, analyze_document, textrank_summarize
from .engine import LipiDataTurbo, TurboResponse
from .executive_formatter import ExecutiveOutput
from .flagship_nlp import ConversationMemory, SemanticSignals
from .hybrid import HybridRetriever
from .joins import MultiTableEngine
from .knowledge import EntityDossier, KnowledgeGraph
from .planner import QueryPlan, plan_query
from .setup_helper import prompt_optional_dependencies
from .verifier import ConflictAlert, VerificationReport, detect_conflicts, verify_answer

__version__ = "4.0.1"
__all__ = [
    "LipiDataTurbo",
    "TurboResponse",
    "DocumentReport",
    "ExecutiveOutput",
    "ConversationMemory",
    "SemanticSignals",
    "analyze_document",
    "textrank_summarize",
    "HybridRetriever",
    "KnowledgeGraph",
    "EntityDossier",
    "MultiTableEngine",
    "QueryPlan",
    "plan_query",
    "VerificationReport",
    "ConflictAlert",
    "detect_conflicts",
    "verify_answer",
    "search",
    "dossier",
    "setup",
]

_default_engine = None


def search(query: str, script: str = "auto", top_k: int = 5) -> TurboResponse:
    global _default_engine
    if _default_engine is None:
        _default_engine = LipiDataTurbo()
    return _default_engine.search(query, script=script, top_k=top_k)


def dossier(entity: str) -> EntityDossier:
    global _default_engine
    if _default_engine is None:
        _default_engine = LipiDataTurbo()
    return _default_engine.dossier(entity)


def setup(force: bool = True):
    return prompt_optional_dependencies(force=force)
