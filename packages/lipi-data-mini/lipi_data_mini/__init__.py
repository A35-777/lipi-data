"""
lipi-data-mini (Gen 4) — Ultra-light, fast, variable-script cross-language
retrieval and extractive QA engine. Zero LLM, zero heavy translation deps.
"""

from .analyzer import DirectAnswer, TableAnalyzer
from .engine import LipiDataMini, MiniResponse, normalize_document
from .fabric import (
    KnowledgeFabric,
    compile_query_ir,
    perceive_document,
)
from .nlp import ConceptNLP, LANGUAGE_SCRIPTS, ParsedQuery, QueryConstraints, SUPPORTED_SCRIPTS

__version__ = "4.1.1"
__all__ = [
    "LipiDataMini",
    "MiniResponse",
    "normalize_document",
    "KnowledgeFabric",
    "compile_query_ir",
    "perceive_document",
    "ConceptNLP",
    "ParsedQuery",
    "QueryConstraints",
    "DirectAnswer",
    "TableAnalyzer",
    "SUPPORTED_SCRIPTS",
    "LANGUAGE_SCRIPTS",
    "search",
]

_default_engine = None


def search(query: str, script: str = "auto", top_k: int = 5) -> MiniResponse:
    global _default_engine
    if _default_engine is None:
        _default_engine = LipiDataMini()
    return _default_engine.search(query, script=script, top_k=top_k)
