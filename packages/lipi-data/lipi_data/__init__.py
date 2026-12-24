"""
lipi-data (Gen 4, v4.0.1) — Advanced offline cross-language retrieval,
variable-script NLP, SQL-like CSV analytics, PDF/folder ingestion, and
structured zero-LLM answer composition powered by lipi-lid.
"""

from .analytics import AdvancedTableAnalyzer, TableResult
from .composer import RichAnswer
from .engine import LipiData, LipiDataResponse
from .ingestion import IndexCache, clean_messy_text, load_file
from .phonetic import (
    FastPhoneticIndex,
    char_ngrams,
    consonant_skeleton,
    dice_similarity,
    normalize_messy_query,
    phonetic_key,
)
from .script_bridge import EXTENDED_SCRIPTS, ScriptBridge
from .setup_helper import install_translate_extras, prompt_optional_dependencies

__version__ = "4.0.1"
__all__ = [
    "LipiData",
    "LipiDataResponse",
    "RichAnswer",
    "AdvancedTableAnalyzer",
    "TableResult",
    "ScriptBridge",
    "IndexCache",
    "EXTENDED_SCRIPTS",
    "FastPhoneticIndex",
    "clean_messy_text",
    "normalize_messy_query",
    "consonant_skeleton",
    "phonetic_key",
    "char_ngrams",
    "dice_similarity",
    "load_file",
    "search",
    "setup",
    "prompt_optional_dependencies",
    "install_translate_extras",
]

_default_engine = None


def search(query: str, script: str = "auto", top_k: int = 5) -> LipiDataResponse:
    global _default_engine
    if _default_engine is None:
        _default_engine = LipiData()
    return _default_engine.search(query, script=script, top_k=top_k)


def setup(force: bool = True) -> bool:
    """Launch the interactive [y/N] optional dependency installer."""
    return prompt_optional_dependencies(force=force)
