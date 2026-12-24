"""
lipi-data-turbo (Gen 4 Flagship) — Flagship NLP Layer.
Adds:
  • Cross-lingual zero-overlap business paraphrase bridge (Hindi/Hinglish/South-Indian/English)
  • Negation detection (English + Hindi/Hinglish + Tamil/Telugu/Kannada/Malayalam)
  • Numeric comparison operator extraction ("above 100", "below 50", "between 10 and 40", "at least 20")
  • Conversation / coreference memory for natural multi-turn follow-up queries
    ("Shree Traders ka kitna baaki hai?" -> "kitne din overdue hai?" -> "aur Bharat Builders ka?")
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Zero-overlap business paraphrase -> canonical concepts & English retrieval keywords
PARAPHRASE_BRIDGE: List[Tuple[re.Pattern, List[str], List[str]]] = [
    (
        re.compile(r"\b(?:cash\s+burn|money\s+spent|paise\s+kahan\s+(?:gaye|uda)|kahan\s+kharch|spending\s+report|operating\s+outflow|burn\s+rate)\b", re.IGNORECASE),
        ["expenses"],
        ["expenses", "operating", "spend", "cost"],
    ),
    (
        re.compile(r"\b(?:who\s+owes\s+us|uncollected\s+cash|kisne\s+paise\s+nahi\s+diye|defaulters?|late\s+payers?|money\s+stuck|fasa\s+hua\s+paisa|due\s+payments?)\b", re.IGNORECASE),
        ["receivables", "neg_missing"],
        ["outstanding", "receivables", "overdue", "unpaid", "invoices"],
    ),
    (
        re.compile(r"\b(?:goods\s+left|on\s+shelf|stock\s+level|what\s+is\s+in\s+stock|running\s+low|reorder\s+needed|khatam\s+hone\s+wala|stock\s+alert)\b", re.IGNORECASE),
        ["inventory", "status_alert"],
        ["inventory", "stock", "remaining", "low", "reorder", "threshold"],
    ),
    (
        re.compile(r"\b(?:shipments?\s+sent|deliveries?\s+gone|left\s+the?\s*warehouse|trucks?\s+gone|how\s+many\s+went\s+out|kitna\s+nikla|bahar\s+gaya)\b", re.IGNORECASE),
        ["dispatch"],
        ["dispatch", "dispatched", "shipped", "outbound", "trucks", "bags"],
    ),
    (
        re.compile(r"\b(?:bottom\s+line|how\s+much\s+did\s+we\s+make|net\s+earnings?|top\s+line|kitna\s+kamaya|kitna\s+munafa)\b", re.IGNORECASE),
        ["profit_sales"],
        ["profit", "margin", "revenue", "sales", "earnings"],
    ),
    (
        re.compile(r"\b(?:risks?|red\s+flags?|urgent\s+issues?|alerts?|problems?|warnings?|attention\s+needed|kya\s+problem\s+hai|khatra)\b", re.IGNORECASE),
        ["status_alert"],
        ["overdue", "low", "reorder", "threshold", "alert", "delay", "risk"],
    ),
    (
        re.compile(r"\b(?:last\s+date|due\s+date|deadline|when\s+is\s+it\s+due|expires?|kab\s+tak\s+dena)\b", re.IGNORECASE),
        ["date_when"],
        ["date", "deadline", "due", "eta", "scheduled"],
    ),
    (
        re.compile(r"\b(?:in\s+transit|on\s+the\s+way|coming\s+soon|kab\s+aayega|arriving|incoming\s+stock)\b", re.IGNORECASE),
        ["order_po", "inventory"],
        ["incoming", "transit", "purchase", "order", "restock", "eta"],
    ),
]

_NEGATION_WORDS = re.compile(
    r"\b(?:not|no|without|excluding|except|never|neither|nahi|nhi|nahin|bina|mat|illa|illai|ledu|kadu|alla)\b",
    re.IGNORECASE,
)

_RANGE_RE = re.compile(
    r"\bbetween\s+(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s+and\s+(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_CMP_RE = re.compile(
    r"\b(more\s+than|greater\s+than|above|over|at\s+least|less\s+than|below|under|at\s+most|se\s+zyada|se\s+kam)\s+(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\b",
    re.IGNORECASE,
)

_FOLLOWUP_PREFIX = re.compile(
    r"^(?:aur|and|also|what\s+about|how\s+about|uski|uska|uske|iska|iski|iske|their|its|same\s+for)\b",
    re.IGNORECASE,
)
_PRONOUN_CUE = re.compile(
    r"\b(?:it|its|they|their|them|that|this|uska|uski|uske|iska|iski|iske|kitne\s+din|when\s+is\s+it|how\s+overdue)\b",
    re.IGNORECASE,
)


@dataclass
class SemanticSignals:
    paraphrase_concepts: List[str] = field(default_factory=list)
    paraphrase_terms: List[str] = field(default_factory=list)
    has_negation: bool = False
    numeric_filter: Optional[Dict[str, object]] = None  # {"op": ">", "value": 30} or {"op": "between", "low": 10, "high": 40}
    used_context_entity: Optional[str] = None
    used_context_concepts: List[str] = field(default_factory=list)
    rewritten_query: str = ""


class ConversationMemory:
    """Lightweight session coreference tracker for natural multi-turn follow-ups."""

    def __init__(self) -> None:
        self.last_entity: Optional[str] = None
        self.last_concepts: List[str] = []
        self.last_intent: Optional[str] = None
        self.last_doc_id: Optional[str] = None
        self.turns: int = 0

    def reset(self) -> None:
        self.last_entity = None
        self.last_concepts = []
        self.last_intent = None
        self.last_doc_id = None
        self.turns = 0

    def update(
        self,
        entity: Optional[str],
        concepts: List[str],
        intent: str,
        doc_id: Optional[str],
    ) -> None:
        if entity:
            self.last_entity = entity
        if concepts:
            self.last_concepts = list(concepts)
        if intent and intent != "fact":
            self.last_intent = intent
        if doc_id:
            self.last_doc_id = doc_id
        self.turns += 1


def extract_semantic_signals(
    query: str,
    memory: Optional[ConversationMemory] = None,
    known_entities: Optional[List[str]] = None,
) -> SemanticSignals:
    sig = SemanticSignals(rewritten_query=query)

    # 1. Zero-overlap business paraphrase bridge
    for rx, concepts, terms in PARAPHRASE_BRIDGE:
        if rx.search(query):
            for c in concepts:
                if c not in sig.paraphrase_concepts:
                    sig.paraphrase_concepts.append(c)
            for t in terms:
                if t not in sig.paraphrase_terms:
                    sig.paraphrase_terms.append(t)

    # 2. Negation detection
    sig.has_negation = bool(_NEGATION_WORDS.search(query))

    # 3. Natural-language numeric comparison extraction
    m_rng = _RANGE_RE.search(query)
    if m_rng:
        sig.numeric_filter = {
            "op": "between",
            "low": float(m_rng.group(1).replace(",", "")),
            "high": float(m_rng.group(2).replace(",", "")),
        }
    else:
        m_cmp = _CMP_RE.search(query)
        if m_cmp:
            phrase = m_cmp.group(1).lower()
            val = float(m_cmp.group(2).replace(",", ""))
            if any(k in phrase for k in ("more", "greater", "above", "over", "zyada")):
                op = ">"
            elif "at least" in phrase:
                op = ">="
            elif "at most" in phrase:
                op = "<="
            else:
                op = "<"
            sig.numeric_filter = {"op": op, "value": val}

    # 4. Coreference / Follow-up resolution using conversation memory
    if memory is not None and memory.turns > 0:
        ql = query.lower()
        mentions_known_entity = any(
            len(ent) >= 3 and ent.lower() in ql for ent in (known_entities or [])
        )
        is_followup = bool(_FOLLOWUP_PREFIX.search(query)) or bool(_PRONOUN_CUE.search(query))

        if is_followup and not mentions_known_entity and memory.last_entity:
            sig.used_context_entity = memory.last_entity
            sig.rewritten_query = f"{memory.last_entity} {query}"
        elif is_followup and mentions_known_entity and not sig.paraphrase_concepts and memory.last_concepts:
            # e.g., "aur Bharat Builders ka?" -> keep 'receivables' intent from previous turn
            sig.used_context_concepts = list(memory.last_concepts)
            sig.rewritten_query = f"{query} {' '.join(memory.last_concepts)}"

    return sig
