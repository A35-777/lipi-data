"""Deterministic, extractive answer composition (no LLM, no generation).

Given the top retrieved chunks, the composer selects exact sentences/table
rows, orders procedural ones as steps, attaches page/table citations and marks
the exact answer spans for highlighting in the UI.  Candidate sentences are
optionally scored with the same local encoder used for retrieval (passage
vectors vs. query-view vectors), which makes sentence selection work for
Hindi/Indic queries as well as English.  Every word of the answer comes from
the retrieved documents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .ingest import format_table_row
from .ranking import (
    _ACRONYM_EXPANSIONS,
    TOKEN_RE,
    expand_query_tokens,
    fuzzy_token_match,
    lexical_query_tokens,
    phrase_bigrams,
    romanize_query_tokens,
    stem_token,
    tokenize,
)
from .types import (
    Answer,
    AnswerHighlight,
    AnswerItem,
    AnswerSource,
    AnswerTable,
    SearchResult,
    TextSegment,
)

__all__ = ["compose_answer", "split_sentences"]

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
_ABBREV_RE = re.compile(
    r"\b(Rs|Mr|Mrs|Ms|Dr|No|Nos|Sec|St|vs|etc|e\.g|i\.e|U\.S|P\.M|A\.M|Fig|approx)\.",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
_ANY_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:%|percent|per\s+year|lakh|crore|rs|rupees|days?|months?|years?)?", re.I)
# A number that actually answers a "how much / how long" question (has a unit
# or currency marker), as opposed to a year such as "31 December 2026".
_ANSWER_NUMBER_RE = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*(?:%|percent|per\s+year|lakh|crore|rs|rupees|days?|weeks?|months?|years?|hours?)"
    r"|\b(?:rs\.?|₹)\s*\d",
    re.I,
)
_TIME_RE = re.compile(
    r"\b(?:within|after|in)\s+\d+\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?|hours?)"
    r"|\b\d+\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?)\b"
    r"|\b(?:per\s+year|annually|monthly|quarterly|maturity|tenure|every\s+(?:four|three|six|\d+)\s+months?)\b",
    re.I,
)
# Stricter duration pattern for the "answer-bearing" bonus: a concrete number
# of days/months/years, not a scheme name such as "Monthly Income Scheme".
_DURATION_RE = re.compile(
    r"\b(?:within|after|in)\s+\d+\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?|hours?)"
    r"|\b\d+\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?|hours?)\b",
    re.I,
)

_NUMBER_INTENT_RE = re.compile(
    r"\b(?:how\s+much|how\s+many|how\s+long|what\s+is\s+the\s+(?:rate|fee|amount|minimum|limit|time|cost|charges?|interest)"
    r"|kitna|kitne|kitni|kab\s+tak|rate|percentage|fee|amount|minimum|limit)\b"
    r"|कितन[ा-े]|कितनी|कितने|दर|शुल्क|राशि|किती|केव्हा|કેટલું|કેટલી|કેટલો|કેટલા|ક્યારે|কত|কবে|எவ்வளவு|எப்போது"
    r"|ఎంత|ఎప్పుడు|ఎన్ని|ಎಷ್ಟು|ಯಾವಾಗ|എത്ര|എപ്പോൾ|କେତେ|କେବେ|ਕਿੰਨਾ|ਕਿੰਨੀ|ਕਿੰਨੇ|ਕਦੋਂ|کتنا|کتنی|کب",
    re.I,
)
_CLOSURE_INTENT_RE = re.compile(
    r"\b(?:clos(?:e|ed|ing|ure)|premature(?:ly)?|band|bandh|banda|bandi|mudal|moodal|moodal"
    r"|mutalam|muttu|mootu|muduka|muchu|muchch)\b"
    r"|बंद|क्लोज|மூட|మూస|ಮುಚ್ಚ|બંધ|ਬੰਦ|അടയ്ക്ക|ବନ୍ଦ|بند",
    re.I,
)
_CLOSURE_TEXT_RE = re.compile(r"\b(?:clos(?:e|ed|ing|ure)|premature(?:ly)?)\b", re.I)
_TIME_INTENT_RE = re.compile(
    r"\b(?:when|how\s+long|how\s+many\s+days|time\s+taken|within\s+how\s+many|kab|kab\s+tak|kitne\s+din|kitna\s+samay)\b"
    r"|कब|कितने\s+दिन|कितना\s+समय|कितने\s+समय|कधी|किती\s+दिवस|ક્યારે|কবে|কত\s+দিন|எப்போது|ఎప్పుడు|ಯಾವಾಗ|എപ്പോൾ|କେବେ|ਕਦੋਂ|کب",
    re.I,
)
_HOWTO_RE = re.compile(
    r"\b(?:how\s+(?:to|do|can|should|does)|kaise|kaisay|kaisai|kare(?:in|n)?|karne|karna|process|procedure|steps?)\b"
    r"|कैसे|करें|करने|प्रक्रिया|कसे|कशी|करावे|करायचे|કેવી\s*રીતે|કેમ|কীভাবে|কিভাবে|எப்படி|எவ்வாறு|ఎలా|ಹೇಗೆ|എങ്ങനെ"
    r"|କିପରି|କେମିତି|ਕਿਵੇਂ|کےسے|کیسے|कसरी|कथं",
    re.I,
)
_ACTION_RE = re.compile(
    r"\b(?:apply|applications?|visit|log\s?in|login|select|choose|upload|submit|complete|register|registration"
    r"|contact|show|click|enter|attach|carry|keep|link|seed|update|fill|book|pay|provide|verify|check|download"
    r"|install|open|use|call|send|generate|print|sign|collect|withdraw|transfer|close|deposit|invest|enrol|enroll"
    r"|submit|obtain|receive|renew|seed|link|quote|furnish|produce|file|filed|filing|raise|track)\b",
    re.I,
)
# Sentences that read like an instruction/requirement (rather than a fact
# that merely mentions a noun such as "Time Deposit").  Used to keep the
# "Steps" list of how-to answers procedural.
_INSTRUCTION_RE = re.compile(
    r"\b(?:to\s+(?:apply|open|update|register|request|avail|download|link|track|complete|file|transfer|withdraw)"
    r"|can\s+(?:apply|withdraw|update|file|register|raise|contact|track|avail|download|submit|transfer|open|close"
    r"|be\s+(?:opened|closed|updated|linked|renewed|submitted|used|availed|downloaded|filed|done|made))"
    r"|must|need\s+to|needs?\s+to|should|visit|log\s?in|login|click|select|enter|upload|attach|submit|complete|fill"
    r"|provide|carry|furnish|produce|apply\s+(?:online|at|through|on)|online|through\s+the|on\s+the\s+portal"
    r"|using\s+the|with\s+your|at\s+any\s+post\s+office|required)\b",
    re.I,
)
_TABLE_INTENT_RE = re.compile(
    r"\b(?:rate|rates|interest|fee|fees|amount|minimum|maximum|limit|tenure|maturity|table|compare|comparison"
    r"|kitna|kitne|kitni|percent|percentage|how\s+much|how\s+many)\b"
    r"|दर|ब्याज|शुल्क|राशि|न्यूनतम|कितना|कितने|कितनी|दर|व्याज|કેટલું|કેટલી|கட்டணம்|வட்டி|ఎంత|వడ్డీ|ಎಷ್ಟು|ಬಡ್ಡಿ|എത്ര|പലിശ|କେତେ|କେତେ|ਕਿੰਨਾ|ਦਰ|کتنا|شرح",
    re.I,
)

# ---------------------------------------------------------------------------
# Intent patterns for smarter answers (summary, totals, direct answers)
# ---------------------------------------------------------------------------
_SUMMARY_INTENT_RE = re.compile(
    r"\b(?:summary|summari[sz]e|overview|gist|synopsis|abstract|key\s+points?|main\s+points?"
    r"|highlights?|what(?:'s|\s+is|\s+are)?\s+(?:this|the)\s+(?:document|pdf|file|report|page|paper)\s+about"
    r"|what\s+does\s+(?:this|the)\s+(?:document|pdf|file|report|page|paper)\s+(?:say|cover|contain|describe))\b"
    r"|सारांश|सार\b|सारांश\s+बताओ|সারসংক্ষেপ|সারাংশ|சுருக்கம்|సారాంశం|ಸಾರಾಂಶ|સારાંશ|ਸਾਰ|സാരാംശം|ସାରାଂଶ",
    re.I,
)
_TOTAL_INTENT_RE = re.compile(
    r"\b(?:total|totals|sum|combined|altogether|in\s+all|overall|aggregate)\b"
    r"|कुल|जोड़|एकूण|মোট|மொத்த|మొత్తం|ಒಟ್ಟು|કુલ|ਕੁੱਲ|ആകെ|ମୋଟ",
    re.I,
)
_COUNT_INTENT_RE = re.compile(
    r"\b(?:how\s+many|number\s+of|count\s+of|count)\b"
    r"|कितने|कितनी|कितनी\s+संख्या|किती|কতটি|எத்தனை|ఎన్ని|ಎಷ್ಟು|કેટલા|ਕਿੰਨੇ|എത്ര|କେତେ",
    re.I,
)
_UNIT_AFTER_HOW_MANY_RE = re.compile(
    r"\bhow\s+many\s+(?:days?|weeks?|months?|years?|hours?|times?|installments?|working\s+days?)\b"
    r"|कितने\s+(?:दिन|महीने|साल|वर्ष|घंटे)|कितनी\s+(?:दिन|महीने|साल)",
    re.I,
)
_CORRECTION_QUERY_RE = re.compile(
    r"\b(?:correction|corrections|corrected|corrigendum|erratum|fix|wrong|mistake|error|mismatch)\b"
    r"|सुधार|गलती|शुद्धि",
    re.I,
)
_YESNO_QUERY_RE = re.compile(
    r"^\s*(?:is|are|was|were|does|do|did|can|could|has|have|had|will|would|should|क्या)\b",
    re.I,
)
_WHO_QUERY_RE = re.compile(
    r"\b(?:who|whom|whose)\b|कौन|कोण|কে|யார்|ఎవరు|ಯಾರು|કોણ|ਕੌਣ|ആര്|କିଏ",
    re.I,
)
_WHICH_QUERY_RE = re.compile(
    r"\b(?:which|what)\b.*\b(?:receipts?|invoices?|orders?|vouchers?|deliveries|ids?|items?|documents?)\b"
    r"|कौन\s*से|कौन\s*सा|कौन",
    re.I,
)
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|without|none|nothing|cannot|can't|isn't|aren't|wasn't|weren't|"
    r"doesn't|don't|didn't|no\s+\w+|not\s+\w+)\b",
    re.I,
)

# Small synonym map used only for answer candidate scoring and direct-answer
# column matching (never for retrieval ranking, so evaluation is unaffected).
_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "amount": ("total", "value", "sum", "cost", "price", "fee", "charge", "balance"),
    "total": ("amount", "sum", "value", "aggregate"),
    "sum": ("total", "amount"),
    "cost": ("amount", "price", "expense", "charge", "fee"),
    "price": ("amount", "cost", "rate", "fee"),
    "fee": ("charge", "cost", "amount", "price"),
    "charge": ("fee", "cost", "amount"),
    "pay": ("paid", "payment", "amount"),
    "paid": ("pay", "payment", "amount"),
    "payment": ("paid", "pay", "amount", "receipt"),
    "receipt": ("payment", "paid"),
    "invoice": ("bill", "total"),
    "bill": ("invoice",),
    "order": ("purchase", "sale"),
    "stock": ("inventory", "quantity"),
    "inventory": ("stock",),
    "expense": ("cost", "spending", "amount"),
    "cancel": ("cancelled", "cancellation", "canceled"),
    "cancelled": ("cancel", "cancellation", "canceled"),
    "cancellation": ("cancel", "cancelled", "canceled"),
    "outstanding": ("balance", "due", "unpaid", "remaining"),
    "balance": ("outstanding", "due", "remaining"),
    "due": ("outstanding", "balance", "unpaid"),
    "unpaid": ("outstanding", "due", "balance"),
    "customer": ("client", "buyer"),
    "client": ("customer",),
    "city": ("location",),
    "status": ("state",),
    "date": ("day", "when"),
    "qty": ("quantity", "units"),
    "quantity": ("qty", "units"),
    "quantities": ("qty", "quantity"),
    "item": ("product", "goods"),
    "product": ("item",),
    "rent": ("lease",),
    "utility": ("utilities", "bill"),
    "utilities": ("utility", "bill"),
    "delivery": ("delivered", "dispatch"),
    "delivered": ("delivery", "dispatch"),
    "dispatch": ("delivery", "dispatched"),
    "dispatched": ("dispatch", "delivery"),
    "closing": ("close", "closing"),
    "opening": ("open", "opening"),
}
_INTENT_WORDS = frozenset(
    """
    total totals sum combined altogether overall aggregate count number many much
    how what which who whom whose when where why is are was were be been being
    the of in for to and or a an there do does did give show tell me please
    """.split()
)


def is_summary_query(query: str) -> bool:
    """True when the user asks for a document summary/overview."""
    return bool(_SUMMARY_INTENT_RE.search(str(query or "")))


def is_computed_query(query: str) -> bool:
    """True for total/sum or row-count questions over tables."""
    text = str(query or "")
    count = bool(_COUNT_INTENT_RE.search(text)) and not bool(
        _UNIT_AFTER_HOW_MANY_RE.search(text)
    )
    return bool(_TOTAL_INTENT_RE.search(text)) or count


def _match_weight(
    term: str,
    doc_set: set,
    doc_stems: set,
    *,
    fuzzy: bool = False,
) -> float:
    """Match a query term against a token set (exact, stem, synonym, fuzzy)."""
    if not term:
        return 0.0
    if term in doc_set:
        return 1.0
    stem = stem_token(term)
    if stem in doc_stems:
        return 0.9
    for syn in _SYNONYMS.get(term, ()) + _SYNONYMS.get(stem, ()):
        if syn in doc_set or stem_token(syn) in doc_stems:
            return 0.8
    if fuzzy:
        best = 0.0
        for doc_term in doc_set:
            weight = fuzzy_token_match(term, doc_term)
            if weight > best:
                best = weight
                if best >= 0.8:
                    break
        return best
    return 0.0


def _format_indian_number(value: Any, *, currency: bool = False) -> str:
    """Format a number with Indian digit grouping (₹3,80,000)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    negative = number < 0
    number = abs(number)
    if abs(number - round(number)) < 1e-6:
        text = f"{int(round(number)):d}"
    else:
        text = f"{number:.2f}"
    if "." in text:
        whole, frac = text.split(".", 1)
        frac = "." + frac
    else:
        whole, frac = text, ""
    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        groups: List[str] = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        whole = ",".join(groups + [last3])
    prefix = "₹" if currency else ""
    return ("-" if negative else "") + prefix + whole + frac


def _table_group_key(result: SearchResult) -> Optional[Tuple[Any, ...]]:
    stats = result.table_stats if isinstance(result.table_stats, dict) else None
    if not stats:
        return None
    return (
        result.doc_id,
        str(stats.get("caption") or ""),
        tuple(str(h) for h in stats.get("headers") or []),
    )


def _table_match_score(
    q_terms: Sequence[str],
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    result_score: float,
) -> float:
    if not q_terms:
        return 0.0
    parts = [caption, " ".join(headers)]
    for row in list(rows)[:2]:
        parts.append(" ".join(str(cell) for cell in row))
    doc_tokens = tokenize(" ".join(parts))
    doc_set = set(doc_tokens)
    doc_stems = {stem_token(t) for t in doc_tokens}
    header_tokens = tokenize(" ".join(headers))
    header_set = set(header_tokens)
    header_stems = {stem_token(t) for t in header_tokens}
    coverage = sum(_match_weight(t, doc_set, doc_stems) for t in q_terms) / float(len(q_terms))
    header_coverage = sum(
        _match_weight(t, header_set, header_stems) for t in q_terms
    ) / float(len(q_terms))
    return 0.6 * coverage + 0.4 * header_coverage + 0.05 * float(result_score)


def _choose_total_column(
    headers: Sequence[str],
    q_terms: Sequence[str],
    stats: Dict[str, Any],
    *,
    number_intent: bool,
) -> Optional[str]:
    columns = stats.get("columns") or {}
    best_header: Optional[str] = None
    best_score = 0.0
    for header in headers:
        info = columns.get(header)
        if not isinstance(info, dict) or int(info.get("count") or 0) <= 0:
            continue
        h_tokens = tokenize(header)
        h_set = set(h_tokens)
        h_stems = {stem_token(t) for t in h_tokens}
        score = sum(_match_weight(t, h_set, h_stems) for t in q_terms) / float(
            max(1, len(q_terms))
        )
        if info.get("currency"):
            score += 0.05
        if score > best_score:
            best_score = score
            best_header = header
    if best_header is not None and best_score >= 0.2:
        return best_header
    # Fallback: the currency column, then any numeric column.
    for header in headers:
        info = columns.get(header)
        if isinstance(info, dict) and int(info.get("count") or 0) > 0 and info.get("currency"):
            return header
    if number_intent:
        for header in headers:
            info = columns.get(header)
            if isinstance(info, dict) and int(info.get("count") or 0) > 0:
                return header
    return None


def _extract_direct_answer(
    query: str,
    lead: _Candidate,
    q_tokens: Sequence[str],
    *,
    number_intent: bool,
    time_intent: bool,
    extra_texts: Sequence[str] = (),
) -> str:
    """Extract a short exact answer phrase from the lead sentence/table row."""
    text = str(lead.text or "").strip()
    if not text:
        return ""
    combined = " ".join([text] + [str(t) for t in extra_texts if t]).strip()
    if lead.kind == "table_row":
        table = lead.result.table if isinstance(lead.result.table, dict) else None
        if not table or lead.row_index is None:
            return ""
        headers = [str(h) for h in table.get("headers", [])]
        rows = table.get("rows", [])
        if not (0 <= lead.row_index < len(rows)):
            return ""
        row = rows[lead.row_index]
        if not isinstance(row, (list, tuple)):
            row = [row]
        q_terms = [t for t in q_tokens if t not in _INTENT_WORDS]
        best_index: Optional[int] = None
        best_score = 0.0
        for j in range(1, min(len(headers), len(row))):
            h_tokens = tokenize(headers[j])
            h_set = set(h_tokens)
            h_stems = {stem_token(t) for t in h_tokens}
            score = sum(_match_weight(t, h_set, h_stems) for t in q_terms) / float(
                max(1, len(q_terms))
            )
            if score > best_score:
                best_score = score
                best_index = j
        if best_index is not None and best_score >= 0.25:
            return str(row[best_index]).strip()
        if number_intent:
            for j in range(1, min(len(headers), len(row))):
                cell = str(row[j]).strip()
                if cell and (
                    "₹" in cell
                    or re.search(r"\b(?:rs\.?|inr)\b", cell, re.I)
                    or re.fullmatch(r"[\d,]+(?:\.\d+)?%?", cell)
                ):
                    return cell
        return ""

    # ---- sentence lead ----
    if _CORRECTION_QUERY_RE.search(query):
        for pattern in (
            r"(?:correction\s+slip|correction|corrigendum|erratum)\s*[:\-]\s*([^.;]+)",
            r"corrected\s+from\s+[^;]*?\bto\s+([^;]+?)(?:\s+with\s+effect|\s*[.;](?=\s|$)|\s*$)",
            r"(?:should\s+be|must\s+be|belongs?\s+to|is\s+linked\s+to|is\s+corrected\s+to)\s+([^.;]+)",
        ):
            match = re.search(pattern, combined, re.I)
            if match:
                answer = match.group(1).strip(" *\"“”'")
                if answer:
                    return answer[:160]
    if _YESNO_QUERY_RE.search(query):
        key_terms = [
            t
            for t in q_tokens
            if t not in _INTENT_WORDS
            and not re.search(r"\d", t)
            and t not in {"so", "inv", "rc", "dl", "ex", "id", "no"}
            and t
            not in {
                "is", "are", "was", "were", "does", "do", "did", "can", "could",
                "has", "have", "had", "will", "would", "should",
            }
        ]
        doc_tokens = tokenize(combined)
        doc_set = set(doc_tokens)
        doc_stems = {stem_token(t) for t in doc_tokens}
        key_match = bool(
            key_terms
            and any(_match_weight(t, doc_set, doc_stems) >= 0.8 for t in key_terms)
        )
        if key_match and _NEGATION_RE.search(combined):
            return "No"
        if key_match:
            return "Yes"
        return ""
    if _WHO_QUERY_RE.search(query):
        match = re.search(
            r"([A-Z][A-Za-z&.'-]+(?:\s+[A-Z][A-Za-z&.'-]+){0,3})\s+"
            r"(?:asked|requested|said|reported|confirmed|paid|submitted|recorded|"
            r"owns|manages|handles|is\s+responsible)",
            text,
        )
        if match:
            return match.group(1).strip()
        match = re.search(
            r"\b(?:by|from)\s+([A-Z][A-Za-z&.'-]+(?:\s+[A-Z][A-Za-z&.'-]+){0,3})",
            text,
        )
        if match:
            return match.group(1).strip()
        return ""
    if _WHICH_QUERY_RE.search(query):
        prefix_map = (
            ("invoice", "INV"),
            ("receipt", "RC"),
            ("order", "SO"),
            ("delivery", "DL"),
            ("voucher", "EX"),
        )
        expected_prefix = next(
            (
                prefix
                for word, prefix in prefix_map
                if re.search(rf"\b{word}s?\b", query, re.I)
            ),
            None,
        )
        # Look at each sentence separately so IDs from unrelated key points
        # never get concatenated into one giant "answer".
        for candidate_text in [text] + [str(t) for t in extra_texts if t]:
            ids = list(re.finditer(r"\b[A-Z]{2,5}-\d+\b", candidate_text))
            if expected_prefix:
                filtered = [
                    m
                    for m in ids
                    if m.group(0).upper().startswith(expected_prefix + "-")
                ]
                if filtered:
                    ids = filtered
                elif ids:
                    continue
            if ids:
                return candidate_text[ids[0].start() : ids[-1].end()].strip()
    if time_intent:
        for pattern in (
            r"\b\d{1,2}[-/ ](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/ ]?\d{0,4}\b",
            r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
            r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
            r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
            r"\b(?:within|after|before|by)\s+(?:\d+\s*(?:to|-|–)\s*)?\d*\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?|hours?)(?:\s+after\s+[^.;,]+)?",
            r"\b(?:after|before|by)\s+(?:the\s+)?[^.;,]{1,50}",
            r"\b\d+\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?|hours?)\b",
        ):
            match = re.search(pattern, text, re.I)
            if match:
                return match.group(0).strip()
    if number_intent:
        match = re.search(
            r"\bto\s+((?:₹|Rs\.?|INR)?\s?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|per\s+year|per\s+annum|lakh|crore|days?|weeks?|months?|years?|hours?)?)",
            text,
            re.I,
        )
        if match:
            return match.group(1).strip()
        for pattern in (
            r"\b\d[\d,]*(?:\.\d+)?\s*(?:to|-|–)\s*\d[\d,]*(?:\.\d+)?\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?|hours?)",
            r"(?:₹|Rs\.?|INR)\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:lakh|crore))?",
            r"\d[\d,]*(?:\.\d+)?\s*(?:%|percent|per\s+year|per\s+annum|lakh|crore|days?|weeks?|months?|years?|hours?)",
            r"(?<![A-Za-z0-9-])\d[\d,]*(?:\.\d+)?\b",
        ):
            match = re.search(pattern, text, re.I)
            if match:
                return match.group(0).strip()
    match = re.search(
        r"\b(?:without\s+(?:a\s+)?readable\s+amount|no\s+(?:readable\s+)?amount|"
        r"amount\s+(?:is\s+)?not\s+(?:available|stated|recorded|readable)|not\s+stated)\b",
        text,
        re.I,
    )
    if match:
        return match.group(0).strip()
    return ""


def _norm_key(text: str) -> str:
    return " ".join(TOKEN_RE.findall(str(text).lower()))


def _acronym_focus_bonus(query: str, text: str) -> float:
    """Prefer candidates that spell out an acronym the user typed.

    ``NSC premature closure`` should not be answered with a Sukanya Samriddhi
    closure sentence just because the top-ranked chunk is about premature
    closures: the candidate that actually contains "National Savings
    Certificate" (the expansion of NSC) gets a small focus bonus.
    """
    doc_tokens = set(TOKEN_RE.findall(str(text).lower()))
    if not doc_tokens:
        return 0.0
    best = 0.0
    for token in set(TOKEN_RE.findall(str(query).lower())):
        expansion = _ACRONYM_EXPANSIONS.get(token)
        if not expansion:
            continue
        terms = [term for term in expansion if len(term) >= 2]
        if not terms:
            continue
        hits = sum(1 for term in terms if term in doc_tokens)
        if hits == len(terms):
            best = max(best, 0.06)
        elif hits >= max(2, (len(terms) + 1) // 2):
            best = max(best, 0.03)
    return best


def split_sentences(text: str) -> List[str]:
    """Split English/Indic text into sentences without breaking ``Rs.`` etc."""
    if not text:
        return []
    text = _BOLD_RE.sub(r"\1", str(text))
    out: List[str] = []
    for paragraph in re.split(r"\n\s*\n+", text.replace("\r\n", "\n").replace("\r", "\n")):
        # Bullet / numbered list items on consecutive lines are separate
        # sentences even without a blank line between them.
        for item in re.split(r"\n(?=\s*(?:[-*+•]|\d+[.)])\s+)", paragraph):
            item = " ".join(item.split())
            if not item:
                continue
            marker = "\u0001"
            protected = _ABBREV_RE.sub(
                lambda m: m.group(1).replace(".", marker) + marker, item
            )
            for piece in _SENTENCE_SPLIT_RE.split(protected):
                sentence = piece.replace(marker, ".").strip()
                sentence = _LIST_PREFIX_RE.sub("", sentence).strip()
                if sentence and not sentence.startswith("#"):
                    out.append(sentence)
    return out


def _subject_bonus(query: str, candidate: _Candidate) -> float:
    """Prefer the table row whose subject (first column) is what the user asked about."""
    if candidate.kind != "table_row" or candidate.row_index is None:
        return 0.0
    table = candidate.result.table if isinstance(candidate.result.table, dict) else None
    if not table:
        return 0.0
    rows = table.get("rows") or []
    if not (0 <= candidate.row_index < len(rows)):
        return 0.0
    row = rows[candidate.row_index]
    if not isinstance(row, (list, tuple)) or not row:
        return 0.0
    first = str(row[0])
    first_lower = first.lower()
    q_ids = re.findall(r"[A-Za-z]{2,5}-\d+", str(query))
    if q_ids and any(qid.lower() in first_lower for qid in q_ids):
        return 0.08
    q_terms = [
        t
        for t in (lexical_query_tokens(query) or romanize_query_tokens(query))
        if t not in _INTENT_WORDS
    ]
    first_tokens = set(tokenize(first))
    first_stems = {stem_token(t) for t in first_tokens}
    if q_terms and first_tokens:
        hits = sum(1 for t in q_terms if _match_weight(t, first_tokens, first_stems) >= 0.8)
        if hits >= 2 and hits / float(len(q_terms)) >= 0.5:
            return 0.06
    return 0.0


def _near_duplicate_tokens(a: set, b: set) -> bool:
    if not a or not b:
        return False
    inter = len(a & b)
    if inter == 0:
        return False
    return inter / float(len(a | b)) >= 0.82


@dataclass(eq=False)
class _Candidate:
    text: str
    result: SearchResult
    kind: str  # "sentence" | "table_row"
    sentence_index: int
    row_index: Optional[int] = None
    semantic: float = 0.0
    lexical: float = 0.0
    raw_score: float = 0.0
    adjusted: float = 0.0
    focus: float = 0.0
    answer_bonus: float = 0.0
    intent_bonus: float = 0.0
    subject_bonus: float = 0.0
    order: int = 0

    @property
    def token_set(self) -> set:
        return set(tokenize(self.text))


def _is_duplicate(candidate: _Candidate, others: Sequence[_Candidate]) -> bool:
    cand_tokens = candidate.token_set
    cand_key = _norm_key(candidate.text)
    for other in others:
        if _norm_key(other.text) == cand_key or _near_duplicate_tokens(
            cand_tokens, other.token_set
        ):
            return True
    return False


def _result_sentences(result: SearchResult) -> List[str]:
    """Sentences from a result's text, skipping headings and pipe tables."""
    title_key = _norm_key(result.title)
    section_key = _norm_key(result.section)
    sentences: List[str] = []
    for paragraph in re.split(r"\n\s*\n+", result.text or ""):
        text = " ".join(paragraph.split())
        if not text or text.startswith("|"):
            continue
        if text.startswith("#"):
            text = text.lstrip("#").strip()
            if not text:
                continue
        key = _norm_key(text)
        if key and (key == title_key or key == section_key):
            continue
        for sentence in split_sentences(text):
            if len(sentence) < 18:
                continue
            if sentence.startswith("|") or set(sentence) <= {"-", "|", ":", " "}:
                continue
            if not any(ch.isalnum() for ch in sentence):
                continue
            sentences.append(sentence)
    return sentences


def _extract_candidates(pool: Sequence[SearchResult]) -> List[_Candidate]:
    candidates: List[_Candidate] = []
    seen_keys: set = set()
    for result in pool:
        table = result.table if isinstance(result.table, dict) else None
        if table and table.get("headers") and table.get("rows"):
            headers = [str(h) for h in table.get("headers", [])]
            rows = table.get("rows", [])
            added_rows = 0
            for row_index, row in enumerate(rows):
                if not isinstance(row, (list, tuple)):
                    row = [row]
                row_text = format_table_row(headers, row)
                if not row_text:
                    continue
                key = _norm_key(row_text)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                candidates.append(
                    _Candidate(
                        text=row_text,
                        result=result,
                        kind="table_row",
                        sentence_index=row_index,
                        row_index=row_index,
                    )
                )
                added_rows += 1
            if added_rows:
                continue
            # Header-only/empty table chunk: fall through to text sentences.
        for index, sentence in enumerate(_result_sentences(result)):
            key = _norm_key(sentence)
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            candidates.append(
                _Candidate(
                    text=sentence,
                    result=result,
                    kind="sentence",
                    sentence_index=index,
                )
            )
    return candidates


def _lexical_candidate_score(
    text: str,
    query: str,
    q_tokens: Sequence[str],
    expanded: Sequence[Tuple[str, float]],
    q_bigrams: Sequence[Tuple[str, str]],
    *,
    fuzzy: bool = False,
) -> float:
    doc_tokens = tokenize(text)
    doc_set = set(doc_tokens)
    doc_stems = {stem_token(t) for t in doc_tokens}
    if q_tokens:
        unique = list(dict.fromkeys(q_tokens))

        def match_weight(term: str) -> float:
            return _match_weight(term, doc_set, doc_stems, fuzzy=fuzzy)

        coverage = sum(match_weight(t) for t in unique) / float(len(unique))
        total_weight = sum(w for _, w in expanded) or 1.0
        weighted_cov = sum(w * match_weight(t) for t, w in expanded) / total_weight
        if q_bigrams:
            if fuzzy:
                doc_bigrams = list(zip(doc_tokens, doc_tokens[1:]))
                phrase_hits = 0.0
                for a, b in q_bigrams:
                    best_pair = 0.0
                    for x, y in doc_bigrams:
                        w1 = fuzzy_token_match(a, x)
                        if w1 <= 0.0:
                            continue
                        w2 = fuzzy_token_match(b, y)
                        if w2 > 0.0:
                            best_pair = max(best_pair, min(w1, w2))
                            if best_pair >= 0.8:
                                break
                    phrase_hits += best_pair
                phrase = phrase_hits / float(len(q_bigrams))
            else:
                normalized = " " + " ".join(doc_tokens) + " "
                phrase = sum(
                    1 for a, b in q_bigrams if f" {a} {b} " in normalized
                ) / float(len(q_bigrams))
        else:
            phrase = 0.0
        score = 0.55 * coverage + 0.25 * weighted_cov + 0.20 * phrase
    else:
        score = 0.0

    query_numbers = {m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(query)}
    if query_numbers:
        doc_numbers = {m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(text)}
        if query_numbers & doc_numbers:
            score += 0.12
    if _NUMBER_INTENT_RE.search(query) and _ANY_NUMBER_RE.search(text):
        score += 0.07
    if _TIME_INTENT_RE.search(query) and _TIME_RE.search(text):
        score += 0.06
    return min(1.0, score)


def _semantic_scores(
    candidates: Sequence[_Candidate],
    embedder: Any,
    query_vectors: Any,
) -> bool:
    """Fill ``candidate.semantic`` with max cosine vs. query views."""
    if not candidates or embedder is None or query_vectors is None:
        return False
    try:
        raw = np.asarray(
            embedder.embed_passages([c.text for c in candidates]), dtype=np.float32
        )
        queries = np.asarray(query_vectors, dtype=np.float32)
        if raw.ndim != 2 or queries.ndim != 2 or raw.shape[0] != len(candidates):
            return False
        if raw.shape[1] != queries.shape[1]:
            return False
        raw_norms = np.linalg.norm(raw, axis=1, keepdims=True)
        raw_norms[raw_norms == 0.0] = 1.0
        raw = raw / raw_norms
        q_norms = np.linalg.norm(queries, axis=1, keepdims=True)
        q_norms[q_norms == 0.0] = 1.0
        queries = queries / q_norms
        similarities = queries @ raw.T  # (views, candidates)
        best = np.max(similarities, axis=0)
        for candidate, value in zip(candidates, best):
            candidate.semantic = float(max(0.0, min(1.0, float(value))))
        return True
    except Exception:
        return False


def _empty_answer(query: str) -> Answer:
    return Answer(
        query=query,
        primary_source=None,
        summary="",
        summary_segments=(),
        mode="none",
    )


def compose_answer(
    query: str,
    results: Sequence[SearchResult],
    *,
    embedder: Any = None,
    query_vectors: Any = None,
) -> Answer:
    """Compose a cited, highlighted, extractive answer from ranked results."""
    pool = [r for r in (results or ()) if isinstance(r, SearchResult)][:24]
    if not pool:
        return _empty_answer(query)

    # If the top result is a correction/corrigendum, do not quote candidates
    # from a closely-titled superseded document (e.g. the old rates table).
    top = pool[0]
    if top.is_correction:
        corr_tokens = set(tokenize(top.title))
        filtered = [top]
        for result in pool[1:]:
            if result.is_correction:
                filtered.append(result)
                continue
            other_tokens = set(tokenize(result.title))
            union = corr_tokens | other_tokens
            similarity = (
                len(corr_tokens & other_tokens) / float(len(union)) if union else 0.0
            )
            if similarity >= 0.45:
                continue
            filtered.append(result)
        pool = filtered

    q_tokens = lexical_query_tokens(query)
    native_query = not q_tokens
    if native_query:
        q_tokens = romanize_query_tokens(query)
    expanded = expand_query_tokens(q_tokens)
    q_bigrams = phrase_bigrams(q_tokens)

    candidates = _extract_candidates(pool)
    if not candidates:
        return _empty_answer(query)

    semantic_ok = False if is_summary_query(query) else _semantic_scores(candidates, embedder, query_vectors)
    top_doc_id = pool[0].doc_id
    for order, candidate in enumerate(candidates):
        candidate.order = order
        candidate.lexical = _lexical_candidate_score(
            candidate.text,
            query,
            q_tokens,
            expanded,
            q_bigrams,
            fuzzy=native_query,
        )
        position = 1.0 / (1.0 + 0.35 * candidate.sentence_index)
        prior = float(candidate.result.score)
        if semantic_ok:
            candidate.raw_score = (
                0.34 * candidate.semantic
                + 0.34 * candidate.lexical
                + 0.24 * prior
                + 0.08 * position
            )
        else:
            candidate.raw_score = (
                0.45 * candidate.lexical
                + 0.40 * prior
                + 0.15 * position
            )
        candidate.focus = _acronym_focus_bonus(query, candidate.text)
        candidate.subject_bonus = _subject_bonus(query, candidate)
        # Questions asking "how much / how many / when" are best answered by a
        # sentence or row that actually carries a number or a time span.
        closure_intent = bool(_CLOSURE_INTENT_RE.search(query))
        time_first = bool(
            re.search(
                r"\b(?:when|kab|kab\s+tak|kitne\s+din|kitna\s+samay|kitna\s+time|how\s+long|how\s+many\s+days)\b"
                r"|कब|कितने\s+दिन|कितना\s+समय|कितने\s+समय",
                str(query),
                re.I,
            )
        )
        if closure_intent:
            # "When can it be closed?" should prefer a sentence about closure
            # over a rate-table row or a maturity sentence that merely carries
            # a number of years.
            if _CLOSURE_TEXT_RE.search(candidate.text):
                candidate.intent_bonus = 0.10
        elif time_first:
            # "When / how many days" wants a duration, not a currency amount.
            if _DURATION_RE.search(candidate.text):
                candidate.answer_bonus = 0.07
        elif _NUMBER_INTENT_RE.search(query):
            if _ANSWER_NUMBER_RE.search(candidate.text):
                candidate.answer_bonus = 0.07
        rank = int(candidate.result.rank)
        if candidate.result.doc_id == top_doc_id:
            # Chunks of the top-ranked document are all strong candidates;
            # chunk rank only breaks ties inside that document.
            rank_bonus = 0.06 if rank == 1 else 0.02
        else:
            # Other documents must clearly beat the top document to lead.
            rank_bonus = 0.02 if rank == 2 else -0.03 * (rank - 2)
        candidate.adjusted = (
            candidate.raw_score
            + rank_bonus
            + candidate.focus
            + candidate.answer_bonus
            + candidate.intent_bonus
            + candidate.subject_bonus
        )

    ordered = sorted(
        candidates,
        key=lambda c: (-c.adjusted, c.result.rank, c.order),
    )
    lead = ordered[0]

    # ------------------------------------------------------------------
    # Citations (the lead source is always index 1)
    # ------------------------------------------------------------------
    sources: List[AnswerSource] = []
    source_lookup: Dict[Tuple[Any, ...], int] = {}

    def source_key(result: SearchResult) -> Tuple[Any, ...]:
        return (
            result.doc_id,
            result.page_start,
            result.page_end,
            result.kind,
            result.section if result.kind == "table" else "",
            result.source,
        )

    def cite(result: SearchResult) -> int:
        key = source_key(result)
        existing = source_lookup.get(key)
        if existing is not None:
            return existing
        index = len(sources) + 1
        source_lookup[key] = index
        title = result.title or result.doc_id
        sources.append(
            AnswerSource(
                index=index,
                doc_id=result.doc_id,
                title=title,
                citation=result.citation or title,
                source=result.source,
                source_link=result.source_link,
                page_start=result.page_start,
                page_end=result.page_end,
                kind=result.kind,
                is_correction=bool(result.is_correction),
            )
        )
        return index

    def make_item(candidate: _Candidate) -> AnswerItem:
        result = candidate.result
        index = cite(result)
        title = result.title or result.doc_id
        return AnswerItem(
            text=candidate.text,
            source_index=index,
            citation=result.citation or title,
            doc_id=result.doc_id,
            title=title,
            source_link=result.source_link,
            page_start=result.page_start,
            kind=candidate.kind,
            score=round(float(candidate.raw_score), 6),
        )

    # ------------------------------------------------------------------
    # Summary / overview mode ("summary", "what is this document about?")
    # ------------------------------------------------------------------
    if is_summary_query(query):
        primary_doc = pool[0].doc_id
        doc_results = sorted(
            [r for r in pool if r.doc_id == primary_doc],
            key=lambda r: (r.chunk_index, r.rank),
        )
        sections: List[str] = []
        for result in doc_results:
            section = str(result.section or "").strip()
            if (
                section
                and section not in sections
                and _norm_key(section) != _norm_key(result.title)
            ):
                sections.append(section)
        ordered_sentences: List[Tuple[str, SearchResult]] = []
        seen_sent: set = set()
        for result in doc_results:
            for sentence in _result_sentences(result):
                if not sentence or not sentence[0].isupper() or not sentence.endswith((".","?","!","।")) or len(sentence)>420 or sentence.count("|")>=2:continue
                key = _norm_key(sentence)
                if not key or key in seen_sent:
                    continue
                seen_sent.add(key)
                ordered_sentences.append((sentence, result))
        lead_sentence: Optional[Tuple[str, SearchResult]] = None
        for sentence, result in ordered_sentences:
            if len(sentence) >= 40 and not sentence.startswith(("Treat ", "Do not ", "Note ", "See ")):
                lead_sentence = (sentence, result)
                break
        if lead_sentence is None and ordered_sentences:
            lead_sentence = ordered_sentences[0]
        if lead_sentence is None:
            row_candidates = [
                c
                for c in candidates
                if c.result.doc_id == primary_doc and c.kind == "table_row"
            ]
            row_candidates.sort(key=lambda c: (c.result.chunk_index, c.row_index or 0))
            if row_candidates:
                lead_sentence = (row_candidates[0].text, row_candidates[0].result)
        if lead_sentence is None:
            return _empty_answer(query)
        sources.clear()
        source_lookup.clear()
        lead_text, lead_res = lead_sentence
        lead_idx = cite(lead_res)
        summary_points: List[Tuple[str, SearchResult]] = []
        used_chunks = {lead_res.chunk_index}
        used_sections = {lead_res.section}
        for sentence, result in ordered_sentences:
            if len(summary_points) >= 5:
                break
            if _norm_key(sentence) == _norm_key(lead_text):
                continue
            if result.chunk_index in used_chunks:
                continue
            if result.section in used_sections and len(used_sections) < 6:
                continue
            summary_points.append((sentence, result))
            used_chunks.add(result.chunk_index)
            used_sections.add(result.section)
        if len(summary_points) < 3:
            for sentence, result in ordered_sentences:
                if len(summary_points) >= 3:
                    break
                if _norm_key(sentence) == _norm_key(lead_text):
                    continue
                if any(_norm_key(sentence) == _norm_key(item[0]) for item in summary_points):
                    continue
                summary_points.append((sentence, result))
        summary = f"{lead_text} [{lead_idx}]"
        segments = [
            TextSegment(text=lead_text, highlight=True),
            TextSegment(text=f" [{lead_idx}]", highlight=False),
        ]
        key_items: List[AnswerItem] = []
        for sentence, result in summary_points:
            idx = cite(result)
            title = result.title or result.doc_id
            key_items.append(
                AnswerItem(
                    text=sentence,
                    source_index=idx,
                    citation=result.citation or title,
                    doc_id=result.doc_id,
                    title=title,
                    source_link=result.source_link,
                    page_start=result.page_start,
                    kind="sentence",
                    score=0.0,
                )
            )
        highlights: List[AnswerHighlight] = [
            AnswerHighlight(
                text=lead_text,
                source_index=lead_idx,
                doc_id=lead_res.doc_id,
                title=lead_res.title or lead_res.doc_id,
                citation=lead_res.citation or lead_res.title or lead_res.doc_id,
                source_link=lead_res.source_link,
                kind="sentence",
                primary=True,
            )
        ]
        for item in key_items[:2]:
            highlights.append(
                AnswerHighlight(
                    text=item.text,
                    source_index=item.source_index,
                    doc_id=item.doc_id,
                    title=item.title,
                    citation=item.citation,
                    source_link=item.source_link,
                    kind="sentence",
                    primary=False,
                )
            )
        return Answer(
            query=query,
            primary_source=sources[0] if sources else None,
            summary=summary,
            summary_segments=tuple(segments),
            key_points=tuple(key_items),
            steps=(),
            table=None,
            sources=tuple(sources),
            highlights=tuple(highlights),
            mode="summary",
            direct_answer="",
            sections=tuple(sections[:10]),
        )

    # ------------------------------------------------------------------
    # Computed answers: exact totals / row counts over indexed tables
    # ------------------------------------------------------------------
    count_intent = bool(_COUNT_INTENT_RE.search(query)) and not bool(
        _UNIT_AFTER_HOW_MANY_RE.search(query)
    )
    total_intent = bool(_TOTAL_INTENT_RE.search(query))
    if total_intent or count_intent:
        q_terms = [t for t in dict.fromkeys(q_tokens) if t not in _INTENT_WORDS]
        groups: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for result in pool:
            stats = result.table_stats if isinstance(result.table_stats, dict) else None
            if not stats:
                continue
            key = _table_group_key(result)
            if key is None:
                continue
            table = result.table if isinstance(result.table, dict) else {}
            rows = [
                row if isinstance(row, (list, tuple)) else [row]
                for row in table.get("rows", [])
            ]
            score = _table_match_score(
                q_terms,
                str(stats.get("caption") or result.section or ""),
                [str(h) for h in stats.get("headers") or []],
                rows,
                result.score,
            )
            if key in groups:
                groups[key]["rows"].extend(rows)
                groups[key]["score"] = max(groups[key]["score"], score)
                continue
            groups[key] = {
                "result": result,
                "stats": stats,
                "score": score,
                "rows": rows,
            }
        if groups:
            _, best_group = max(groups.items(), key=lambda item: item[1]["score"])
            threshold = 0.45 if count_intent else 0.35
            if best_group["score"] >= threshold:
                result = best_group["result"]
                stats = best_group["stats"]
                caption = str(
                    stats.get("caption")
                    or result.section
                    or result.title
                    or result.doc_id
                )
                headers = [str(h) for h in stats.get("headers") or []]
                row_count = int(stats.get("row_count") or 0)
                column: Optional[str] = None
                if not count_intent:
                    column = _choose_total_column(
                        headers,
                        q_terms,
                        stats,
                        number_intent=bool(_NUMBER_INTENT_RE.search(query)),
                    )
                if count_intent or column is not None:
                    sources.clear()
                    source_lookup.clear()
                    table_index = cite(result)
                    all_rows = best_group["rows"]
                    display_rows = tuple(
                        tuple(
                            str(row[j]) if j < len(row) else ""
                            for j in range(len(headers))
                        )
                        for row in all_rows[:8]
                    )
                    table_obj = AnswerTable(
                        headers=tuple(headers),
                        rows=display_rows,
                        highlighted_rows=tuple(range(len(display_rows))),
                        source_index=table_index,
                        doc_id=result.doc_id,
                        title=result.title or result.doc_id,
                        citation=result.citation or result.title or result.doc_id,
                        source_link=result.source_link,
                        caption=caption,
                        page_start=result.page_start,
                        is_correction=bool(result.is_correction),
                    )
                    if count_intent:
                        direct = str(row_count)
                        summary = f"{caption or result.title or 'The table'} has {row_count} row(s). [{table_index}]"
                        mode = "count"
                    else:
                        info = (stats.get("columns") or {}).get(column or "") or {}
                        total = float(info.get("sum") or 0.0)
                        count = int(info.get("count") or 0)
                        currency = bool(info.get("currency"))
                        formatted = _format_indian_number(total, currency=currency)
                        direct = formatted
                        summary = (
                            f"Total {column} in {caption}: {formatted} across {count} row(s). "
                            f"[{table_index}]"
                        )
                        mode = "aggregate"
                    body = summary.rsplit(f" [{table_index}]", 1)[0]
                    segments = (
                        TextSegment(text=body, highlight=True),
                        TextSegment(text=f" [{table_index}]", highlight=False),
                    )
                    highlights = (
                        AnswerHighlight(
                            text=body,
                            source_index=table_index,
                            doc_id=result.doc_id,
                            title=result.title or result.doc_id,
                            citation=result.citation or result.title or result.doc_id,
                            source_link=result.source_link,
                            kind="table_row",
                            primary=True,
                        ),
                    )
                    return Answer(
                        query=query,
                        primary_source=sources[0] if sources else None,
                        summary=summary,
                        summary_segments=segments,
                        key_points=(),
                        steps=(),
                        table=table_obj,
                        sources=tuple(sources),
                        highlights=highlights,
                        mode=mode,
                        direct_answer=direct,
                        sections=(),
                    )

    lead_index = cite(lead.result)

    # Optional second sentence from the same source gives the lead context.
    extras: List[_Candidate] = []
    if lead.kind == "sentence":
        lead_has_id = bool(re.search(r"\b[A-Z]{2,5}-\d+\b", lead.text))
        for candidate in ordered[1:]:
            if candidate is lead or candidate.kind != "sentence":
                continue
            if candidate.result is not lead.result:
                continue
            if candidate.order <= lead.order:
                continue
            if candidate.adjusted < lead.adjusted * 0.84:
                # For "which ..." questions the lead sentence may be context
                # (e.g. an email subject) while the next sentence carries the
                # actual IDs; allow that sentence into the summary.
                if not (
                    not lead_has_id
                    and re.search(r"\b[A-Z]{2,5}-\d+\b", candidate.text)
                    and candidate.lexical >= 0.3
                    and candidate.adjusted >= 0.72 * lead.adjusted
                ):
                    continue
            if _is_duplicate(candidate, [lead]):
                continue
            if len(lead.text) + len(candidate.text) > 440:
                continue
            extras.append(candidate)
            break

    used: List[_Candidate] = [lead] + extras
    remaining = [c for c in ordered if c not in used]

    # A candidate is allowed into the answer only if it is close to the lead
    # score AND topically tied to it:
    # * same document as the lead: at least some direct lexical overlap with
    #   the query, or a semantic score close to the lead's (this second path
    #   is what lets Hindi/Indic queries, which have no English lexical
    #   overlap, still collect supporting points);
    # * a different document: only when that document itself ranked almost
    #   as high as the lead document and the sentence shares query terms.
    # This keeps points from an unrelated scheme/corrigendum out of answers.
    query_acronyms = bool(
        set(TOKEN_RE.findall(str(query).lower())) & set(_ACRONYM_EXPANSIONS)
    )
    multi_entity = bool(
        re.search(
            r"\b(?:and|or|vs\.?|versus|compare|both|plus)\b|,|और|या|आणि|এবং|மற்றும்|మరియు|ಮತ್ತು|અને|ਅਤੇ|ഒപ്പം|ଏବଂ",
            str(query),
            re.I,
        )
    )

    def is_relevant(
        candidate: _Candidate, ratio: float, *, semantic_any: bool = False
    ) -> bool:
        if candidate.adjusted < ratio * lead.adjusted:
            return False
        if candidate.result.doc_id == lead.result.doc_id:
            if (
                query_acronyms
                and lead.kind == "table_row"
                and candidate.focus <= 0.0
                and candidate.lexical < 0.32
            ):
                return False
            if (
                lead.kind == "table_row"
                and candidate.kind == "sentence"
                and candidate.lexical < 0.45
                and candidate.focus <= 0.0
            ):
                return False
            if candidate.lexical >= 0.32:
                return True
            if (
                semantic_ok
                and candidate.semantic >= lead.semantic - 0.065
                and (native_query or candidate.result is lead.result or semantic_any)
            ):
                return True
            return False
        if candidate.result.score < lead.result.score - 0.025:
            return False
        # When the user typed an acronym (NSC, PPF, KVP, ...), only pull in
        # supporting points from other documents that actually spell it out;
        # otherwise a generic page about another scheme's closure leaks in.
        if query_acronyms and candidate.focus <= 0.0:
            return False
        if candidate.lexical >= 0.35:
            return True
        if native_query and semantic_ok and candidate.semantic >= lead.semantic - 0.03:
            return True
        return False

    # ------------------------------------------------------------------
    # Table selection: the table shown must be the one that produced the
    # lead table row, or the table owning the best-scoring row candidate.
    # ------------------------------------------------------------------
    table_result: Optional[SearchResult] = None
    if lead.kind == "table_row" and isinstance(lead.result.table, dict):
        table_result = lead.result
    else:
        best_row_adjusted = -1.0
        for result in pool:
            table = result.table if isinstance(result.table, dict) else None
            if not (table and table.get("headers") and table.get("rows")):
                continue
            row_best = max(
                (
                    c.adjusted
                    for c in candidates
                    if c.kind == "table_row" and c.result is result
                ),
                default=0.0,
            )
            if row_best > best_row_adjusted:
                best_row_adjusted = row_best
                table_result = result
    best_table_adj = 0.0
    best_table_row_lexical = 0.0
    if table_result is not None:
        table_row_candidates = [
            c
            for c in candidates
            if c.kind == "table_row" and c.result is table_result
        ]
        best_table_adj = max(
            (c.adjusted for c in table_row_candidates), default=0.0
        )
        best_table_row_lexical = max(
            (c.lexical for c in table_row_candidates), default=0.0
        )
    table_intent = bool(_TABLE_INTENT_RE.search(query))
    same_doc_table = (
        table_result is not None and table_result.doc_id == lead.result.doc_id
    )
    show_table = bool(
        table_result is not None
        and best_table_adj > 0.0
        and (
            lead.kind == "table_row"
            or table_result.rank == 1
            or (
                table_intent
                and same_doc_table
                and best_table_adj >= 0.72 * lead.adjusted
                and best_table_row_lexical >= 0.45
            )
        )
    )

    # ------------------------------------------------------------------
    # Steps for "how do I ..." questions
    # ------------------------------------------------------------------
    steps: List[_Candidate] = []
    if _HOWTO_RE.search(query):
        procedural = [
            c
            for c in remaining
            if c.kind == "sentence"
            and _ACTION_RE.search(c.text)
            and _INSTRUCTION_RE.search(c.text)
            and is_relevant(c, 0.55, semantic_any=True)
            and not _is_duplicate(c, used)
        ]
        procedural = sorted(procedural, key=lambda c: (-c.adjusted, c.order))[:5]
        # Present steps in document order (source rank, then sentence order).
        procedural.sort(key=lambda c: (c.result.rank, c.order))
        steps = procedural
        used.extend(steps)
        remaining = [c for c in remaining if c not in used]

    # ------------------------------------------------------------------
    # Key details (diverse across sources, deduplicated)
    # ------------------------------------------------------------------
    key_points: List[_Candidate] = []
    for candidate in remaining:
        if len(key_points) >= 5:
            break
        if show_table and candidate.kind == "table_row":
            # Allow a second strongly relevant row only for multi-entity
            # questions (e.g. "paper rolls and ink cartons").
            if (
                not multi_entity
                or candidate.lexical < 0.55
                or candidate.adjusted < 0.72 * lead.adjusted
            ):
                continue
        if not is_relevant(candidate, 0.62):
            continue
        if _is_duplicate(candidate, used):
            continue
        same_source = sum(
            1 for selected in key_points if selected.result.doc_id == candidate.result.doc_id
        )
        if same_source >= 2:
            continue
        key_points.append(candidate)
        used.append(candidate)
    if len(key_points) < 3:
        for candidate in remaining:
            if candidate in key_points or len(key_points) >= 3:
                continue
            if show_table and candidate.kind == "table_row":
                continue
            if not is_relevant(candidate, 0.52):
                continue
            if _is_duplicate(candidate, used):
                continue
            key_points.append(candidate)
            used.append(candidate)

    # ------------------------------------------------------------------
    # Table excerpt with highlighted rows
    # ------------------------------------------------------------------
    table_obj: Optional[AnswerTable] = None
    if show_table and table_result is not None:
        table = table_result.table or {}
        headers = tuple(str(h) for h in table.get("headers", []))
        all_rows = [
            row if isinstance(row, (list, tuple)) else [row]
            for row in table.get("rows", [])
        ]
        table_candidates = [
            c
            for c in candidates
            if c.kind == "table_row" and c.result is table_result and c.row_index is not None
        ]
        highlighted = [
            c for c in used if c.kind == "table_row" and c.result is table_result
        ]
        if not highlighted:
            highlighted = sorted(table_candidates, key=lambda c: -c.adjusted)[:1]
        elif multi_entity:
            for candidate in sorted(table_candidates, key=lambda c: -c.adjusted):
                if len(highlighted) >= 3:
                    break
                if candidate in highlighted:
                    continue
                if (
                    candidate.adjusted >= 0.72 * lead.adjusted
                    and candidate.lexical >= 0.55
                ):
                    highlighted.append(candidate)
        highlighted_indices = sorted(
            {int(c.row_index) for c in highlighted if c.row_index is not None}
        )[:3]

        if len(all_rows) > 8:
            keep: set = set()
            for hi in highlighted_indices:
                keep.update(range(max(0, hi - 1), min(len(all_rows), hi + 2)))
            for index in range(len(all_rows)):
                if len(keep) >= 6:
                    break
                keep.add(index)
            display_indices = sorted(keep)[:8]
            display_rows = tuple(
                tuple(
                    str(all_rows[i][j]) if j < len(all_rows[i]) else ""
                    for j in range(len(headers))
                )
                for i in display_indices
            )
            remap = {old: new for new, old in enumerate(display_indices)}
            highlighted_display = tuple(
                sorted(remap[hi] for hi in highlighted_indices if hi in remap)
            )
        else:
            display_rows = tuple(
                tuple(
                    str(row[j]) if j < len(row) else ""
                    for j in range(len(headers))
                )
                for row in all_rows
            )
            highlighted_display = tuple(
                hi for hi in highlighted_indices if 0 <= hi < len(display_rows)
            )

        table_index = cite(table_result)
        table_obj = AnswerTable(
            headers=headers,
            rows=display_rows,
            highlighted_rows=highlighted_display,
            source_index=table_index,
            doc_id=table_result.doc_id,
            title=table_result.title or table_result.doc_id,
            citation=table_result.citation or table_result.title or table_result.doc_id,
            source_link=table_result.source_link,
            caption=str(table.get("caption") or table_result.section or ""),
            page_start=table_result.page_start,
            is_correction=bool(table_result.is_correction),
        )

    # ------------------------------------------------------------------
    # Final answer payload
    # ------------------------------------------------------------------
    step_items = tuple(make_item(c) for c in steps)
    key_items = tuple(make_item(c) for c in key_points)

    summary_parts = [lead.text] + [c.text for c in extras] + [f"[{lead_index}]"]
    summary = " ".join(part for part in summary_parts if part)
    segments: List[TextSegment] = [TextSegment(text=lead.text, highlight=True)]
    for extra in extras:
        segments.append(TextSegment(text=" " + extra.text, highlight=False))
    segments.append(TextSegment(text=f" [{lead_index}]", highlight=False))

    highlight_candidates = sorted(
        [c for c in steps + key_points if c.kind == "sentence"],
        key=lambda c: -c.raw_score,
    )
    highlights: List[AnswerHighlight] = [
        AnswerHighlight(
            text=lead.text,
            source_index=lead_index,
            doc_id=lead.result.doc_id,
            title=lead.result.title or lead.result.doc_id,
            citation=lead.result.citation or lead.result.title or lead.result.doc_id,
            source_link=lead.result.source_link,
            kind=lead.kind,
            primary=True,
        )
    ]
    for candidate in highlight_candidates:
        if len(highlights) >= 3:
            break
        if candidate.adjusted < 0.80 * lead.adjusted:
            continue
        result = candidate.result
        index = cite(result)
        highlights.append(
            AnswerHighlight(
                text=candidate.text,
                source_index=index,
                doc_id=result.doc_id,
                title=result.title or result.doc_id,
                citation=result.citation or result.title or result.doc_id,
                source_link=result.source_link,
                kind=candidate.kind,
                primary=False,
            )
        )

    if table_obj is not None and (lead.kind == "table_row" or table_result.rank == 1):
        mode = "table"
    elif step_items:
        mode = "steps"
    elif table_obj is not None:
        mode = "table"
    else:
        mode = "general"

    direct_answer = _extract_direct_answer(
        query,
        lead,
        q_tokens,
        number_intent=bool(_NUMBER_INTENT_RE.search(query)),
        time_intent=bool(_TIME_INTENT_RE.search(query)),
        extra_texts=[c.text for c in extras] + [c.text for c in key_points],
    )
    # Multi-entity table questions ("paper rolls and ink cartons") get a
    # combined exact answer from all highlighted rows.
    if (
        multi_entity
        and direct_answer
        and lead.kind == "table_row"
        and table_obj is not None
        and len(table_obj.highlighted_rows) > 1
        and isinstance(lead.result.table, dict)
        and lead.row_index is not None
    ):
        lead_rows = lead.result.table.get("rows", [])
        if 0 <= lead.row_index < len(lead_rows):
            lead_row = lead_rows[lead.row_index]
            if isinstance(lead_row, (list, tuple)):
                column = next(
                    (
                        j
                        for j in range(1, len(lead_row))
                        if str(lead_row[j]).strip() == direct_answer
                    ),
                    None,
                )
                if column is not None:
                    parts: List[str] = []
                    for display_index in table_obj.highlighted_rows:
                        if display_index >= len(table_obj.rows):
                            continue
                        values = table_obj.rows[display_index]
                        subject = values[0] if values else ""
                        value = values[column] if column < len(values) else ""
                        if subject and value:
                            parts.append(f"{subject}: {value}")
                    if len(parts) > 1:
                        direct_answer = "; ".join(parts)

    return Answer(
        query=query,
        primary_source=sources[0] if sources else None,
        summary=summary,
        summary_segments=tuple(segments),
        key_points=key_items,
        steps=step_items,
        table=table_obj,
        sources=tuple(sources),
        highlights=tuple(highlights),
        mode=mode,
        direct_answer=direct_answer,
        sections=(),
    )
