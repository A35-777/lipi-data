"""
lipi-data-mini (Gen 4, v4.1.0) — Multi-Script NLP, Variable Script,
Agglutinative Stemming, Constraint Extraction & Answer-Type Parser.
Pure Python stdlib (zero heavy dependencies), ultra-fast (< 1 ms on CPU).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_SCRIPT_RANGES_IAST = re.compile(r"[āīūṛṝḷṃṁḥṅñṭḍṇśṣĀĪŪṚṜḶṂṀḤṄÑṬḌṆŚṢ]")

SCRIPT_RANGES: List[Tuple[str, re.Pattern]] = [
    ("devanagari", re.compile(r"[\u0900-\u097F]")),
    ("bengali", re.compile(r"[\u0980-\u09FF]")),
    ("gurmukhi", re.compile(r"[\u0A00-\u0A7F]")),
    ("gujarati", re.compile(r"[\u0A80-\u0AFF]")),
    ("odia", re.compile(r"[\u0B00-\u0B7F]")),
    ("tamil", re.compile(r"[\u0B80-\u0BFF]")),
    ("telugu", re.compile(r"[\u0C00-\u0C7F]")),
    ("kannada", re.compile(r"[\u0C80-\u0CFF]")),
    ("malayalam", re.compile(r"[\u0D00-\u0D7F]")),
    ("perso_arabic", re.compile(r"[\u0600-\u06FF]")),
    ("ol_chiki", re.compile(r"[\u1C50-\u1C7F]")),
]

SUPPORTED_SCRIPTS = {
    "auto", "romanized", "native", "mixed", "latin", "iast",
    "devanagari", "bengali", "gurmukhi", "gujarati", "odia",
    "tamil", "telugu", "kannada", "malayalam", "perso_arabic", "shahmukhi", "ol_chiki",
}

LANGUAGE_SCRIPTS: Dict[str, List[str]] = {
    "hi": ["romanized", "devanagari"],
    "mr": ["romanized", "devanagari"],
    "ne": ["romanized", "devanagari"],
    "sa": ["romanized", "devanagari"],
    "bn": ["romanized", "bengali"],
    "as": ["romanized", "bengali"],
    "ta": ["romanized", "tamil"],
    "te": ["romanized", "telugu"],
    "kn": ["romanized", "kannada"],
    "ml": ["romanized", "malayalam"],
    "gu": ["romanized", "gujarati"],
    "or": ["romanized", "odia"],
    "pa": ["romanized", "gurmukhi", "shahmukhi"],
    "ur": ["romanized", "perso_arabic"],
    "sd": ["romanized", "perso_arabic", "devanagari"],
    "ks": ["romanized", "perso_arabic", "devanagari"],
    "kok": ["romanized", "devanagari"],
    "mai": ["romanized", "devanagari"],
    "en": ["latin"],
}

_INDIC_AGGLUTINATIVE_SUFFIXES = (
    "ப்பட்டன", "ப்பட்டது", "வர்கள்", "களில்", "களுக்கு", "களின்", "ங்கள்", "க்கள்", "கள்", "க்கு", "இல்", "உடன்", "ஆக",
    "బడినవి", "ంచిన", "ులకు", "ులలో", "ులను", "ులు", "లకు", "లలో", "లను", "లు", "లో", "కు", "కి", "ని",
    "ಲಾಗಿದೆ", "ಗಳನ್ನು", "ಗಳಲ್ಲಿ", "ಗಳಿಗೆ", "ಗಳು", "ಲ್ಲಿ", "ಗೆ", "ನ್ನು", "ದ",
    "പ്പെടുന്നു", "കളിൽ", "കളുടെ", "കൾക്ക്", "കൾ", "യിൽ", "യ്ക്ക്", "ക്ക്", "ന്റെ",
)
_ROMAN_AGGLUTINATIVE_SUFFIXES = ("ukal", "ugal", "ngal", "alli", "ulu")

_ID_RE = re.compile(r"\b(?:[A-Z]{2,5}[-\s]?\d{2,6}(?:-\d+)?|[A-Za-z0-9]+-[A-Z0-9])\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20[0-3]\d)\b")
_MONTH_MAP = {
    "january": "jan", "jan": "jan",
    "february": "feb", "feb": "feb",
    "march": "mar", "mar": "mar",
    "april": "apr", "apr": "apr",
    "may": "may",
    "june": "jun", "jun": "jun",
    "july": "jul", "jul": "jul",
    "august": "aug", "aug": "aug",
    "september": "sep", "sept": "sep", "sep": "sep",
    "october": "oct", "oct": "oct",
    "november": "nov", "nov": "nov",
    "december": "dec", "dec": "dec",
}
_NEGATION_RE = re.compile(
    r"\b(?:not|without|excluding|except|never|neither|nahi|nhi|nahin|bina|mat|illai|ledu|kadu|alla)\b",
    re.IGNORECASE,
)
_NO_PREFIX_RE = re.compile(r"\bno\s+(?:[a-z]+)", re.IGNORECASE)

# Proper multi-word entities in queries (e.g. "XYZ Corp", "Shree Traders", "Acme Ltd")
_CAP_ENTITY_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&]*(?:\s+(?:Corp|Corporation|Ltd|Limited|Pvt|Inc|LLC|LLP|Group|Traders|Builders|Infra|Logistics|Industries|Packaging|Construction|Constructions|Steel|Motors|Enterprises|Solutions|Co|[A-Z][A-Za-z0-9&-]*)){1,3})\b"
)
_TITLE_STOP = {
    "What", "When", "Where", "Who", "Which", "Why", "How", "Show", "Give", "Tell",
    "Find", "List", "Compare", "Total", "Current", "Previous", "Last", "Next",
    "Yesterday", "Today", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
}


def tokenize(text: str) -> List[str]:
    """Unicode-safe tokenizer preserving all Indic scripts and splitting underscores."""
    return [
        t
        for t in re.split(
            r"(?:_|[^\w\u0900-\u0DFF\u0600-\u06FF\u1C50-\u1C7F])+",
            text.lower(),
            flags=re.UNICODE,
        )
        if t
    ]


def strip_agglutinative_suffix(word: str) -> str:
    """Light stemmer for agglutinative South Indian suffixes & English plurals."""
    if len(word) <= 3:
        return word
    if not word.isascii():
        for suf in _INDIC_AGGLUTINATIVE_SUFFIXES:
            if word.endswith(suf) and len(word) - len(suf) >= 3:
                return word[: -len(suf)]
        return word
    for suf in _ROMAN_AGGLUTINATIVE_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    if len(word) > 4:
        if word.endswith("ies"):
            return word[:-3] + "y"
        if word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
    return word


def detect_scripts(text: str) -> List[str]:
    found: List[str] = []
    for name, rx in SCRIPT_RANGES:
        if rx.search(text):
            found.append(name)
    if _SCRIPT_RANGES_IAST.search(text):
        found.append("iast")
    elif re.search(r"[a-zA-Z]", text):
        found.append("latin")
    return found or ["latin"]


def _edit_distance_le1(a: str, b: str) -> bool:
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] != b[j]:
            if skipped:
                return False
            skipped = True
            j += 1
        else:
            i += 1
            j += 1
    return True


def _squeeze_repeats(word: str) -> str:
    return re.sub(r"(.)\1+", r"\1", word)


@dataclass
class QueryConstraints:
    required_ids: List[str] = field(default_factory=list)
    required_entities: List[str] = field(default_factory=list)
    required_years: List[str] = field(default_factory=list)
    required_months: List[str] = field(default_factory=list)
    time_period: Optional[str] = None  # last_year | last_month | this_month | yesterday | today
    has_negation: bool = False
    negated_phrase: Optional[str] = None
    answer_type: str = "fact"          # money | quantity | date | person_org | location | reason | fact


@dataclass
class ParsedQuery:
    raw: str
    requested_script: str
    detected_scripts: List[str]
    resolved_script: str
    is_mixed_script: bool
    concepts: List[str] = field(default_factory=list)
    matched_aliases: List[Tuple[str, str]] = field(default_factory=list)
    fuzzy_matches: List[Tuple[str, str]] = field(default_factory=list)
    expanded_terms: List[str] = field(default_factory=list)
    content_terms: List[str] = field(default_factory=list)  # Non-expanded query content words
    intent: str = "fact"
    time_filter: Optional[str] = None
    raw_nouns: List[str] = field(default_factory=list)
    entity_hints: List[str] = field(default_factory=list)
    constraints: QueryConstraints = field(default_factory=QueryConstraints)


class ConceptNLP:
    """Fast, pure-Python multi-script concept mapper & constraint parser."""

    def __init__(self, concepts_path: Optional[Path] = None) -> None:
        path = concepts_path or (Path(__file__).resolve().parent / "data" / "concepts.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.concepts: Dict[str, Dict[str, List[str]]] = raw.get("concepts", {})
        self.stopwords: Set[str] = set(raw.get("stopwords", []))

        self.phrase_index: List[Tuple[str, str]] = []
        self.word_index: Dict[str, str] = {}
        self.stem_index: Dict[str, str] = {}
        self.squeezed_index: Dict[str, str] = {}
        self.ascii_aliases: List[Tuple[str, str]] = []
        self.indic_aliases: List[Tuple[str, str]] = []

        for cid, info in self.concepts.items():
            for eng in info.get("english", []):
                e = eng.lower()
                if " " in e:
                    self.phrase_index.append((e, cid))
                else:
                    self.word_index.setdefault(e, cid)
                    self.stem_index.setdefault(strip_agglutinative_suffix(e), cid)
            for alias in info.get("aliases", []):
                a = alias.lower().strip()
                if " " in a:
                    self.phrase_index.append((a, cid))
                else:
                    self.word_index[a] = cid
                    self.stem_index.setdefault(strip_agglutinative_suffix(a), cid)
                    self.squeezed_index[_squeeze_repeats(a)] = cid
                    if a.isascii() and len(a) >= 4:
                        self.ascii_aliases.append((a, cid))
                    elif not a.isascii() and len(a) >= 4:
                        self.indic_aliases.append((a, cid))

        self.phrase_index.sort(key=lambda x: len(x[0]), reverse=True)

    def add_alias(self, concept_id: str, alias: str, english: Optional[List[str]] = None) -> None:
        cid = concept_id.strip().lower()
        a = alias.strip().lower()
        if cid not in self.concepts:
            self.concepts[cid] = {"english": english or [cid], "aliases": []}
            for eng in self.concepts[cid]["english"]:
                self.word_index.setdefault(eng.lower(), cid)
        self.concepts[cid]["aliases"].append(a)
        if " " in a:
            self.phrase_index.append((a, cid))
            self.phrase_index.sort(key=lambda x: len(x[0]), reverse=True)
        else:
            self.word_index[a] = cid
            self.stem_index.setdefault(strip_agglutinative_suffix(a), cid)
            self.squeezed_index[_squeeze_repeats(a)] = cid
            if a.isascii() and len(a) >= 4:
                self.ascii_aliases.append((a, cid))
            elif not a.isascii() and len(a) >= 4:
                self.indic_aliases.append((a, cid))

    def resolve_script(self, detected_scripts: List[str], requested: str = "auto") -> str:
        req = (requested or "auto").lower().strip()
        if req not in SUPPORTED_SCRIPTS:
            req = "auto"
        if req != "auto":
            return req
        if len(detected_scripts) > 1:
            return "mixed"
        if detected_scripts[0] == "latin":
            return "romanized"
        return detected_scripts[0]

    def _match_token_to_concept(self, tok: str) -> Optional[Tuple[str, str, bool]]:
        if tok in self.word_index:
            return (self.word_index[tok], tok, False)

        stem = strip_agglutinative_suffix(tok)
        if stem != tok:
            if stem in self.word_index:
                return (self.word_index[stem], f"{tok}->{stem}", True)
            if stem in self.stem_index:
                return (self.stem_index[stem], f"{tok}~{stem}", True)

        sq = _squeeze_repeats(tok)
        if sq in self.squeezed_index:
            return (self.squeezed_index[sq], f"{tok}->{sq}", True)

        if not tok.isascii() and len(tok) >= 4:
            for alias, cid in self.indic_aliases:
                if len(alias) >= 4 and (tok.startswith(alias[:4]) or alias.startswith(tok[:4])):
                    if abs(len(tok) - len(alias)) <= 6:
                        return (cid, f"{tok}~{alias}", True)

        if tok.isascii() and len(tok) >= 4 and tok not in self.stopwords:
            for alias, cid in self.ascii_aliases:
                if abs(len(tok) - len(alias)) <= 1 and tok[0] == alias[0]:
                    if _edit_distance_le1(tok, alias):
                        return (cid, f"{tok}~{alias}", True)
        return None

    def _extract_constraints(self, query: str, concepts_found: List[str], unmatched_nonstop: List[str]) -> QueryConstraints:
        ql = query.lower()
        toks = tokenize(query)

        # 1. Explicit IDs (INV-882, inv 999, PO-4410, TRK-104, Resin-B)
        req_ids: List[str] = []
        for m in _ID_RE.finditer(query):
            raw_id = re.sub(r"\s+", "-", m.group(0).strip().lower())
            if raw_id not in req_ids:
                req_ids.append(raw_id)

        # 2. Explicit years & months
        req_years = list(dict.fromkeys(_YEAR_RE.findall(query)))
        req_months: List[str] = []
        for t in toks:
            if t in _MONTH_MAP and _MONTH_MAP[t] not in req_months:
                req_months.append(_MONTH_MAP[t])

        # Time period (parse BEFORE min/max!)
        time_period: Optional[str] = None
        if re.search(r"\b(?:last|previous)\s+year\b", ql):
            time_period = "last_year"
        elif "previous_month" in concepts_found or re.search(r"\b(?:last|previous)\s+month\b", ql):
            time_period = "previous_month"
        elif "current_month" in concepts_found or re.search(r"\b(?:this|current)\s+month\b", ql):
            time_period = "current_month"
        elif "yesterday" in concepts_found:
            time_period = "yesterday"
        elif "today" in concepts_found:
            time_period = "today"

        # 3. Multi-word capitalized entities (e.g., "XYZ Corp", "Shree Traders", "Acme Ltd")
        req_entities: List[str] = []
        for m in _CAP_ENTITY_RE.finditer(query):
            ent = m.group(1).strip()
            first = ent.split()[0]
            if first in _TITLE_STOP:
                parts = ent.split()[1:]
                ent = " ".join(parts) if parts else ""
            if ent and len(ent) >= 3:
                ent_l = ent.lower()
                if ent_l not in _MONTH_MAP and ent_l not in req_entities:
                    req_entities.append(ent_l)

        # Also check "from/for/of/by <Company>" when user didn't capitalize
        for m in re.finditer(r"\b(?:from|not from|excluding|except|by|for|company|customer|vendor)\s+([a-z0-9][a-z0-9-]{2,24})\b", ql):
            cand = m.group(1).strip()
            if (
                cand not in self.stopwords
                and cand not in self.word_index
                and cand not in _MONTH_MAP
                and not cand.isdigit()
                and cand not in req_entities
            ):
                req_entities.append(cand)

        # 4. Negation detection (excluding benign idiom "nahi aaya" / "not received" which means pending)
        has_neg = False
        neg_phrase = None
        if "neg_missing" not in concepts_found:
            m_neg = _NEGATION_RE.search(ql) or _NO_PREFIX_RE.search(ql)
            if m_neg:
                has_neg = True
                neg_phrase = m_neg.group(0).strip().lower()

        # 5. Expected answer_type
        cset = set(concepts_found)
        if re.search(r"\b(?:who|driver|owner|manager|customer|vendor|supplier|person)\b", ql) or ("who_which" in cset and any(w in ql for w in ("driver", "who", "customer", "vendor", "supplier", "kaun", "kisne", "yaar", "evaru", "yaaru"))):
            ans_type = "person_org"
        elif re.search(r"\b(?:where|which\s+(?:depot|warehouse|city|plant|hub|bay|gate|branch)|depot|location)\b", ql):
            ans_type = "location"
        elif "reason_why" in cset or re.search(r"\b(?:why|reason|cause)\b", ql):
            ans_type = "reason"
        elif "date_when" in cset and "quantity" not in cset:
            ans_type = "date"
        elif "quantity" in cset and re.search(r"\b(?:din|days?|bags?|drums?|tons?|units?|rows?|invoices?|orders?|trucks?|maal|kitne\s+din)\b", ql):
            ans_type = "quantity"
        elif cset & {"receivables", "expenses", "salary", "profit_sales", "tax_gst", "bank_receipts", "utilities_rent", "neg_missing"} or re.search(r"\b(?:amount|billed|cost|price|fee|charge|worth|value|rupees?|inr|rs|balance|outstanding|total\s+bill)\b", ql):
            ans_type = "money"
        elif "quantity" in cset or (cset & {"bags", "trucks"} and not re.search(r"\b(which|where|who)\b", ql)):
            ans_type = "quantity"
        else:
            ans_type = "fact"

        return QueryConstraints(
            required_ids=req_ids,
            required_entities=req_entities,
            required_years=req_years,
            required_months=req_months,
            time_period=time_period,
            has_negation=has_neg,
            negated_phrase=neg_phrase,
            answer_type=ans_type,
        )

    def parse(self, query: str, script: str = "auto") -> ParsedQuery:
        scripts = detect_scripts(query)
        resolved = self.resolve_script(scripts, script)
        is_mixed = len(scripts) > 1

        q_lower = query.lower()
        working = q_lower
        concepts_found: List[str] = []
        matched_aliases: List[Tuple[str, str]] = []
        fuzzy_matches: List[Tuple[str, str]] = []

        # 1. Longest phrase match first
        for phrase, cid in self.phrase_index:
            if phrase in working:
                if cid not in concepts_found:
                    concepts_found.append(cid)
                matched_aliases.append((phrase, cid))
                working = working.replace(phrase, " ")

        # 2. Single-token exact, agglutinative-stem, Indic-prefix, & fuzzy match
        raw_tokens = tokenize(query)
        remaining_tokens = tokenize(working)
        unmatched_nonstop: List[str] = []

        for tok in remaining_tokens:
            hit = self._match_token_to_concept(tok)
            if hit is not None:
                cid, note, is_fuzzy = hit
                if cid not in concepts_found:
                    concepts_found.append(cid)
                if is_fuzzy:
                    fuzzy_matches.append((tok, f"{note}->{cid}"))
                else:
                    matched_aliases.append((tok, cid))
            elif tok not in self.stopwords:
                unmatched_nonstop.append(tok)

        constraints = self._extract_constraints(query, concepts_found, unmatched_nonstop)

        # Preserve explicit IDs & non-stop tokens as entity hints
        id_hints = list(constraints.required_ids)
        entity_hints = list(dict.fromkeys(id_hints + constraints.required_entities + [t for t in unmatched_nonstop if len(t) >= 3]))

        # 3. Expand concepts to canonical English terms
        expanded: List[str] = []
        seen: Set[str] = set()
        for cid in concepts_found:
            for eng in self.concepts[cid].get("english", []):
                for t in tokenize(eng):
                    if t not in seen and t not in self.stopwords:
                        seen.add(t)
                        expanded.append(t)
        for tok in unmatched_nonstop:
            if tok not in seen:
                seen.add(tok)
                expanded.append(tok)
            st = strip_agglutinative_suffix(tok)
            if st != tok and st not in seen:
                seen.add(st)
                expanded.append(st)

        # Content terms actually written by the user (non-stopword)
        content_terms = list(dict.fromkeys(t for t in raw_tokens if t not in self.stopwords))

        # 4. Time filter & intent classification (time expressions checked BEFORE min/max!)
        cset = set(concepts_found)
        time_filter: Optional[str] = constraints.time_period

        if time_filter != "last_year" and "max_agg" in cset:
            intent = "max"
        elif time_filter != "last_year" and "min_agg" in cset and not (re.search(r"\blast\s+(?:year|month|week)\b", q_lower)):
            intent = "min"
        elif "avg_agg" in cset:
            intent = "avg"
        elif constraints.answer_type == "date":
            intent = "date"
        elif constraints.answer_type in ("person_org", "location", "reason"):
            intent = constraints.answer_type
        elif constraints.answer_type == "money":
            intent = "money"
        elif constraints.answer_type == "quantity":
            intent = "quantity"
        else:
            intent = "fact"

        raw_nouns = [
            t
            for t in raw_tokens
            if len(t) >= 3 and t not in self.stopwords and t.isascii()
            and t not in {"kal", "aaj", "kitna", "kitne", "kitni", "pichle", "mahine", "nahi", "nhi", "abhi", "tak"}
        ]

        return ParsedQuery(
            raw=query,
            requested_script=script,
            detected_scripts=scripts,
            resolved_script=resolved,
            is_mixed_script=is_mixed,
            concepts=concepts_found,
            matched_aliases=matched_aliases,
            fuzzy_matches=fuzzy_matches,
            expanded_terms=expanded,
            content_terms=content_terms,
            intent=intent,
            time_filter=time_filter,
            raw_nouns=raw_nouns,
            entity_hints=entity_hints,
            constraints=constraints,
        )
