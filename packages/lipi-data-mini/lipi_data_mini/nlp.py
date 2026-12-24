"""
lipi-data-mini (Gen 4.1) — Multi-Script NLP, Variable Script, Agglutinative
South-Indian Stemming & Compound Intent Parser.
Pure Python stdlib (zero heavy dependencies), ultra-fast (< 0.6 ms on CPU).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_SCRIPT_RANGES_IAST = re.compile(r"[āīūṛṝḷṃṁḥṅñṭḍṇśṣĀĪŪṚṜḶṂṀḤṄÑṬḌṆŚṢ]")

# Unicode script block ranges for variable-script detection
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
    "auto",
    "romanized",
    "native",
    "mixed",
    "latin",
    "iast",
    "devanagari",
    "bengali",
    "gurmukhi",
    "gujarati",
    "odia",
    "tamil",
    "telugu",
    "kannada",
    "malayalam",
    "perso_arabic",
    "shahmukhi",
    "ol_chiki",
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

# Agglutinative South-Indian native suffixes (longest first)
_INDIC_AGGLUTINATIVE_SUFFIXES = (
    # Tamil native
    "ப்பட்டன", "ப்பட்டது", "வர்கள்", "களில்", "களுக்கு", "களின்", "ங்கள்", "க்கள்", "கள்", "க்கு", "இல்", "உடன்", "ஆக",
    # Telugu native
    "బడినవి", "ంచిన", "ులకు", "ులలో", "ులను", "ులు", "లకు", "లలో", "లను", "లు", "లో", "కు", "కి", "ని",
    # Kannada native
    "ಲಾಗಿದೆ", "ಗಳನ್ನು", "ಗಳಲ್ಲಿ", "ಗಳಿಗೆ", "ಗಳು", "ಲ್ಲಿ", "ಗೆ", "ನ್ನು", "ದ",
    # Malayalam native
    "പ്പെടുന്നു", "കളിൽ", "കളുടെ", "കൾക്ക്", "കൾ", "യിൽ", "യ്ക്ക്", "ക്ക്", "ന്റെ",
)
# Safe Romanized Dravidian suffixes (avoid short 2-char endings like -ge/-il/-la/-ki/-ku that corrupt English words!)
_ROMAN_AGGLUTINATIVE_SUFFIXES = ("ukal", "ugal", "ngal", "alli", "ulu")

_ID_RE = re.compile(r"\b(?:[A-Z]{2,5}-\d{2,6}(?:-\d+)?|[A-Za-z0-9]+-[A-Z0-9])\b")


def tokenize(text: str) -> List[str]:
    """Unicode-safe tokenizer preserving all Indic scripts and splitting underscores for CSV columns."""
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
    """Light stemmer for agglutinative South Indian suffixes & English plurals without corrupting ASCII words."""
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
    intent: str = "fact"
    time_filter: Optional[str] = None
    raw_nouns: List[str] = field(default_factory=list)
    entity_hints: List[str] = field(default_factory=list)


class ConceptNLP:
    """Fast, pure-Python multi-script concept mapper & compound query parser."""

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
        """Returns (concept_id, match_note, is_fuzzy) if matched."""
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

        # Indic prefix-root match (handles South Indian agglutinative inflections)
        if not tok.isascii() and len(tok) >= 4:
            for alias, cid in self.indic_aliases:
                if len(alias) >= 4 and (tok.startswith(alias[:4]) or alias.startswith(tok[:4])):
                    if abs(len(tok) - len(alias)) <= 6:
                        return (cid, f"{tok}~{alias}", True)

        # ASCII edit-distance <= 1
        if tok.isascii() and len(tok) >= 4 and tok not in self.stopwords:
            for alias, cid in self.ascii_aliases:
                if abs(len(tok) - len(alias)) <= 1 and tok[0] == alias[0]:
                    if _edit_distance_le1(tok, alias):
                        return (cid, f"{tok}~{alias}", True)
        return None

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

        # Preserve explicit IDs like INV-882, Resin-B, PO-4410 as strong entity hints
        id_hints = [m.group(0).lower() for m in _ID_RE.finditer(query)]
        entity_hints = list(dict.fromkeys(id_hints + [t for t in unmatched_nonstop if len(t) >= 3]))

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

        # 4. Compound time filter & intent classification
        cset = set(concepts_found)
        time_filter: Optional[str] = None
        if "previous_month" in cset:
            time_filter = "previous_month"
        elif "current_month" in cset:
            time_filter = "current_month"
        elif "yesterday" in cset:
            time_filter = "yesterday"
        elif "today" in cset:
            time_filter = "today"

        if "max_agg" in cset:
            intent = "max"
        elif "min_agg" in cset:
            intent = "min"
        elif "avg_agg" in cset:
            intent = "avg"
        elif "date_when" in cset and "quantity" not in cset:
            intent = "date"
        elif cset & {"receivables", "expenses", "salary", "profit_sales", "tax_gst", "neg_missing"}:
            intent = "money"
        elif "quantity" in cset:
            intent = "quantity"
        elif "who_which" in cset:
            intent = "entity"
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
            intent=intent,
            time_filter=time_filter,
            raw_nouns=raw_nouns,
            entity_hints=entity_hints,
        )
