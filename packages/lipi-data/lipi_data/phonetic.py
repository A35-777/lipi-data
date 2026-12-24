"""
lipi-data (Gen 4) — Fast Messy-Query Normalizer, Phonetic Folding,
Consonant-Skeleton Matcher & Precomputed Character N-Gram Index.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

# Ordered phonetic equivalence rules for Romanized Indian languages
_PHONETIC_RULES: List[Tuple[str, str]] = [
    (r"ph", "f"),
    (r"bh", "b"),
    (r"dh", "d"),
    (r"th", "t"),
    (r"gh", "g"),
    (r"kh", "k"),
    (r"chh", "c"),
    (r"ch", "c"),
    (r"sh", "s"),
    (r"zh", "l"),
    (r"q", "k"),
    (r"w", "v"),
    (r"z", "j"),
    (r"ee", "i"),
    (r"ii", "i"),
    (r"oo", "u"),
    (r"uu", "u"),
    (r"aa", "a"),
    (r"ai", "e"),
    (r"ay", "e"),
    (r"ey", "e"),
    (r"y", "i"),
]

# Precompiled regexes for speed
_COMPILED_PHONETIC = [(re.compile(pat), repl) for pat, repl in _PHONETIC_RULES]
_RE_NON_ALNUM = re.compile(r"[^a-z0-9]")
_RE_REPEAT = re.compile(r"(.)\1+")
_RE_WS = re.compile(r"\s+")
_RE_ID_SPACE = re.compile(r"\b(inv|po|trk|dsp|rec|exp|sku)\s+(\d{2,6})\b", re.IGNORECASE)
_RE_NOISE_PUNCT = re.compile(r"(?<!\d)\.(?!\d)|[!?,\;:~`*#^]+")
_RE_VOWELS_MID = re.compile(r"(?<!^)[aeiou]")

# Common messy chat/SMS/WhatsApp shorthand & filler words
_MESSY_REPLACEMENTS: Dict[str, str] = {
    "2day": "today",
    "tday": "today",
    "2moro": "tomorrow",
    "yday": "yesterday",
    "ystrdy": "yesterday",
    "mnth": "mahine",
    "mth": "mahine",
    "mths": "months",
    "pichla": "pichle",
    "pichhla": "pichle",
    "pichli": "pichle",
    "pchla": "pichle",
    "pchle": "pichle",
    "bgs": "bags",
    "khrch": "kharcha",
    "krch": "kharcha",
    "khrcha": "kharcha",
    "pymnt": "payment",
    "pmnt": "payment",
    "pymt": "payment",
    "pndng": "pending",
    "pendng": "pending",
    "inv": "invoice",
    "invs": "invoices",
    "amt": "amount",
    "amnt": "amount",
    "expns": "expenses",
    "expnses": "expenses",
    "exp": "expenses",
    "dspch": "dispatch",
    "dispach": "dispatch",
    "disptch": "dispatch",
    "schdle": "schedule",
    "schedul": "schedule",
    "invntry": "inventory",
    "inventry": "inventory",
    "stck": "stock",
    "stk": "stock",
    "ovrdue": "overdue",
    "ovrd": "overdue",
    "recv": "receivables",
    "recvd": "received",
    "dlry": "delivery",
    "frght": "freight",
    "slry": "salary",
    "salry": "salary",
    "totl": "total",
    "ttl": "total",
    "avg": "average",
    "diff": "compare difference",
    "cmp": "compare",
    "h": "hai",
    "hn": "hain",
    "plz": "please",
    "pls": "please",
    "bro": "",
    "yaar": "",
    "bhai": "",
    "sir": "",
    "asap": "",
    "tell": "",
    "batao": "",
    "bta": "",
    "btao": "",
    "jldi": "",
    "jaldi": "",
    "dedo": "",
    "karo": "",
    "kro": "",
}


def normalize_messy_query(query: str) -> str:
    """
    Clean messy real-world queries:
      - Normalizes spaced IDs ('inv 882' -> 'inv-882', 'po 4410' -> 'po-4410')
      - Collapses WhatsApp stretched letters ('kitneeee' -> 'kitnee' -> 'kitne')
      - Expands SMS/chat abbreviations ('2day' -> 'today', 'bgs' -> 'bags', 'h' -> 'hai')
      - Drops conversational filler ('bro', 'pls', 'yaar', 'fast', 'jldi')
    """
    q = query.replace("\u00a0", " ").replace("\u200b", "").replace("\u200c", "").strip()
    if not q:
        return ""
    q = _RE_ID_SPACE.sub(lambda m: f"{m.group(1).lower()}-{m.group(2)}", q)
    q = _RE_NOISE_PUNCT.sub(" ", q)
    # Collapse 3+ repeated ASCII letters ('kitneeee' -> 'kitne')
    q = re.sub(r"([a-zA-Z])\1{2,}", r"\1", q)

    tokens = _RE_WS.split(q.strip())
    out: List[str] = []
    for tok in tokens:
        low = tok.lower()
        # Keep non-ASCII Indic tokens untouched
        if not low.isascii():
            out.append(tok)
            continue
        # Keep hyphenated IDs (inv-882, resin-b) untouched
        if "-" in low:
            out.append(low)
            continue
        if low in _MESSY_REPLACEMENTS:
            rep = _MESSY_REPLACEMENTS[low]
            if rep:
                out.append(rep)
        else:
            out.append(tok)
    return _RE_WS.sub(" ", " ".join(out)).strip()


def phonetic_key(word: str) -> str:
    """Fold a Romanized Indian word into a stable phonetic skeleton."""
    s = _RE_NON_ALNUM.sub("", word.lower())
    if not s:
        return ""
    for rx, repl in _COMPILED_PHONETIC:
        s = rx.sub(repl, s)
    s = _RE_REPEAT.sub(r"\1", s)
    if len(s) >= 5 and s[-1] in ("a", "e", "i", "u"):
        s = s[:-1]
    return s


def consonant_skeleton(word: str) -> str:
    """Drop internal vowels so 'tradrs'=='traders', 'pendng'=='pending', 'mnth'=='month'."""
    s = _RE_NON_ALNUM.sub("", word.lower())
    if len(s) < 4:
        return s
    return _RE_REPEAT.sub(r"\1", _RE_VOWELS_MID.sub("", s))


def char_ngrams(text: str, n: int = 3) -> Set[str]:
    clean = _RE_WS.sub(" ", text.lower()).strip()
    if not clean:
        return set()
    padded = f" {clean} "
    if len(padded) < n:
        return {padded}
    return {padded[i : i + n] for i in range(len(padded) - n + 1)}


def dice_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return (2.0 * len(a & b)) / (len(a) + len(b))


class FastPhoneticIndex:
    """
    Precomputed O(1) phonetic + consonant-skeleton + n-gram index.
    Dramatically faster than rescanning aliases on every query.
    """

    def __init__(self, candidates: Iterable[Tuple[str, str]]) -> None:
        self._pk_map: Dict[str, Tuple[str, str]] = {}
        self._cs_map: Dict[str, Tuple[str, str]] = {}
        self._entries: List[Tuple[str, str, Set[str], str]] = []
        self._by_first: Dict[str, List[Tuple[str, str, Set[str]]]] = {}

        for alias, cid in candidates:
            if not alias.isascii() or len(alias) < 3:
                continue
            al = alias.lower()
            pk = phonetic_key(al)
            if pk and pk not in self._pk_map:
                self._pk_map[pk] = (al, cid)
            cs = consonant_skeleton(al)
            if len(cs) >= 3 and cs not in self._cs_map:
                self._cs_map[cs] = (al, cid)
            ng = char_ngrams(al, 3)
            self._entries.append((al, cid, ng, al[0]))
            self._by_first.setdefault(al[0], []).append((al, cid, ng))

    def lookup(self, word: str, min_dice: float = 0.60) -> Optional[Tuple[str, str, float]]:
        if not word.isascii() or len(word) < 3:
            return None
        wl = word.lower()
        # O(1) exact phonetic key hit
        pk = phonetic_key(wl)
        if pk in self._pk_map:
            al, cid = self._pk_map[pk]
            return (al, cid, 1.0)
        # O(1) consonant-skeleton hit (handles vowel-dropped typos like 'tradrs', 'khrch')
        cs = consonant_skeleton(wl)
        if len(cs) >= 3 and cs in self._cs_map:
            al, cid = self._cs_map[cs]
            return (al, cid, 0.94)
        # Bucketed char 3-gram fallback (only scans same first letter)
        bucket = self._by_first.get(wl[0])
        if not bucket:
            return None
        wg = char_ngrams(wl, 3)
        best: Optional[Tuple[str, str, float]] = None
        for al, cid, ng in bucket:
            if abs(len(al) - len(wl)) > 3:
                continue
            sim = dice_similarity(wg, ng)
            if sim >= min_dice and (best is None or sim > best[2]):
                best = (al, cid, round(sim, 3))
        return best


def best_phonetic_match(
    word: str,
    candidates: Iterable[Tuple[str, str]],
    min_dice: float = 0.60,
) -> Optional[Tuple[str, str, float]]:
    return FastPhoneticIndex(candidates).lookup(word, min_dice=min_dice)
