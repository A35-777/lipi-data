"""Deterministic ranking signals: corrections, acronym expansion and highlights.

Everything here is rule-based and offline: no LLM, no learned reranker, no
network call.  The signals are intentionally transparent so score changes can
be explained and unit-tested.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "CORRECTION_BOOST",
    "TOKEN_RE",
    "LEXICAL_STOPWORDS",
    "detect_correction",
    "expand_query_tokens",
    "phrase_bigrams",
    "lexical_query_tokens",
    "romanize_query_tokens",
    "fuzzy_expand_terms",
    "fuzzy_token_match",
    "stem_token",
    "tokenize",
    "find_highlight_spans",
]

# ---------------------------------------------------------------------------
# Tokenisation for BM25 / lexical signals
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-z0-9]+")

# English stopwords plus Hinglish function words.  Lexical matching pairs the
# query's Latin-script content words (English terms, acronyms, numbers) with
# the English corpus; Hindi semantics come from the dense vectors.
LEXICAL_STOPWORDS = frozenset(
    """
    a an the and or but if then than so because as of at by for with about against between
    into through during before after above below to from up down in out on off over under
    again further once here there when where why how all any both each few more most other
    some such no nor not only own same too very can will just should now i me my myself we
    our ours ourselves you your yours yourself yourselves he him his himself she her hers
    herself it its itself they them their theirs themselves what which who whom this that
    these those am is are was were be been being have has had having do does did doing would
    could ought
    ka ke ki ko se mein me par pe tak liye lie saath bina baad pehle pahle abhi ab tab jab
    bhi hi sirf nahi nahin na haan ji aur ya toh to koi kuch kuchh sab sabhi har ek hai hain
    hoon hun hu tha thi the ho hua hui hue hota hoti hote hoga hogi honge karna karo kare
    karein karen karne kar karta karti karte kiya kiye kya kyun kyon kaise kaisi kaisa kab
    kahan kaha kaun kitna kitne kitni mera meri mere mujhe main mai hum tum tumhara tumhari
    tumhare aap aapka aapki aapke hamara hamari hamare apna apni apne yeh ye woh wo iska iski
    iske uska uski uske chahiye sakta sakte sakti milta milti milte milega milegi milenge mila
    mili mile batao batana bata bataiye dena deta deti dete diya diye lena leta leti lete liya
    liye jata jati jate jana jao jaye gaya gayi gaye aata aati aate aana aao aaye aaya aayi
    karo kro krna kren
    """.split()
)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(str(text).lower())


def stem_token(token: str) -> str:
    """Very small deterministic stemmer for English query/document matching.

    Handles the common inflections that matter for answer selection:
    ``cancelled``/``cancellation`` -> ``cancell``, ``receipts`` -> ``receipt``,
    ``closing``/``closed``/``closure`` -> ``clos``, ``amounts`` -> ``amount``.
    It is intentionally conservative (only strips a known suffix when at least
    three characters remain).
    """
    t = str(token or "").lower()
    if len(t) <= 3:
        return t
    for suffix in (
        "ations",
        "ation",
        "ments",
        "ment",
        "ings",
        "ing",
        "ies",
        "ied",
        "ers",
        "er",
        "ure",
        "ed",
        "es",
        "s",
    ):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            base = t[: -len(suffix)]
            if suffix in {"ies", "ied"}:
                base += "y"
            return base
    return t


def lexical_query_tokens(query: str) -> List[str]:
    tokens = TOKEN_RE.findall(str(query).lower())
    out: List[str] = []
    for token in tokens:
        has_digit = any(ch.isdigit() for ch in token)
        if (len(token) < 2 and not has_digit) or token in LEXICAL_STOPWORDS:
            continue
        out.append(token)
        if len(out) >= 64:
            break
    return out

# Additive-like bonus applied to recognised corrections/errata when they are
# topically on par with the best ordinary passage (see Retriever.search).  The
# soft boost ``h + b * (1 - h)`` is worth roughly 0.016-0.036 on the usual
# hybrid band and never pushes a score past 1.0.
CORRECTION_BOOST = 0.18

# ---------------------------------------------------------------------------
# Correction / erratum detection
# ---------------------------------------------------------------------------
# Patterns are ordered from most specific to most generic.  "update" alone is
# deliberately absent (Aadhaar address updates are ordinary procedures, not
# corrections of an earlier document).
_STRONG_MARKERS: Sequence[Tuple[str, re.Pattern]] = (
    ("Corrigendum", re.compile(r"\bcorrigend(?:um|a)\b", re.I)),
    ("Erratum", re.compile(r"\berrat(?:um|a)\b", re.I)),
    ("Correction notice", re.compile(r"\bcorrection\s+(?:notice|circular)\b", re.I)),
    ("Correction slip", re.compile(r"\bcorrection\s+slip\b", re.I)),
    ("Addendum", re.compile(r"\baddend(?:um|a)\b", re.I)),
    ("Clarification", re.compile(r"\bclarification\b", re.I)),
    ("Revised", re.compile(r"\brevised\b", re.I)),
    ("Supersedes", re.compile(r"\bsupersed(?:e|es|ed|ing)\b", re.I)),
    (
        "Replaces earlier",
        re.compile(r"\breplaces?\s+(?:the\s+)?(?:earlier|previous|old)\b", re.I),
    ),
    (
        "Updated version",
        re.compile(
            r"\bupdated\s+(?:version|rates?|rules?|table|circular|notice|guidelines?)\b",
            re.I,
        ),
    ),
    ("Amendment", re.compile(r"\bamend(?:ment|ments)\b", re.I)),
    ("Correction", re.compile(r"\bcorrections?\b", re.I)),
)

# Markers trusted in the document's leading notice text (first ~600 chars).
# Generic words such as "correction" or "clarification" are excluded here so a
# long document that merely mentions a correction slip in its body is not
# misclassified as a correction notice.
_HEAD_MARKERS: Sequence[Tuple[str, re.Pattern]] = tuple(
    item
    for item in _STRONG_MARKERS
    if item[0]
    in {
        "Corrigendum",
        "Erratum",
        "Correction notice",
        "Correction slip",
        "Addendum",
        "Supersedes",
        "Replaces earlier",
        "Updated version",
        "Amendment",
    }
)
# Body-only mentions are deliberately NOT treated as document-level correction
# markers: a ledger, report or book can contain a "correction slip" paragraph
# without being a corrigendum itself.
_BODY_MARKERS: Sequence[Tuple[str, re.Pattern]] = ()


def _first_marker(
    text: str, markers: Sequence[Tuple[str, re.Pattern]]
) -> Optional[str]:
    for label, pattern in markers:
        if pattern.search(text):
            return label
    return None


def detect_correction(
    text: str,
    title: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, float, Tuple[str, ...], str]:
    """Detect whether a document is a correction/notice and how strong that is.

    Returns ``(is_correction, strength, markers, label)`` where ``strength``
    is in ``(0, 1]``.  A document is a correction only when its title,
    filename or leading notice text (first ~600 characters) identifies it as
    one (strength 1.0 for title/filename, 0.9 for the leading notice).  A
    passing mention of a "correction slip" deep inside a longer document does
    not mark the whole document as a correction.
    """
    meta = metadata or {}

    def _basename(value: Any) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        return Path(text.replace("\\", "/")).name

    titles = [title,meta.get("title"),meta.get("filename"),*(_basename(meta.get(k)) for k in ("path","doc_id","source"))]
    title_text = " ".join(str(t) for t in titles if t)
    markers: List[str] = []
    def notice(value, heading):
        v=re.sub(r"[_-]+"," ",str(value or "")).strip(" \t#*•")
        if re.search(r"\b(?:subject to|may be|may issue|possible|future|proposed|history|historical|prior|previously|references? to|discusses|about|list of|was amended|as amended|has been superseded|error correction|correction of errors|not a)\b",v,re.I): return None
        if re.match(r"^(?:this |the )?(?:document|policy|circular|notice|order|edition|version|report|schedule|table)?\s*(?:hereby )?(?:supersedes|replaces|amends)\b",v,re.I):
            return "Supersedes" if "supersedes" in v.lower() else "Replacement" if "replaces" in v.lower() else "Amendment"
        if re.match(r"^(?:official |final |public )?(?:corrigend(?:a|um)|errat(?:a|um)|addend(?:a|um)|correction (?:slip|notice|circular)|amendment(?:s)?(?: to|\s+no|\s+\d|:|$)|updated (?:version|rates|rules)|revised (?:policy|rules|notice|rates|schedule|guidelines))\b",v,re.I):
            return _first_marker(v,_STRONG_MARKERS)
        if heading and len(v)<130 and re.search(r"\b(?:corrigendum|erratum|addendum|revised|amendment|correction notice)\s*(?:\.\w+|\d+)?$",v,re.I):
            return _first_marker(v,_STRONG_MARKERS)
        if re.match(r"^replacement (?:policy|notice|schedule|document)",v,re.I):return "Replacement"
        return None
    label=next((m for t in titles if (m:=notice(t,True))),None)
    strength=1.0
    if not label:
        label=next((m for line in (text or "")[:600].splitlines()[:4] if (m:=notice(line,False))),None)
        strength=0.9
    if not label:return False,0.0,(),""
    markers.append(label)
    # Collect any additional markers for display/debugging.
    for other_label, pattern in _STRONG_MARKERS:
        if other_label not in markers and pattern.search(title_text):
            markers.append(other_label)
    return True, strength, tuple(markers), label


# ---------------------------------------------------------------------------
# Deterministic query expansion (acronyms + simple morphology)
# ---------------------------------------------------------------------------
# Domain acronyms and their spelled-out words.  Expansions get a lower weight
# than the user's own words so exact matches still dominate.
_ACRONYM_EXPANSIONS: Dict[str, Tuple[str, ...]] = {
    "pf": ("provident", "fund", "epf", "epfo"),
    "epf": ("provident", "fund", "pf", "epfo"),
    "epfo": ("provident", "fund", "pf", "epf"),
    "uan": ("universal", "account", "number"),
    "aadhaar": ("aadhar", "uidai"),
    "aadhar": ("aadhaar", "uidai"),
    "uidai": ("aadhaar", "uid"),
    "itr": ("income", "tax", "return", "refund"),
    "pan": ("permanent", "account", "number"),
    "nsc": ("national", "savings", "certificate"),
    "kvp": ("kisan", "vikas", "patra"),
    "ssy": ("sukanya", "samriddhi", "yojana"),
    "mis": ("monthly", "income", "scheme"),
    "ppf": ("public", "provident", "fund"),
    "pmay": ("awas", "yojana", "housing"),
    "mgnrega": ("rural", "employment", "guarantee", "nrega", "job", "card"),
    "nrega": ("mgnrega", "rural", "employment", "guarantee"),
    "kisan": ("samman", "nidhi", "pm-kisan"),
    "otp": ("one", "time", "password"),
    "kyc": ("know", "customer", "verification"),
    "ekyc": ("kyc", "aadhaar", "verification"),
    "pm-jay": ("ayushman", "bharat", "health", "insurance"),
    "pmjay": ("ayushman", "bharat", "health", "insurance"),
    "ayushman": ("bharat", "pm-jay", "health"),
}

_EXPANSION_WEIGHT = 0.75
_MORPH_WEIGHT = 0.30


def _plural_variants(token: str) -> Tuple[str, ...]:
    if len(token) < 4 or not token.isalpha():
        return ()
    if token.endswith("ies") and len(token) > 4:
        return (token[:-3] + "y",)
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return (token[:-1],)
    if token.endswith(("x", "ch", "sh")):
        return (token + "es",)
    if token.endswith("y") and len(token) > 2 and token[-2] not in "aeiou":
        return (token[:-1] + "ies",)
    return (token + "s",)


def expand_query_tokens(tokens: Sequence[str]) -> List[Tuple[str, float]]:
    """Return weighted query terms: originals (1.0) plus expansions (<1.0)."""
    weights: Dict[str, float] = {}

    def add(term: str, weight: float) -> None:
        term = term.strip().lower()
        if len(term) < 2:
            return
        if weight > weights.get(term, 0.0):
            weights[term] = weight

    for raw in tokens:
        token = raw.strip().lower()
        if not token:
            continue
        add(token, 1.0)
        for expansion in _ACRONYM_EXPANSIONS.get(token, ()):
            add(expansion, _EXPANSION_WEIGHT)
        for variant in _plural_variants(token):
            add(variant, _MORPH_WEIGHT)
    return list(weights.items())


def phrase_bigrams(tokens: Sequence[str]) -> List[Tuple[str, str]]:
    """Adjacent content-word bigrams from the ordered lexical query tokens."""
    return [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]


# ---------------------------------------------------------------------------
# Cross-script lexical bridge for native-script queries
# ---------------------------------------------------------------------------
# Native-script queries (Devanagari, Tamil, Kannada, ...) have no Latin tokens,
# so BM25 would otherwise be blind to them.  We transliterate the query to
# Latin with the same deterministic indic-transliteration rules used for
# Hinglish (no model, no network) and match it fuzzily against the English
# corpus vocabulary.  This lets "ಕಿಸಾನ್ ವಿಕಾಸ್ ಪತ್ರ" match "Kisan Vikas Patra"
# and "सुकन्या समृद्धि योजना" match "Sukanya Samriddhi Yojana".
_SCRIPT_RANGES: Sequence[Tuple[int, int, str]] = (
    (0x0900, 0x097F, "devanagari"),
    (0x0980, 0x09FF, "bengali"),
    (0x0A00, 0x0A7F, "gurmukhi"),
    (0x0A80, 0x0AFF, "gujarati"),
    (0x0B00, 0x0B7F, "oriya"),
    (0x0B80, 0x0BFF, "tamil"),
    (0x0C00, 0x0C7F, "telugu"),
    (0x0C80, 0x0CFF, "kannada"),
    (0x0D00, 0x0D7F, "malayalam"),
)

# Romanized Indic function words that carry no lexical signal for English
# documents (the dense vectors handle the semantics).
_ROMANIZED_STOPWORDS = frozenset(
    """
    kitana kitane kitani kitna kitne kitni samaya samay mem me mein hota hoti hote hain
    hai ki ka ke ko se par kya kyu kyon kaise kab kahan kaun dara dar byaja byaj vyaja
    vyaj sud suda hara palisa nirakk nirak vatti vikitam enna entha estu eshtu ketale
    ketalo kimni kete kata kobe kakhon eppo eppudu yavaga eppol kadhi kasa kase kivem
    kivem kase kasa kara kare karne karna karta karti karte kiya diya liya lena dena
    wala wali wale vala vali vale ayi aaya aayi gaya gayi gaye hua hui hue tha thi the
    hoga hogi honge sakta sakte sakti chahiye liye baad pehle abhi jab tab bhi hi sirf
    nahi nahin haan aur ya toh to koi kuch kuchh sab sabhi har ek apna apni apne iska
    iski iske uska uski uske yeh ye woh wo yah vah jo jis jise unka unki unke inka inki
    inke mera meri mere tera teri tere hamara hamari hamare tumhara tumhari tumhare
    aapka aapki aapke mujhe hamein humein tumhe aapko ise use kuchh kyon kyun
    """.split()
)


def _script_of(ch: str) -> Optional[str]:
    code = ord(ch)
    for start, end, name in _SCRIPT_RANGES:
        if start <= code <= end:
            return name
    return None


# Common native-script spellings of English acronyms (Devanagari) mapped to
# their Latin form before transliteration, so "पीपीएफ" matches "PPF".
_NATIVE_ACRONYMS: Dict[str, str] = {
    "पीपीएफ": "ppf",
    "पीएफ": "pf",
    "ईपीएफओ": "epfo",
    "ईपीएफ": "epf",
    "यूएएन": "uan",
    "आईटीआर": "itr",
    "एनएससी": "nsc",
    "केवीपी": "kvp",
    "एसएसवाई": "ssy",
    "एमआईएस": "mis",
    "पैन": "pan",
    "पीएम": "pm",
}

# Romanized Indic content words mapped to the English term used in the corpus.
# This is a small deterministic query-term normalisation lexicon (the same
# idea as the Hinglish lexicon used for transliteration), not a translation
# model: it only helps BM25 match named concepts like "khata" -> "account".
_ROMANIZED_ALIASES: Dict[str, str] = {
    "khata": "account",
    "khate": "account",
    "kholen": "open",
    "kholna": "open",
    "kholne": "open",
    "kholo": "open",
    "khol": "open",
    "khola": "open",
    "kholi": "open",
    "kholun": "open",
    "paisa": "money",
    "paise": "money",
    "panam": "money",
    "taka": "money",
    "kagaz": "document",
    "kagajat": "document",
    "kagoj": "document",
    "dastavez": "document",
    "dastavej": "document",
}


def romanize_query_tokens(query: str) -> List[str]:
    """Transliterate a native-script query to Latin tokens for lexical matching.

    Latin words in a code-mixed query are kept as written.  Returns ``[]`` when
    the query has no transliterable native-script text or the transliteration
    dependency is unavailable.
    """
    text = str(query or "")
    if not text.strip():
        return []
    for native, latin in _NATIVE_ACRONYMS.items():
        if native in text:
            text = text.replace(native, f" {latin} ")
    try:
        from indic_transliteration import sanscript
        import unicodedata
    except Exception:  # pragma: no cover - dependency is declared
        return []

    pieces: List[str] = []
    run: List[str] = []
    run_script: Optional[str] = None

    def flush() -> None:
        nonlocal run, run_script
        if not run:
            return
        chunk = "".join(run)
        if run_script is None:
            pieces.append(chunk)
        else:
            scheme = getattr(sanscript, run_script.upper(), None)
            if scheme is None:
                pieces.append(chunk)
            else:
                try:
                    converted = sanscript.transliterate(chunk, scheme, sanscript.IAST)
                except Exception:
                    converted = chunk
                ascii_text = "".join(
                    c
                    for c in unicodedata.normalize("NFKD", converted)
                    if not unicodedata.combining(c)
                )
                pieces.append(ascii_text)
        run = []
        run_script = None

    for ch in text:
        script = _script_of(ch)
        if script is None and ch.isascii() and (ch.isalnum() or ch in " -_"):
            script = None
        elif script is None:
            # Punctuation / symbols: flush and keep as separator.
            flush()
            pieces.append(" ")
            continue
        if run and script != run_script:
            flush()
        run.append(ch)
        run_script = script
    flush()

    roman = " ".join(pieces)
    tokens = TOKEN_RE.findall(roman.lower())
    out: List[str] = []
    seen: set = set()
    for token in tokens:
        token = _ROMANIZED_ALIASES.get(token, token)
        if len(token) < 2 or token in LEXICAL_STOPWORDS or token in _ROMANIZED_STOPWORDS:
            continue
        if token in seen:
            continue
        seen.add(token)
        out.append(token)
        if len(out) >= 32:
            break
    return out


def _fold_token(token: str) -> str:
    """Fold common transliteration spelling variants (w/v, z/j, f/ph)."""
    return (
        token.replace("w", "v")
        .replace("z", "j")
        .replace("ph", "f")
    )


def _edit_distance_at_most_one(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
            continue
        if skipped:
            return False
        skipped = True
        j += 1
    return True


def fuzzy_token_match(query_token: str, doc_token: str) -> float:
    """Return a match weight in ``(0, 1]`` between a romanized query token and
    an English corpus token (exact, prefix/stem, or one-edit variant)."""
    if not query_token or not doc_token:
        return 0.0
    if query_token == doc_token:
        return 1.0
    a, b = _fold_token(query_token), _fold_token(doc_token)
    if a == b:
        return 0.95
    if len(a) < 4 or len(b) < 4:
        return 0.0
    if (a.startswith(b) or b.startswith(a)) and abs(len(a) - len(b)) <= 1:
        return 0.8
    if len(a) >= 5 and len(b) >= 5 and _edit_distance_at_most_one(a, b):
        return 0.7
    return 0.0


def fuzzy_expand_terms(
    tokens: Sequence[str],
    vocab: Iterable[str],
    *,
    max_variants: int = 6,
) -> List[Tuple[str, float]]:
    """Expand romanized query tokens with fuzzy matches from the corpus vocab."""
    vocab_list = [str(v) for v in vocab if isinstance(v, str) and len(v) >= 4]
    weights: Dict[str, float] = {}
    for token in tokens:
        token = token.strip().lower()
        if not token:
            continue
        weights[token] = max(weights.get(token, 0.0), 1.0)
        variants: List[Tuple[float, str]] = []
        for candidate in vocab_list:
            if candidate == token:
                continue
            weight = fuzzy_token_match(token, candidate)
            if weight > 0.0:
                variants.append((weight, candidate))
        variants.sort(key=lambda item: (-item[0], item[1]))
        for weight, candidate in variants[:max_variants]:
            weights[candidate] = max(weights.get(candidate, 0.0), weight)
    return list(weights.items())


# ---------------------------------------------------------------------------
# Exact-term highlights for result cards
# ---------------------------------------------------------------------------
def find_highlight_spans(
    text: str,
    terms: Iterable[str],
    *,
    max_spans: int = 24,
) -> Tuple[Dict[str, Any], ...]:
    """Find non-overlapping exact occurrences of query terms in ``text``.

    ASCII terms match on alphanumeric word boundaries (so ``PF`` does not
    light up inside ``PFRDA``); other scripts and numbers match literally.
    The returned spans index the raw ``text`` so a UI can wrap them in
    ``<mark>`` without changing whitespace or punctuation.
    """
    if not text or not isinstance(text, str):
        return ()
    cleaned: List[str] = []
    for term in terms:
        term = re.sub(r"\s+", " ", str(term or "")).strip()
        if len(term) < 2:
            continue
        if term.lower() not in {t.lower() for t in cleaned}:
            cleaned.append(term)
    if not cleaned:
        return ()
    cleaned.sort(key=len, reverse=True)
    patterns: List[str] = []
    for term in cleaned:
        escaped = re.escape(term)
        if all(ch.isascii() for ch in term):
            patterns.append(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])")
        else:
            patterns.append(escaped)
    try:
        regex = re.compile("|".join(patterns), re.IGNORECASE | re.UNICODE)
    except re.error:  # pragma: no cover - defensive
        return ()
    spans: List[Dict[str, Any]] = []
    for match in regex.finditer(text):
        start, end = match.span()
        if end <= start:
            continue
        spans.append({"start": start, "end": end, "text": match.group(0)})
        if len(spans) >= max_spans:
            break
    return tuple(spans)
