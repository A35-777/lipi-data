"""Extract short answers from explicit English clauses, with source spans.

The resolver keeps prose unverified. Each rule projects one grammatical role
or binds a measurement to a noun phrase. No external dictionary or reader.
"""

from __future__ import annotations
from decimal import Decimal
import re
from functools import lru_cache

_FILLER = frozenset(
    """
what who which where why how what many much long for from there here is was
are were do did does can could may must shall would should the a an or and that this of with
on in into by has have at to as per between me tell give show please provide
need number total regular standard amount value difference gap compare
""".split()
)
_CARDINALS = {
    w: i
    for i, w in enumerate(
        (
            "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
        ).split()
    )
}
_TENS = {
    w: i * 10
    for i, w in enumerate(
        "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
    )
    if i >= 2
}
_COUNT = re.compile(
    r"\b(?:"
    + "|".join(_TENS)
    + r")(?:[- ](?:"
    + "|".join(list(_CARDINALS)[1:10])
    + r"))?\b|\b(?:"
    + "|".join(_CARDINALS)
    + r")\b",
    re.I,
)
_CASH = re.compile(r"(?:[₹$£€]|(?:INR|GBP|USD|EUR)\s+)\s*\d[\d,]*(?:\.\d+)?", re.I)
_NUM = re.compile(r"(?<![\w.-])\d+(?:,\d+)*(?:\.\d+)?(?![\w-])")
_QUANTITY = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:[kMG]?Hz|[kMG]?W|[kMG]?V|[kmc]?m|kg|[kMGT]?B|minutes?|hours?|days?|weeks?|months?|years?|litres?)\b",
    re.I,
)
_MODAL = re.compile(
    r"\b(not (?:mandatory|required|compulsory|necessary|optional)|optional|mandatory|compulsory|required|obligatory|voluntary)\b",
    re.I,
)
_NEG = re.compile(
    r"\b(no|never|not|unless|formerly|previously|except|without|instead of|only if)\b",
    re.I,
)


def _stem(t):
    if t.endswith("ly") and len(t) > 5:
        return t[:-2]
    if t.endswith("ies") and len(t) > 5:
        return t[:-3] + "y"
    if t.endswith("s") and not t.endswith(("ss", "us", "is")) and len(t) > 3:
        return t[:-1]
    return t


@lru_cache(2048)
def _terms(s):
    return frozenset(
        _stem(t) for t in re.findall(r"[a-z0-9]+", s.casefold()) if t not in _FILLER
    )


def _number_word(g):
    vals = re.split(r"[- ]", g.casefold())
    return str(sum(_CARDINALS.get(x, _TENS.get(x, 0)) for x in vals))


def _money(m):
    return Decimal(re.search(r"[\d,.]+", m)[0].replace(",", ""))


def _currency(m):
    return re.match(r"[^\d]+", m)[0].strip().upper()


def _difference(p, sentences, emit, stop):
    m = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)\s*[?.!]*$", p.normalized)
    if not m:
        return None
    measure = _terms(p.normalized[: m.start()])
    left, right = map(_terms, m.groups())
    common = left & right
    left, right = left - common, right - common
    if not left or not right or not measure:
        return None
    # A plural head noun at the end can apply to both operands.
    collection = re.search(r"\b([a-z]+s)$", m[2])
    if collection and len(right) > 1:
        right = right - _terms(collection[1])
    pairs = []
    for terms in [left, right]:
        hits = []
        for r, s in sentences:
            if not (measure | terms) <= _terms(s) or _NEG.search(s):
                continue
            amounts = _CASH.findall(s)
            if len(amounts) == 1:
                hits.append((r, s, amounts[0]))
        if len({(r.doc_id, s) for r, s, v in hits}) != 1:
            return None
        pairs.append(hits[0])
    (r, s, x), (t, u, y) = pairs
    if s == u or r.doc_id != t.doc_id:
        return None
    if _currency(x) != _currency(y):
        return stop(
            p, "conflicting_evidence", "The two values use different currencies."
        )
    diff = abs(_money(x) - _money(y))
    v = _currency(x) + (" " if len(_currency(x)) > 1 else "") + format(diff, ",f")
    return emit(
        p,
        v,
        [(r, None, None, s), (t, None, None, u)],
        mode="aggregate",
        verified=False,
        calc={"operation": "difference", "inputs": [x, y], "unit": _currency(x)},
        message=f"Absolute difference between {x} and {y} = {v}",
    )


def _project(q, targets, s, document):
    body = s.strip().rstrip(".!?")
    flags = re.I
    words = _terms(body)
    common = targets & words
    if not common:
        return

    def full(skip=""):
        return not targets - words - set(skip.split())

    # Interpret explicit polarity rather than treating lexical overlap as yes.
    modal = _MODAL.search(q)
    if modal and re.match(r"^(?:is|are|was|were)\b", q):
        actual = _MODAL.search(body)
        subject = _terms(_MODAL.sub("", q))
        if (
            actual
            and subject
            and subject <= words
            and not re.search(r"\b(if|unless|except|when|but|only|for)\b", body, flags)
            and len(_MODAL.findall(body)) == 1
            and re.search(
                r"\b(?:is|are|was|were)\s+" + re.escape(actual[0]) + r"\b", body, flags
            )
        ):

            def optional(x):
                return x.lower() in {
                    "optional",
                    "voluntary",
                    "not mandatory",
                    "not necessary",
                    "not required",
                    "not compulsory",
                }

            return "Yes" if optional(modal[0]) == optional(actual[0]) else "No"
        return
    if _NEG.search(body):
        return
    # Retrieve an actor from a modal clause, preserving compound job titles.
    if q.startswith("who ") and full():
        m = re.match(
            r"(?:an? |the )?([\w-]+(?: [\w-]+){0,5}?)\s+(?:can|may|shall|must|will|should)\s+(.+)$",
            body,
            flags,
        )
        if m and targets <= _terms(m[2]):
            return m[1]
    # Extract an obligatory direct object given the event and its qualifiers.
    if re.match(r"^what (?:do|does|did)\b", q) and full():
        m = re.search(
            r"\b(?:requires?|needs?|uses?|accepts?)\s+(?:an? |the )?([\w-]+(?: [\w-]+){0,5})$",
            body,
            flags,
        )
        if m and re.search(
            r"\b" + re.escape(_stem(m[0].split()[0].lower())) + r"s?\b", q
        ):
            return m[1]
    if full("value option choice") and re.search(
        r"\b(?:values?|options?|choices?|parameters?)\b", q
    ):
        m = re.search(
            r"\b(?:accepts?|allows?|can be|may be|supports?)\s+([\w/.-]+(?:[, ]+[\w/.-]+){0,8}\s+(?:or|and)\s+[\w/.-]+)$",
            body,
            flags,
        )
        if m:
            return m[1]
    if re.search(r"\b(?:surrounds?|encloses?|wraps?|delimits?)\b", q):
        m = re.search(
            r"\b(?:enclosed|surrounded|wrapped|delimited)\s+(?:in|by|with)\s+([^,.]{1,45})$",
            body,
            flags,
        )
        context = targets - {"surround", "enclose", "wrap", "delimit"}
        if (
            m
            and len(context & words) >= 2
            and context <= _terms(document)
            and len(context - words) <= 1
        ):
            return m[1]
    if full():
        # Codes, identifiers and names modifying a requested noun.
        attr = re.match(r"^(?:what|which)\s+([\w-]+)\b", q)
        if attr and attr[1] not in _FILLER:
            pattern = (
                r"\b([A-Z][A-Za-z0-9._+-]{1,32})\s+(?i:" + re.escape(attr[1]) + r")\b"
            )
            terms = [
                x
                for x in re.findall(pattern, body)
                if x.isupper() or any(k.isdigit() for k in x)
            ]
            if len(terms) == 1:
                return terms[0]
        # Complete object of the verb asked for, including descriptive words.
        obj = re.match(r"(?:which|what) ([\w-]+) (?:do|does|did) (.+?) ([\w-]+)\??$", q)
        if obj:
            role, subject, verb = obj.groups()
            m = re.search(
                r"\b(?:the |a |an )?([\w-]+(?: [\w-]+){0,5}?)\s+((?:[\w-]+))\s+(?:the |an? )?([\w-]+(?: [\w-]+){0,3} "
                + re.escape(role)
                + r")$",
                body,
                re.I,
            )
            if (
                m
                and _terms(subject) <= _terms(m[1])
                and _stem(m[2].lower()) == _stem(verb)
            ):
                return m[3]
        if "type" in targets or "format" in targets:
            m = re.search(r"(?<![\w/])[\w.+-]+/[\w.+-]+(?=$|\s)", body)
            if m:
                return m[0]
    monetary = _CASH.findall(body)
    if (
        len(monetary) == 1
        and full()
        and (len(common) >= 2 or re.search(r"\b(?:amount|cost|price|deposit|fee)\b", q))
    ):
        return monetary[0]
    if monetary:
        return
    quantities = _QUANTITY.findall(body)
    if (
        len(quantities) == 1
        and common
        and (
            full()
            or (
                full(
                    "frequency speed power capacity length duration voltage distance weight mass size"
                )
                and any(
                    re.search(pattern, quantities[0], re.I) and prop in targets
                    for prop, pattern in [
                        ("frequency", "Hz$"),
                        ("power", "W$"),
                        ("voltage", "V$"),
                        ("weight", "kg$"),
                        ("length", "m$"),
                        ("capacity", "B$"),
                    ]
                )
            )
        )
    ):
        return quantities[0]
    if re.search(r"\b(?:how many|number of|count|supporting)\b", q) and full(
        "supporting support"
    ):
        if len(common) < 2 and not full():
            return
        values = _NUM.findall(body) + [_number_word(x) for x in _COUNT.findall(body)]
        if len(values) == 1 and not quantities:
            return values[0]


def read_relations(p, results, emit, stop):
    if (
        not p.normalized.isascii()
        or p.years
        or p.negated
        or re.search(
            r"\b(?:steps|procedure|explain|describe|summarize)\b", p.normalized
        )
    ):
        return
    q = p.query.casefold().strip()
    targets = _terms(q)
    if not targets:
        return
    sentences = []
    for r in results:
        if r.table:
            continue
        for raw in re.split(r"(?<=[.!?])\s+|\n+", r.text):
            if raw.strip() and raw.strip().endswith((".", "?", "!")):
                sentences.append((r, raw.strip()))
    if p.intent == "difference":
        return _difference(p, sentences, emit, stop)
    hits = []
    for r, s in sentences:
        v = _project(q, targets, s, r.text)
        if v:
            hits.append(
                (
                    len(_terms(_MODAL.sub("", q)) & _terms(s))
                    if v in {"Yes", "No"}
                    else len(targets & _terms(s)),
                    v,
                    r,
                    s,
                )
            )
    if not hits:
        return
    best = max(x[0] for x in hits)
    hits = [hit for hit in hits if hit[0] == best]
    if len({x[1] for x in hits}) > 1:
        return emit(
            p,
            "",
            [(r, None, None, s) for _, _, r, s in hits],
            status="conflicting_evidence",
            verified=False,
            message="Several matching statements give different answers.",
        )
    _, v, r, s = hits[0]
    return emit(p, v, [(r, None, None, s)], verified=False)

