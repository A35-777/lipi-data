"""Extract explicit document structure and quantities with local support."""

from __future__ import annotations
import re
from dataclasses import replace
from .planner import words
from .reasoning import emit, tokens
from .reader import anchors

SECTION = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+(.+)$")
NUMBER = r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
DURATION = r"(?:milliseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
UNITS = (
    DURATION
    + r"|°[CF]|[kMGmunµ]?(?:m|s|g|Hz|Wh|W|V|Pa|B)|dB|ft|mph|miles?|kilometers?|metres?|meters?|feet|inches|litres?|percent"
)
DIMENSION_UNITS = {
    "temperature": {"°c", "°f"},
    "temp": {"°c", "°f"},
    "latency": {"ms", "millisecond", "s", "second"},
    "noise": {"db"},
    "loudness": {"db"},
    "sound": {"db"},
    "voltage": {"v", "kv", "mv"},
    "power": {"w", "kw", "mw", "gw"},
    "energy": {"wh", "kwh", "mwh", "gwh"},
    "frequency": {"hz", "khz", "mhz", "ghz"},
    "weight": {"g", "kg", "mg"},
    "mass": {"g", "kg", "mg"},
    "distance": {"m", "km", "mile", "ft", "meter", "metre", "kilometer"},
    "length": {"m", "km", "cm", "mm", "ft", "inch", "meter", "metre"},
}
MEASURE = re.compile(
    r"("
    + NUMBER
    + r")\s*(?:(?:consecutive|working|business|calendar|million|billion|thousand|nautical)\s+)?("
    + UNITS
    + r")(?!\w)"
)
SPACE = re.compile(r"(?<=[.?!;])\s+")
FUNCTION = set(
    words(
        "tell explain only value number time much long take taken give specify list using used use each according document report find give name called section chapter paragraph article"
    )
)


def definition(p, results):
    """Recognize explicitly defined initialisms, preserving the source span."""
    if not re.search(
        r"\b(?:expand|expansion|abbreviation|stand for|full form|acronym)\b",
        p.query,
        re.I,
    ):
        return None
    keys = set(re.findall(r"\b[A-Z]{2,10}\b(?!\s*\d)", p.query))
    if len(keys) != 1 or not results:
        return None
    key = next(iter(keys))
    matches = {}
    for r in results:
        if r.table or r.doc_id != results[0].doc_id or r.dense_score < 0.76:
            continue
        for m in re.finditer(r"\(\s*" + key + r"\s*\)", r.text):
            left = m.start()
            words_found = []
            for letter in reversed(key):
                tail = re.search(r"([A-Za-z][A-Za-z-]*)\s*$", r.text[:left])
                if not tail or tail[1][0].upper() != letter:
                    break
                left = tail.start(1)
                words_found.append(tail[1])
            if len(words_found) == len(key):
                right = len(r.text[: m.start()].rstrip())
                matches.setdefault(r.text[left:right].casefold(), (r, left, right))
    if len(matches) == 1:
        return excerpt(p, *next(iter(matches.values())))
    return None


def heading(p, results):
    """Use the actual outline, requiring a unique key or an exact topic."""
    if not re.search(r"\b(section|chapter|paragraph)\b", p.query, re.I):
        return None
    request = re.search(
        r"\b(?:section|chapter|paragraph)\s+(\d+(?:\.\d+)*)", p.query, re.I
    )
    candidates = {}
    docs = {}
    for r in results:
        if not r.table:
            docs.setdefault(r.doc_id, []).append(r)
    for doc, items in docs.items():
        corpus = " ".join(r.text for r in items)
        # Alphanumeric publication references constrain the whole document.
        if any(
            not re.search(r"\b" + re.escape(k) + r"\W*" + v + r"\b", corpus, re.I)
            for k, v in re.findall(r"\b([A-Z]{2,})\s+(\d{3,})\b", p.query)
        ):
            continue
        for r in items:
            m = SECTION.match(r.section)
            if not m or r.dense_score < 0.72:
                continue
            code, title = m.groups()
            if request:
                if code != request[1] or not (
                    tokens(p.query) & {"name", "title", "heading"}
                ):
                    continue
                direct = title
            else:
                content = anchors(title, title) - FUNCTION
                if not content or not content <= tokens(p.query):
                    continue
                direct = code
            candidates.setdefault((doc, code, title), (r, direct))
    if len(candidates) != 1:
        return None
    r, v = next(iter(candidates.values()))
    if r.dense_score < 0.76 or r.dense_score < results[0].dense_score - 0.065:
        return None
    start = r.section.index(v)
    aligned = replace(r, text=r.section)
    a = emit(p, v, [(aligned, None, None, v)], verified=False, mode="extractive")
    return replace(
        a,
        verification={
            **a.verification,
            "method": "document outline",
            "field": "section",
            "start": start,
            "end": start + len(v),
        },
    )


def excerpt(p, r, left, right, direct=None):
    raw = r.text[left:right]
    a = emit(
        p, direct or raw, [(r, None, None, raw)], mode="extractive", verified=False
    )
    return replace(
        a,
        verification={
            **a.verification,
            "method": "explicit source span",
            "start": left,
            "end": right,
        },
    )


def quantity(p, results):
    """Resolve a named unit or a numeric range before neural extraction.

    Match the requested dimension in the same clause as the subject, not
    elsewhere in the file. Conflicting equally well supported values tie.
    """
    if p.negated or p.conditions or not results or results[0].table:
        return None
    q = p.query
    if re.match(r"^(?:who|whose|whom)\b",q,re.I):
        return None
    if MEASURE.search(q) and not re.search(r"\bhow long\b", q, re.I):
        return None

    def subjects(values):
        return {re.sub(r"(?:ing|ed)$", "", v) if len(v) > 5 else v for v in values}

    fields = subjects(anchors(q, q) - FUNCTION)
    if re.match(
        r"(?i)^(?:am|are|is|did|does|do|was|were|can|has|have|must|will|should)\b", q
    ):
        return None
    duration = bool(
        re.search(r"\bhow long\b", q, re.I) or re.search(r"\btime\b", q, re.I)
    )
    units = {u.lower().rstrip("s") for u in re.findall(r"\b(?:" + UNITS + r")\b", q)}
    # Map semantic dimension nouns (e.g., "temperature", "noise", "latency") to compatible units.
    dim_units = set()
    for noun, allowed_u in DIMENSION_UNITS.items():
        if re.search(r"\b" + noun + r"\b", q, re.I):
            dim_units |= allowed_u
    units |= dim_units
    # A calendar year question is different from an elapsed duration.
    if "year" in units and not re.search(r"\byears\b", q, re.I):
        return None
    bounds = p.intent in {"maximum", "minimum"}
    if not (duration or units or bounds):
        return None
    # Exclude unrelated subjects, including invented proper names.
    context = " ".join(
        r.text + " " + r.title + " " + r.section
        for r in results[:6]
        if r.doc_id == results[0].doc_id
    )
    names = set(re.findall(r"(?<!^)\b[A-Z][a-z]{2,}\b", q))
    if any(x.casefold() not in context.casefold() for x in names):
        return None
    if set(re.findall(r"\d+(?:\.\d+)?", q)) - set(
        re.findall(r"\d+(?:\.\d+)?", context)
    ):
        return None
    hits = {}
    for r in results[:6]:
        if r.table or r.dense_score < 0.77 or r.doc_id != results[0].doc_id:
            continue
        pos = 0
        for sentence in SPACE.split(r.text):
            start = r.text.find(sentence, pos)
            pos = start + len(sentence)
            overlap = fields & subjects(tokens(sentence))
            # A typed quantity can be supported by an explicit unit plus
            # a shared noun and modifier in a mixed-language question.
            subject_terms = fields - set(units)
            if len(overlap) < 2 or (
                not (units or duration) and len(overlap) < len(subject_terms) * 0.32
            ):
                continue
            if re.search(r"\b(?:unless|not|never)\b", sentence, re.I) and not duration:
                continue
            measures = list(MEASURE.finditer(sentence))
            for i, m in enumerate(measures):
                if bounds:
                    if len(measures) < 2:
                        continue
                    ix = 0 if p.intent == "minimum" else 1
                    if i != ix or measures[0][2] != measures[1][2]:
                        continue
                    if sentence[
                        measures[0].end() : measures[1].start()
                    ].strip().lower() not in {"to", "and", "–", "-"}:
                        continue
                    if float(measures[0][1].replace(",", "")) >= float(
                        measures[1][1].replace(",", "")
                    ):
                        continue
                elif units:
                    if m[2].lower() not in units and m[2].lower().rstrip("s") not in units:
                        continue
                elif not re.fullmatch(DURATION, m[2]):
                    continue
                if (
                    duration
                    and re.search(r"\bhow long\b", q, re.I)
                    and not re.fullmatch(DURATION, m[2])
                ):
                    continue
                if m[1] in re.findall(NUMBER, q):
                    continue
                # Strongly prefer a shared local qualifier over a mere
                # association with another number in a neighboring clause.
                before = sentence[: m.start()]
                vicinity = (
                    re.split(r",\s+", before)[-1]
                    + " "
                    + sentence[m.end() :].partition(",")[0]
                )
                local = overlap & subjects(tokens(vicinity))
                discriminators = tokens(sentence) & {"each", "per"}
                # Rates and total durations are incompatible. An unrequested
                # denominator must not win over a duration for the full task.
                rate = bool(discriminators - tokens(q))
                if (tokens(q) & {"each", "per"}) and not discriminators and duration:
                    continue
                if rate and duration and not units:
                    continue
                if not bounds and not local - {
                    "the",
                    "that",
                    "this",
                    "it",
                    "when",
                    "than",
                    "be",
                    "are",
                }:
                    continue
                score = 2 * len(overlap) + len(local)
                hit = (score, r, start + m.start(), start + m.end())
                if m[0] not in hits or hits[m[0]][0] < score:
                    hits[m[0]] = hit
    ranks = sorted(hits.values(), key=lambda x: -x[0])
    if ranks and (len(ranks) == 1 or ranks[0][0] > ranks[1][0]):
        _, r, l, h = ranks[0]
        return excerpt(p, r, l, h)
    return None
