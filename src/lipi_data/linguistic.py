"""Small, source-preserving linguistic checks for the extractive reader."""

from __future__ import annotations

import re
from functools import lru_cache

from .planner import words
from .ranking import romanize_query_tokens


def stem(s):
    return re.sub(r"(?:ing|ed|es|s)$", "", s.casefold()) if len(s) > 5 else s.casefold()


def consonants(s):
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiou]", "", s.lower().replace("c", "k")))


@lru_cache(1024)
def sounds(q):
    return {
        consonants(w)
        for w in romanize_query_tokens(q.replace("ॉ", "ो"))
        if w.isascii() and len(w) >= 4
    }


def cognates(q, text):
    if q.isascii():
        return set()
    keys = sounds(q)
    hits = set()
    for w in re.findall("[A-Za-z]{4,}", text):
        k = consonants(w)
        if len(k) >= 3 and (
            k in keys
            or (
                len(k) >= 5
                and any(t.startswith(k) and len(t) - len(k) <= 2 for t in keys)
            )
        ):
            hits.add(k)
    return hits


def loan_phrase(q, text):
    """Find consecutive borrowed technical terms, preserving their order."""
    if q.isascii():
        return ()
    query = romanize_query_tokens(q.replace("ॉ", "ो"))
    codes = [consonants(w) for w in query]
    hits = []
    for line in re.split(r"[.;?!]", text):
        parts = re.findall("[A-Za-z]+", line)
        keys = [consonants(stem(w)) for w in parts]
        for j in range(1, len(parts)):
            pair = keys[j - 1 : j + 1]
            if min(map(len, pair)) < 2:
                continue
            for k in range(1, len(codes)):
                if pair == codes[k - 1 : k + 1] and len(query[k] + query[k - 1]) >= 9:
                    hits.append(" ".join(parts[j - 1 : j + 1]))
    return tuple(dict.fromkeys(hits))


def event_subject(p, results, emit, stop):
    """Recover explicit grammatical subjects, with independent mention support."""
    match = re.match(r"(?i)^who\s+([a-z]+ed)\b", p.query.strip())
    if not match or not results or results[0].table:
        return None
    verb = match[1].lower()
    from .reader import anchors

    terms = anchors(p.query, p.query) - {verb}
    # A transitive event needs its direct object. An action elsewhere
    # in the document cannot establish authorship of an unrelated item.
    obj = re.split(
        r"\b(?:at|for|of|in|on|from|with|by|during|to)\b",
        p.query[match.end() :],
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    heads = words(obj)
    if (
        heads
        and heads[-1] not in {"this", "it", "that", "them"}
        and not any(heads[-1] in words(r.text + " " + r.section) for r in results[:5])
    ):
        return stop(p, msg="The requested event object is not supported.")
    entities = {}
    seen = False
    for r in results[:6]:
        if r.table or r.doc_id != results[0].doc_id or r.dense_score < 0.77:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", r.text):
            if not re.search(r"\b" + verb + r"\b", sentence, re.IGNORECASE):
                continue
            hit = terms & set(words(sentence + " " + r.title + " " + r.section))
            if len(hit) < min(2, len(terms)):
                continue
            seen = True
            for span in re.finditer(
                r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+" + verb + r"\b", sentence
            ):
                name = span[1]
                if name.split()[0] in {
                    "When",
                    "While",
                    "After",
                    "Before",
                    "In",
                    "The",
                    "As",
                }:
                    name = name.split(" ", 1)[1]
                if len(name.split()) >= 2:
                    entities.setdefault(name, []).append((r, sentence))
    if not seen and heads:
        return stop(
            p, msg="The retrieved passages do not establish the requested role."
        )
    if len(entities) == 1:
        name, proof = next(iter(entities.items()))
        if len({s for _, s in proof}) >= 2:
            return emit(
                p,
                name,
                [(r, None, None, name) for r, _ in proof],
                mode="extractive",
                verified=False,
            )
    return None


def cardinal(p, results, emit):
    """A source cardinal directly modifying the queried noun phrase."""
    m = re.search(r"\bhow many\s+(.+)", p.query, re.IGNORECASE)
    if (
        not m
        or not results
        or results[0].table
        or results[0].is_correction
        or p.conditions
        or p.negated
    ):
        return None
    q = words(m[1])
    found = {}
    for r in results[:5]:
        if r.table or r.dense_score < 0.79 or r.doc_id != results[0].doc_id:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", r.text):
            terms = words(sentence)
            if len(set(terms) & set(q)) < 3:
                continue
            for value in re.finditer(
                r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
                sentence,
                re.IGNORECASE,
            ):
                if words(sentence[value.end() :])[:2] == q[:2] and len(q) >= 2:
                    found[value[0]] = r
    if len(found) == 1:
        value, r = next(iter(found.items()))
        return emit(
            p, value, [(r, None, None, value)], mode="extractive", verified=False
        )


def year(p, results, emit):
    """Calendar-year projections in code-mixed requests with exact event anchors."""
    if not re.search(r"(?i)\b(?:saal|varsh|sala|sal)\b", p.query):
        return None
    if (
        p.entities
        or p.years
        or p.conditions
        or not results
        or results[0].table
        or results[0].is_correction
        or not p.query.isascii()
        or re.search(r"\d", p.query)
    ):
        return None
    q = {stem(w) for w in words(p.query) if len(w) >= 4}
    found = {}
    for r in results[:5]:
        if r.table or r.doc_id != results[0].doc_id or r.dense_score < 0.79:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", r.text):
            common = q & {stem(x) for x in words(sentence)}
            years = re.findall(r"\b[12]\d{3}\b", sentence)
            if (
                len(common) >= 2
                and len(years) == 1
                and any(len(x) >= 6 for x in common)
            ):
                found[years[0]] = r
    if len(found) == 1:
        y, r = next(iter(found.items()))
        return emit(p, y, [(r, None, None, y)], mode="extractive", verified=False)
