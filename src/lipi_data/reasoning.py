"""Schema binding, typed execution and evidence checks. No evaluation of input code."""

from __future__ import annotations
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from datetime import datetime
from collections import defaultdict
from functools import lru_cache
import re, operator
from .relations import read_relations
from .planner import Plan, ID, CODE, words, normal
from .quality import problem, kinds
from .ranking import romanize_query_tokens
from .types import (
    Answer,
    AnswerSource,
    AnswerTable,
    AnswerHighlight,
    TextSegment,
    SearchResult,
)


OPS = {
    "sum",
    "average",
    "count",
    "minimum",
    "maximum",
    "rank",
    "ratio",
    "percent",
    "change",
    "difference",
    "days",
}
PAIR = {"ratio", "percent", "change", "difference", "days"}
NUM = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?"
UNIT = r"₹|\$|€|£|INR|USD|EUR|GBP|kg|km|mm|cm|g|m|ml|litres?|hours?|days?|%"
MONEY = {"inr": "₹", "usd": "$", "eur": "€", "gbp": "£"}
COMPARE = {
    "=": operator.eq,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


@lru_cache(16384)
def unit(s):
    m = re.search(r"(?<![a-z])(" + UNIT + r")(?![a-z])", s, re.I)
    return MONEY.get(m[0].lower(), m[0].lower()) if m else ""


SCALE = {
    "lakh": 100000,
    "lac": 100000,
    "crore": 10000000,
    "cr": 10000000,
    "million": 1000000,
    "billion": 1000000000,
}


def canonical_groups(text):
    """Recognize spaces only in complete groups of three, never in free text."""
    if re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3})+(?:\.\d+)?", text):
        return "".join(text.split())
    return text


@lru_cache(16384)
def number(s):
    s = re.sub(
        r"(?:\s*(?:[*†‡]+|\[\d+\]|\([a-z]\)|[¹²³]+))+$", "", str(s).strip(), flags=re.I
    ).replace("−", "-")
    s = canonical_groups(s)
    accounting = s.startswith("(") and s.endswith(")")
    if accounting:
        s = s[1:-1].strip()
    s = re.sub(r"^([₹€£$])\s*\((" + NUM + r")\)$", r"-\1\2", s)
    m = re.fullmatch(
        r"([+-]?)\s*("
        + UNIT
        + r")?\s*([+-]?)\s*("
        + NUM
        + r")\s*(lakhs?|lacs?|crores?|cr|million|billion)?\s*("
        + UNIT
        + r")?",
        s,
        re.I,
    )
    if not m or m[2] and m[6] or sum(map(bool, (accounting, m[1], m[3]))) > 1:
        return None
    try:
        value = Decimal(m[4].replace(",", "")) * SCALE.get(
            (m[5] or "").lower().rstrip("s"), 1
        )
        return -value if accounting or "-" in (m[1], m[3]) else value
    except InvalidOperation:
        return None


def summary_row(row):
    return any(
        re.fullmatch(r"(?:grand\s+total|sub\s*total|total|all)\s*:?", x.strip(), re.I)
        for x in row
    )


def display(d, u=""):
    text = f"{abs(d):.4f}".rstrip("0").rstrip(".")
    a, dot, b = text.partition(".")
    if u == "₹" and len(a) > 3:
        rest = a[:-3]
        parts = [a[-3:]]
        while rest:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        text = ",".join(parts) + dot + b
    return ("-" if d < 0 else "") + (
        (u + text)
        if u in MONEY.values()
        else text + (" " if u and u != "%" else "") + u
    )


def stop(
    p, status="insufficient_evidence", msg="No supporting evidence for this question."
):
    return Answer(
        p.query,
        None,
        msg,
        (TextSegment(msg),),
        mode="notice",
        status=status,
        plan=p.to_dict(),
        verification={"reason": msg},
    )


def emit(
    p,
    value,
    proof,
    *,
    mode="general",
    status="answered",
    column=None,
    calc=None,
    verified=True,
    message="",
):
    """Bind each input to its source chunk. Cell indices are chunk-relative."""
    sources = []
    high = []
    trace = []
    keys = {}
    for r, i, j, s in proof:
        if i is not None:
            if not r.table or r.table["rows"][i][j] != s:
                return stop(p)
        elif s not in r.text:
            return stop(p)
        key = (r.doc_id, r.chunk_index)
        if key not in keys:
            idx = keys[key] = len(keys) + 1
            sources.append(
                AnswerSource(
                    idx,
                    r.doc_id,
                    r.title,
                    r.citation,
                    r.source,
                    r.source_link,
                    r.page_start,
                    r.page_end,
                    r.kind,
                    r.is_correction,
                )
            )
        idx = keys[key]
        trace.append(
            dict(
                source=idx,
                chunk=r.chunk_index,
                row=i,
                column=j,
                value=s,
                section=r.section,
                version=r.metadata.get("version"),
                publication_date=r.metadata.get("publication_date"),
            )
        )
        if len(high) < 24:
            high.append(
                AnswerHighlight(
                    s,
                    idx,
                    r.doc_id,
                    r.title,
                    r.citation,
                    r.source_link,
                    r.kind,
                    len(high) == 0,
                )
            )
    # The coordinates prove a read, not an approximate entity link.
    inferred_filter = any(
        not present(condition.split(" = ", 1)[1], p.normalized)
        for condition in p.conditions
        if " = " in condition
    )
    if any(
        "id" in tokens(c.partition(" = ")[0])
        and c.partition(" = ")[2].isdecimal()
        and not present(normal(c.partition(" = ")[0]), p.normalized)
        for c in p.conditions
    ):
        inferred_filter = True
    first = proof[0][0]
    t = first.table
    table = None
    if t:
        table = AnswerTable(
            tuple(t["headers"]),
            tuple(tuple(row) for row in t["rows"]),
            tuple(i for r, i, j, s in proof if r is first and i is not None),
            doc_id=first.doc_id,
            title=first.title,
            citation=first.citation,
            source_link=first.source_link,
            caption=first.section,
            page_start=first.page_start,
            is_correction=first.is_correction,
            highlighted_column=column,
        )
    lead = message or (
        f"{t['headers'][column]} = {value}" if t and column is not None else proof[0][3]
    )
    suffix = " " + " ".join(f"[{s.index}]" for s in sources[:8])
    return Answer(
        p.query,
        sources[0],
        lead + suffix,
        (TextSegment(lead, True), TextSegment(suffix)),
        sources=tuple(sources),
        highlights=tuple(high),
        table=table,
        mode=mode,
        direct_answer=value,
        status=status,
        verified=bool(
            verified
            and not inferred_filter
            and t
            and all(
                i is not None
                and not r.table.get("inferred")
                and j not in r.table.get("incomplete", ())
                for r, i, j, v in proof
            )
        ),
        plan=p.to_dict(),
        verification={
            "source_match": True,
            "inferred_filter": inferred_filter,
            "evidence": trace,
            "method": "typed execution" if calc else "cell" if t else "anchored span",
        },
        calculation=calc or {},
    )


@lru_cache(4096)
def tokens(text):
    return frozenset(words(normal(text)))


@lru_cache(16384)
def cell(s):
    return s.strip().rstrip("*†‡ ").casefold()


def present(s, q):
    if not s or s not in q:
        return False
    return bool(s and re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", q))


@lru_cache(16384)
def skeleton(s):
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiou]", "", s))


@lru_cache(16384)
def date(s):
    for fmt in (
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%b-%Y",
        "%d %b %Y",
        "%d-%b-%y",
        "%d %B %Y",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def bind_filters(p, headers, rows, section):
    q = p.normalized
    filters = []
    matched = []
    labels = [normal(h).strip(" *†‡") for h in headers]
    for c in p.conditions:
        m = re.fullmatch(r"(.+?)\s*(>=|<=|==|!=|=|>|<)\s*(.+)", c)
        if not m or m[1] not in labels:
            return None
        j = labels.index(m[1])
        v = m[3].strip("'\"")
        filters.append((j, m[2], v))
        matched.append(j)
    prefix = q.split("where")[0]
    original = p.query.casefold().split("where")[0]
    # Excluded discourse prefixes must not be reintroduced as row filters.
    if (
        "," in original
        and "," not in q
        and normal(original.partition(",")[2]).strip() == q
    ):
        original = original.partition(",")[2]
    # Do not turn fragments of a fully qualified literal into independent
    # conditions. In particular, an owner can also be a prefix of a URL.
    for code in p.entities:
        prefix = prefix.replace(code.casefold(), " ")
        original = original.replace(code.casefold(), " ")
    literal_values = {
        cell(v)
        for _, _, row in rows
        for v in row
        if 2 < len(v) <= len(original)
        and cell(v) in original
        and present(cell(v), original)
    }
    longer = {
        v for v in literal_values if any(v != w and v in w for w in literal_values)
    }
    explicit = {
        j
        for j, h in enumerate(headers)
        if len(h) > 1
        and present(h.casefold(), original)
        and not re.fullmatch(r"Column \d+", h)
    }
    # Transliterate only native script. Latin text and digits in mixed input
    # identify literal values and must never become consonant-only aliases.
    native = re.sub(r"[\x00-\x7f]+", " ", prefix).strip()
    bridge = romanize_query_tokens(native) if native else []
    bridge_keys = [skeleton(x) for x in bridge]
    for j, h in enumerate(headers):
        if j in matched:
            continue
        # An implicit array item is not a key. A repeated term may appear
        # at several positions on different records.
        if any(x.isdecimal() for x in h.split(".")[1:]) and j not in explicit:
            continue
        values = {cell(row[j]) for r, i, row in rows}
        approximate = set()
        literal = False
        for v in sorted(values, key=lambda x: (-len(x), x)):
            if (
                not v
                or v
                in {
                    "na",
                    "n/a",
                    "-",
                    "yes",
                    "no",
                    "all",
                    "total",
                    "in",
                    "on",
                    "a",
                    "the",
                    "to",
                    "is",
                    "by",
                }
                or v.upper() in p.entities
                or ID.fullmatch(v)
            ):
                continue
            if number(v) is not None and v not in p.years:
                continue
            if (
                v in longer
                or len(v) == 1
                and re.search(r"['’]" + re.escape(v) + r"\b", original)
            ):
                continue
            exact = present(v, prefix) or present(v, original)
            if (
                not exact
                and v.endswith("t00:00:00")
                and date(v)
                and present(v[:10], original)
            ):
                exact = True
            if (
                exact
                and j in explicit
                and any(
                    k != j and k not in explicit and cell(row[k]) == v
                    for _, _, row in rows
                    for k in range(len(row))
                )
            ):
                continue
            if (
                not exact
                and bridge
                and re.fullmatch(r"[a-z]+(?: [a-z]+)*", v)
                and len(v) >= 5
                and not p.entities
                and not filters
            ):
                keys = [skeleton(t) for t in v.split()]
                if all(len(k) >= 2 for k in keys) and any(
                    bridge_keys[i : i + len(keys)] == keys
                    for i in range(len(bridge_keys) - len(keys) + 1)
                ):
                    approximate.add(v)
            if exact:
                neg = re.search(
                    r"(?:except|excluding|exclude|not|without)\s+(?:"
                    + re.escape(labels[j])
                    + r"\s+)?"
                    + re.escape(v)
                    + r"\b",
                    prefix,
                )
                filters.append((j, "!=" if neg else "=", v))
                literal = True
                break
        if not literal and approximate:
            if len(approximate) != 1 or p.negated:
                return None
            filters.append((j, "=", next(iter(approximate))))
    # A keyed, repeated measurement can supply a time or category as well as
    # a numeric identifier. Require a literal stored dimension, not ordinal position.
    if (
        not p.conditions
        and filters
        and not p.entities
        and not p.negated
        and p.intent not in OPS
    ):
        residual = original
        for _, _, v in filters:
            residual = residual.replace(v, "")
        for j in explicit:
            residual = residual.replace(headers[j].casefold(), "")
        numerals = re.findall(r"(?<![\w.-])\d+(?!\w|\.\d)", residual)
        identifiers = [j for j, h in enumerate(labels) if "id" in tokens(h)]
        if len(numerals) == len(identifiers) == 1 and not any(
            i == identifiers[0] for i, _, _ in filters
        ):
            j = identifiers[0]
            if any(row[j] == numerals[0] for _, _, row in rows):
                filters.append((j, "=", numerals[0]))
    if p.negated and not any(op == "!=" for j, op, v in filters):
        return None
    for year in p.years:
        if year in section or year in labels or any(v == year for _, _, v in filters):
            continue
        candidates = [i for i, h in enumerate(labels) if "date" in h or h == "year"]
        if len(candidates) != 1:
            return None
        filters.append((candidates[0], "year", year))
    return filters


def accepts(row, filters):
    for j, op, v in filters:
        x = cell(row[j])
        if op == "year":
            if not (x == v or date(x) and str(date(x).year) == v):
                return False
        elif op in ("=", "!=", "=="):
            if x.endswith("t00:00:00") and date(x) and v == x[:10]:
                x = x[:10]
            if not COMPARE[op](x, v):
                return False
        else:
            a, b = number(x), number(v)
            if a is None or b is None or not COMPARE[op](a, b):
                return False
    return True


def header_tokens(h):
    return tokens(h) | tokens(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", h))


def column_score(h, qwords, p):
    if re.fullmatch(r"Column \d+", h):
        return 0
    if len(h.strip()) <= 1 and not h.isdecimal():
        # Single letters require explicit field syntax and exact case.
        return (
            100
            if re.search(r"(?i:\bcolumn)\s+" + re.escape(h) + r"(?!\w)", p.query)
            else 0
        )
    if present(h.casefold(), p.query.casefold()) and (
        "_" in h or any(c.isdigit() for c in h) or re.search("[a-z][A-Z]", h)
    ):
        return 100
    ht = header_tokens(h)
    hit = ht & qwords
    # Operation words alone never identify the property being measured.
    if (
        hit
        and hit <= OPS | {"total"}
        and ht - hit
        and not present(normal(h), p.normalized)
    ):
        return 0
    if not hit:
        return 0
    if (
        p.normalized.startswith("how many ")
        and not p.entities
        and p.intent != "requirement"
    ):
        content = ht - {
            "number",
            "of",
            "in",
            "the",
            "per",
            "total",
            "count",
            "quantity",
        }
        if content and not content <= qwords:
            return 0
    if ht & set(p.years) and len(ht) == 1:
        return 40
    if (
        (
            ht
            & {
                "opening",
                "closing",
                "gross",
                "net",
                "date",
                "quantity",
                "total",
                "price",
                "amount",
                "balance",
                "status",
            }
        )
        - qwords
        - {"amount", "total", "gross", "net"}
    ):
        return 0
    if ("gross" in ht and "net" in qwords) or ("net" in ht and "gross" in qwords):
        return 0
    if ht == {"invoice"} and p.attribute == "invoice total":
        return 0
    return 5 * len(hit) + len(hit) / max(1, len(ht)) + 3 * len(ht & tokens(p.attribute))


def projection_aligned(p, header, known, context):
    """An interrogative noun phrase names the target, unlike a later argument.

    Compare its schema tokens before allowing a coordinate to certify a cell.
    Keep modifiers and titles flexible, and leave computations to their own
    operand checks. Never infer an undocumented relation from a lookup key.
    """
    if p.intent in OPS:
        # A superlative embedded inside an argument does not identify
        # the result. The interrogative may be asking for another field.
        if p.intent in {"minimum", "maximum", "average", "sum"}:
            head, _, argument = (
                re.split(r"\b(for|of|with|from|in|at|by)\b", p.normalized, maxsplit=1)
                if re.search(r"\b(for|of|with|from|in|at|by)\b", p.normalized)
                else (p.normalized, "", "")
            )
            if argument and not (tokens(head) & (OPS | {"total"})):
                if tokens(argument) & OPS and not (
                    tokens(head) & header_tokens(header)
                ):
                    return False
        return True
    terms = words(p.normalized)
    if not terms or terms[0] not in {"what", "which"}:
        return True
    field = header_tokens(header)
    # A pivot's year names the selected slice. Its title supplies the measure.
    if header.isdecimal() and header in p.years:
        field |= header_tokens(context)
    auxiliaries = {"is", "are", "was", "were", "do", "does", "did", "has", "have"}
    boundaries = auxiliaries | {
        "of",
        "for",
        "by",
        "at",
        "with",
        "in",
        "on",
        "from",
        "to",
    }
    phrase = set()
    for term in terms[1:]:
        if not phrase and term in {"is", "are", "was", "were"}:
            continue
        if term in boundaries or (phrase and term in {"a", "an", "the"}):
            break
        if term in {"a", "an", "the", "s"}:
            continue
        # A known field or entity preceding an unknown predicate forms
        # a constituent. A later field cannot replace its grammatical role.
        if phrase.intersection(known) and term not in known:
            break
        phrase.add(term)
    if phrase <= {"value", "figure", "field", "column"} and present(
        normal(header), p.normalized
    ):
        return True
    return not phrase or bool(field.intersection(phrase))


def unbound(p, known, header, groups):
    terms = tokens(p.normalized.split("where")[0]) - known
    # Distinguish a type noun introducing a bound numeric key from another
    # categorical constraint. Do not ignore unknown capitalized entities.
    for m in re.finditer(r"\bfor ([a-z]+) (\d+)\b", p.query):
        if m[2] in known and any(c.endswith(" = " + m[2]) for c in p.conditions):
            terms -= tokens(m[1])
    # A word inside an unrelated compound header is not an independent
    # constraint unless the query names that property.
    other = set().union(
        *(
            tokens(h)
            for _, _, hs in groups
            for h in hs
            if len(h) > 1
            and "." not in h
            and (len(tokens(h)) == 1 or present(normal(h), p.normalized))
        )
    )
    operators = set(
        words(
            "count total amount date time rate number order invoice year price quantity value payment days sum average change difference status record ratio minimum maximum credit balance"
        )
    )
    bad = (
        (terms & other)
        - operators
        - {
            "in",
            "the",
            "id",
            "of",
            "and",
            "is",
            "by",
            "with",
            "to",
            "at",
            "for",
            "on",
            "from",
            "as",
            "s",
            "data",
            "snapshot",
            "file",
            "dataset",
            "field",
            "record",
            "what",
            "which",
        }
    )
    for m in re.finditer(r"\b[A-Z][A-Za-z]+\b", p.query.split("where")[0]):
        if not m.start() or not m[0].isascii():
            continue
        if m[0].lower() in {"i", "in", "a", "to", "of", "the", "by", "and", "for"}:
            continue
        if m[0].isupper() or re.search(
            r"\b(?:in|from|excluding|for|except|at|without)\s+$",
            p.query[: m.start()],
            re.I,
        ):
            bad |= (tokens(m[0]) & terms) - operators
    for m in re.finditer(
        r"\b(?:in|from|for|except|excluding|without)\s+([a-z]+)\b", p.normalized
    ):
        if (
            m[1]
            not in {
                "this",
                "that",
                "a",
                "the",
                "all",
                "an",
                "each",
                "every",
                "between",
                "both",
                "me",
                "year",
                "what",
                "which",
                "column",
            }
            and not m[1].isdigit()
            and not re.match(r"[-/]\w", p.normalized[m.end() :])
        ):
            # A common noun directly introducing an indexed key is not
            # a separate categorical condition.
            tail = p.normalized[m.end() :].lstrip()
            if not any(tail.startswith(key.lower()) for key in p.entities) and not any(
                tail.startswith(c.split(" = ", 1)[1])
                for c in p.conditions
                if " = " in c
            ):
                bad |= (tokens(m[1]) & terms) - operators
    return bad


def tables(p, results):
    q = p.normalized
    op = p.intent
    groups = defaultdict(list)
    for r in results:
        if (
            r.table
            and not r.table.get("inferred")
            and not problem(r.table["headers"], r.table["rows"])
        ):
            key = (r.doc_id, r.section, tuple(r.table["headers"]))
            groups[key].extend((r, i, row) for i, row in enumerate(r.table["rows"]))
    if (
        op == "count"
        and not p.conditions
        and re.search(r"\bcount\b", q)
        and not re.match(r"^(?:please\s+)?count\b", q)
    ):
        # A noun denoting a stored measure must not become COUNT(*).
        fields = [
            h for _, _, hs in groups for h in hs if len(h) > 1 and present(normal(h), q)
        ]
        if fields and not re.search(r"\b(?:rows?|records?|entries)\b", q):
            return tables(
                replace(p, intent="lookup", attribute="", answer_type="passage"),
                results,
            )
        if not fields and not re.search(r"\b(?:of|rows?|records?|entries)\b", q):
            return stop(
                p, "ambiguous_question", "Specify a measure or request a row count."
            )
    if not groups:
        return None
    if (
        op not in OPS
        and not p.attribute
        and not p.entities
        and not p.conditions
        and not any(tokens(h) & tokens(q) for _, _, headers in groups for h in headers)
    ):
        return None
    target = re.split(r"\b(?:where|grouped by|group by|per|by)\b", q)[0]
    if op in {"sum", "average", "minimum", "maximum"}:
        target = re.split(r"\bacross\b", target, maxsplit=1)[0]
    if op == "rank":
        target = q.split("where")[0]
    qw = set(words(ID.sub("", target)))
    if op == "days":
        qw.add("date")
    # Interpret a bare monetary interrogative only if the matching
    # record schema contains exactly one monetary field.
    if (
        p.entities
        and not p.attribute
        and op == "lookup"
        and re.search(r"\bhow much\b", q)
    ):
        money_fields = set()
        for (_, _, schema), entries in groups.items():
            if any(cell(v).upper() in p.entities for _, _, row in entries for v in row):
                money_fields.update(
                    h
                    for h, t in zip(schema, kinds([row for _, _, row in entries]))
                    if t == "currency" or unit(h) in MONEY.values()
                )
        if len(money_fields) > 1:
            return stop(p, "ambiguous_question", "Which monetary column do you mean?")
        if money_fields:
            label = next(iter(money_fields))
            p = replace(p, attribute=label, answer_type="money")
            qw.update(tokens(label))
    if "expense" in qw and op == "sum":
        qw.add("amount")
    if "grade" in qw and "point" in qw:
        qw.discard("grade")
    choices = []
    matched_id = False
    for (doc, section, headers), rows in groups.items():
        rows.sort(key=lambda x: (x[0].chunk_index, x[1]))
        types = kinds([row for _, _, row in rows])
        if any(r.table.get("hierarchy") for r, _, _ in rows):
            continue
        if p.entities:
            rows = [e for e in rows if any(cell(v).upper() in p.entities for v in e[2])]
            if not rows:
                continue
            matched_id = True
        filters = bind_filters(p, headers, rows, section + " " + doc)
        if filters is None:
            continue
        # A single selected record with an explicit numeric property can
        # ask for that stored value even when the parser proposed counting.
        if op == "count" and filters and not p.conditions and "of" in qw:
            requested = target.partition(" of ")[0].split()
            properties = [
                key
                for key in headers
                if requested and normal(key) == requested[-1] and len(key) > 1
            ]
            if len(properties) == 1 and sum(accepts(e[2], filters) for e in rows) == 1:
                return tables(
                    replace(
                        p,
                        intent="lookup",
                        attribute=properties[0],
                        answer_type="passage",
                    ),
                    results,
                )
        if (
            p.entities
            and op not in OPS
            and any(cell(row[0]).upper() in p.entities for _, _, row in rows)
        ):
            if any(
                not any(cell(v).upper() == key for r, i, row in rows for v in row)
                for key in p.entities
            ):
                continue
        if p.attribute in {"closing stock", "opening stock"} and not any(
            tokens(p.attribute) <= tokens(h) for h in headers
        ):
            continue
        if p.years and any(y in headers for y in p.years):
            scope = tokens(doc + " " + section + " " + rows[0][0].title)
            domain = (
                scope
                - set(p.years)
                - {
                    "csv",
                    "tsv",
                    "json",
                    "xlsx",
                    "pdf",
                    "table",
                    "data",
                    "report",
                    "year",
                }
            )
            requested = tokens(q) - set(p.years)
            if not domain & requested and not p.entities:
                if op not in {"difference", "change"}:
                    continue
                if len(p.years) != 2:
                    continue
                if any(
                    len(v) > 1 and v.isupper() and v.lower() not in domain
                    for v in re.findall("[A-Za-z]+", p.query)
                ):
                    continue
            if re.search(r"\b(?:growth|rate|change)\b", q) and op != "change":
                continue
            if len(p.years) == 1 and op in PAIR and not p.entities:
                for k, h in enumerate(headers):
                    both = [
                        row[k]
                        for r, i, row in rows
                        if len(row[k]) > 1
                        and not row[k].isnumeric()
                        and present(cell(row[k]), q)
                    ]
                    if len(both) == 2:
                        filters = [f for f in filters if f[0] != k]
                        rows = [e for e in rows if e[2][k] in both]
                        rows.sort(key=lambda e: q.index(cell(e[2][k])))
                        break
        if (
            not filters
            and not p.entities
            and op not in OPS
            and not (p.years and len(rows) == 1)
        ):
            continue
        if (
            len(p.years) == 2
            and op in {"difference", "change"}
            and all(y in headers for y in p.years)
        ):
            exact = [e for e in rows if accepts(e[2], filters)]
            if len(exact) != 1 or not (filters or p.entities):
                continue
            r, i, row = exact[0]
            if not p.entities and not any(present(cell(v), q) for v in row):
                continue
            refs = [(r, i, headers.index(y), row[headers.index(y)]) for y in p.years]
            if any(k in r.table.get("incomplete", ()) for _, _, k, _ in refs):
                return stop(p)
            if summary_row(row):
                return stop(p)
            vals = [number(x[3]) for x in refs]
            if (
                None in vals
                or len({unit(x[3]) for x in refs}) != 1
                or op == "change"
                and vals[0] == 0
            ):
                return stop(p)
            if any(other[2] == headers and other[0] != doc for other in groups):
                return stop(
                    p,
                    "ambiguous_question",
                    "Choose one source for the period comparison.",
                )
            x, y = vals
            value = (
                display(abs(y - x), unit(refs[0][3]))
                if op == "difference"
                else display((y - x) * 100 / x, "%")
            )
            return emit(
                p,
                value,
                refs,
                mode="aggregate",
                calc={"operation": op, "periods": p.years, "inputs": [str(x), str(y)]},
                message=f"{op.title()} ({p.years[0]} to {p.years[1]}) = {value}",
            )
        if op == "count":
            if not q.isascii() and not (
                filters or p.entities or any(qw & tokens(h) for h in headers)
            ):
                continue
            j = 0
            score = len(qw & set().union(*(tokens(h) for h in headers))) * 3
        else:
            # Numeric segments in a nested key are array offsets, not measures.
            # Do not use an offset as evidence for a data value. A fully
            # qualified property outranks a shorter name inside that path.
            paths = {
                h
                for h in headers
                if "." in h
                and present(h.casefold().replace("\\.", "."), p.query.casefold())
            }
            roots = {normal(h) for h in headers if "." not in h}
            scores = []
            for header in headers:
                if paths:
                    # If the requested path is unavailable, no sibling may
                    # substitute for it after key and filter columns are removed.
                    scores.append(100 if header in paths else 0)
                elif "." not in header:
                    scores.append(column_score(header, qw, p))
                else:
                    parts = normal(header).split(".")
                    if any(part.isdecimal() for part in parts) or parts[-1] in roots:
                        scores.append(0)
                    else:
                        scores.append(column_score(header, qw, p))
            if op not in OPS:
                for ix, name in enumerate(headers):
                    if scores[ix] and re.search(
                        r"\b(?:which|what|whose)\s+" + re.escape(normal(name)) + r"\b",
                        q,
                    ):
                        scores[ix] += 15
            if op in {"maximum", "minimum", "average", "sum"}:
                # A categorical grouping axis cannot supply a summand.
                for ix, name in enumerate(headers):
                    if types[ix] == "text" and not any(
                        number(row[ix]) is not None for _, _, row in rows
                    ):
                        scores[ix] = 0
            if not max(scores):
                target_kind = (
                    "date"
                    if p.attribute == "date"
                    else "currency"
                    if p.answer_type == "money"
                    or p.intent in {"sum", "lookup", "extract"}
                    and "total" in qw
                    else ""
                )
                if (
                    target_kind
                    and types.count(target_kind) == 1
                    and (p.entities or filters)
                ):
                    scores[types.index(target_kind)] = 4
            if p.entities:
                for c in range(len(headers)):
                    if any(cell(row[c]).upper() in p.entities for r, i, row in rows):
                        scores[c] = 0
            for k, _, _ in filters:
                if op not in OPS or not present(normal(headers[k]), target):
                    scores[k] = 0
            if not max(scores):
                continue
            score = max(scores)
            j = scores.index(score)
            if scores.count(score) > 1:
                j = -1
        scope = tokens(section + " " + rows[0][0].title + " " + doc.split("/")[-1])
        if op == "count" and not p.entities:
            # Time dimensions and incidental header mentions cannot license
            # COUNT(*) over an unrelated table. Demand an explicit request
            # for rows, a non-year condition, or matching record terminology
            # in the table's section/headers (or standalone table filename).
            year_only = all(
                rel == "=" and bool(re.fullmatch(r"\d{4}", str(v).strip()))
                for _, rel, v in filters
            )
            if not filters or (year_only and not p.conditions):
                rec_nouns = set(
                    re.findall(
                        r"\b(?:rows?|records?|orders?|invoices?|deliveries|receipts?|entries|transactions?|vouchers?|employees?|customers?|products?|shipments?|items?|students?|tickets?|samples?)\b",
                        q,
                    )
                )
                explicit_row = bool(rec_nouns & {"row", "rows", "record", "records", "entry", "entries"})
                if not explicit_row:
                    tbl_vocab = tokens(section + " " + " ".join(headers))
                    if not doc.lower().endswith((".html", ".htm", ".pdf", ".docx", ".txt", ".md")):
                        tbl_vocab |= tokens(rows[0][0].title + " " + doc.split("/")[-1])
                    if rec_nouns:
                        def _noun_match(noun: str) -> bool:
                            stem = noun[:-3] + "y" if noun.endswith("ies") else noun.rstrip("s")
                            return any(
                                t == noun or t == stem or (len(stem) >= 4 and t.startswith(stem))
                                for t in tbl_vocab
                            )
                        if not any(_noun_match(n) for n in rec_nouns):
                            continue
                        # Do not return COUNT(*) for "how many <noun>" when the only
                        # matching header is a numeric measure/volume column rather than
                        # an ID/record table (e.g. "Transaction volume (in mn)").
                        if not re.search(r"\bcount\b|\bnumber of\b", q):
                            measure_words = {"volume", "value", "amount", "total", "count", "quantity", "qty", "revenue", "sales", "share", "rate"}
                            id_words = {"id", "no", "num", "number", "code", "ref", "key"}
                            measure_hit = False
                            for h in headers:
                                ht = tokens(h)
                                if (ht & measure_words) and not (ht & id_words):
                                    if any(
                                        any(t == n or t == (n[:-3] + "y" if n.endswith("ies") else n.rstrip("s")) or (len(n.rstrip("s")) >= 4 and t.startswith(n.rstrip("s"))) for t in ht)
                                        for n in rec_nouns
                                    ):
                                        measure_hit = True
                                        break
                            if measure_hit:
                                continue
                    elif not filters:
                        subject = qw - {
                            "what",
                            "how",
                            "many",
                            "number",
                            "count",
                            "of",
                            "in",
                            "the",
                            "to",
                            "and",
                            "a",
                            "an",
                            "by",
                            "year",
                            "month",
                            "day",
                            "date",
                            "time",
                            "total",
                            "is",
                            "are",
                            "on",
                            "from",
                            "for",
                        }
                        if not (subject & (scope | {"row", "record", "entries"})):
                            continue
        score += 3 * len(scope & qw) + 2 * len(filters)
        if op not in OPS and not p.conditions and not p.entities:
            # Prefer long literal anchors over coincidental categorical
            # values. Preserve equal evidence from competing sources.
            literals = {
                v
                for _, rel, v in filters
                if rel == "=" and present(v, p.query.casefold())
            }
            score += min(4, max((len(tokens(v)) - 1 for v in literals), default=0))
        if p.entities and any(cell(row[0]).upper() in p.entities for r, i, row in rows):
            score += 2
        if not score and op != "count":
            continue
        if op == "count" and not score and len(groups) > 1:
            continue
        valid = [e for e in rows if accepts(e[2], filters)]
        choices.append((score, j, headers, filters, valid))
    if not choices:
        if matched_id or p.conditions or op in OPS and op != "count":
            return stop(
                p,
                "unsupported_operation",
                "No unambiguous measurement and filter set matched the question.",
            )
        return None
    # Prefer explicitly named sheets and never exchange a failing filter
    # for a match from a different sheet.
    named = {
        sec.casefold()
        for doc, sec, hs in groups
        if sec and present(sec.casefold(), p.query.casefold())
    }
    if named:
        scoped = [x for x in choices if x[4] and x[4][0][0].section.casefold() in named]
        if scoped or any(
            r.table.get("sheet_rows") and r.section.casefold() in named
            for r in results
            if r.table
        ):
            choices = scoped
    # A schema match without a surviving row cannot create a competing answer.
    choices = [x for x in choices if x[4]]
    if not choices:
        return stop(p, "insufficient_evidence", "No records match every condition.")
    best = max(x[0] for x in choices)
    chosen = [x for x in choices if x[0] == best]
    if len(p.entities) == 1 and op not in OPS and chosen[0][1] >= 0:
        # Title overlap must not hide another source for the same key and measure.
        _, col, schema, _, _ = chosen[0]
        key = p.entities[0]

        def identity(x):
            return {
                normal(x[2][k])
                for _, _, row in x[4]
                for k, v in enumerate(row)
                if cell(v).upper() == key
            }

        primary = identity(chosen[0])
        if primary:
            peers = [
                x
                for x in choices
                if x[1] >= 0
                and normal(x[2][x[1]]) == normal(schema[col])
                and primary & identity(x)
            ]
            if len({r.doc_id for x in peers for r, _, _ in x[4]}) > 1:
                # Only an explicit supersession of every competing source wins.
                docs = {r.doc_id for x in peers for r, _, _ in x[4]}
                winners = set()
                for x in peers:
                    for r, _, _ in x[4]:
                        supersedes = r.metadata.get("supersedes") or ()
                        if isinstance(supersedes, str):
                            supersedes = [supersedes]
                        if docs - {r.doc_id} <= set(supersedes):
                            winners.add(r.doc_id)
                if len(winners) == 1:
                    peers = [x for x in peers if x[4][0][0].doc_id in winners]
                # Report incompatible cells even if header order differs.
                if len({(x[1], x[2]) for x in peers}) > 1:
                    proof = [
                        (r, i, x[1], row[x[1]]) for x in peers for r, i, row in x[4]
                    ]
                    if len({cell(v) for _, _, _, v in proof}) > 1:
                        return emit(
                            p,
                            "",
                            proof,
                            status="conflicting_evidence",
                            verified=False,
                            message="Conflicting values — "
                            + ", ".join(f"{r.title}: {v}" for r, _, _, v in proof),
                        )
                    # Equality of labels is not enough. Require a bijection
                    # between columns and independently reread every row.
                    if (
                        len(set(schema)) == len(schema)
                        and all(
                            set(x[2]) == set(schema)
                            and len(x[2]) == len(schema)
                            and len(x[4]) == 1
                            for x in peers
                        )
                        and len(proof) == len({r.doc_id for r, *_ in proof})
                        and all(
                            v
                            and cell(v) not in {"n/a", "null", "-", "—"}
                            and j not in r.table.get("incomplete", ())
                            and tuple(r.table["headers"])[j] == schema[col]
                            for r, i, j, v in proof
                        )
                    ):
                        # Run ordinary operand/unit validation for each source.
                        checks = [tables(p, [r]) for r, _, _, _ in proof]
                        if all(
                            a and a.verified and a.direct_answer == proof[0][3]
                            for a in checks
                        ):
                            return emit(
                                p, proof[0][3], proof, column=proof[0][2], mode="table"
                            )
                    return stop(p, "ambiguous_question", "Incompatible record schemas.")
                chosen = peers
    if op in PAIR and len(p.entities) == 2:
        chosen = [
            x
            for x in choices
            if x[0] >= 0 and x[1] >= 0 and x[2][x[1]] == chosen[0][2][chosen[0][1]]
        ]
    if not chosen:
        return stop(
            p, "ambiguous_question", "Specify the measurement for both records."
        )
    _, j, h, f, rows = chosen[0]
    if j < 0:
        return stop(p, "ambiguous_question", "Which column should be used?")
    if len(chosen) > 1:
        if op in OPS - PAIR and "across" not in q:
            return stop(
                p,
                "ambiguous_question",
                "Specify a table or request a calculation across tables.",
            )
        if any(x[2] != h or x[1] != j for x in chosen):
            return stop(p, "ambiguous_question", "Multiple schemas match.")
        rows = [e for x in chosen for e in x[4]]
    summaries = []
    if op in OPS:
        summaries = [
            (r.doc_id, r.chunk_index, i) for r, i, row in rows if summary_row(row)
        ]
        rows = [e for e in rows if not summary_row(e[2])]
    if any(
        j in r.table.get("incomplete", ())
        or any(k in r.table.get("incomplete", ()) for k, _, _ in f)
        for r, i, row in rows
    ):
        return stop(
            p,
            msg="Uncached formula in the selected column. Recalculate and save the workbook.",
        )
    if not rows:
        return stop(p, "insufficient_evidence", "No records match every condition.")
    if any(
        not any(k in [cell(c).upper() for c in row] for r, i, row in rows)
        for k in p.entities
    ):
        return stop(p)
    if op not in OPS and len(p.entities) > 1:
        return stop(
            p, "ambiguous_question", "Specify one record or a comparison operation."
        )
    if p.entities and op in PAIR:
        rows.sort(
            key=lambda e: next(
                p.entities.index(cell(v).upper())
                for v in e[2]
                if cell(v).upper() in p.entities
            )
        )
    # Qualifiers are grounded in the source, schema and matched rows. Only
    # unresolved codes, names, explicit constraints and incompatible fields veto.
    doc = rows[0][0]
    known = set().union(
        *(tokens(a) for a in h),
        tokens(doc.section + " " + doc.title + " " + doc.doc_id),
    )
    for _, _, row in rows:
        for v in row:
            known.update(tokens(v))
    for _, _, v in f:
        known.update(tokens(v))
    if not projection_aligned(p, h[j], known, doc.section + " " + doc.title):
        return stop(
            p, msg="The requested property is not supported by the selected field."
        )
    conditions = tuple(f"{h[k]} {o} {v}" for k, o, v in f)
    unknown = unbound(replace(p, conditions=conditions), known, h[j], groups)
    scales = {k for k in SCALE if present(k, q)}
    if scales and not any(
        present(k, normal(h[j] + " " + doc.section + " " + doc.title))
        or all(present(k, cell(row[j])) for _, _, row in rows)
        for k in scales
    ):
        return stop(
            p, msg="The requested scale is not documented by the selected column."
        )
    if unknown:
        return stop(
            p,
            "unsupported_operation",
            "Unresolved constraint or field: " + ", ".join(sorted(unknown)),
        )
    plan = replace(
        p, attribute=h[j], conditions=tuple(f"{h[k]} {o} {v}" for k, o, v in f)
    )
    # Re-read the candidate coordinates independently from the chunk, including all constraints.
    for r, i, row in rows:
        original = r.table["rows"][i]
        if (
            tuple(r.table["headers"]) != h
            or row != original
            or not accepts(original, f)
        ):
            return stop(plan)
        if p.entities and not any(cell(x).upper() in p.entities for x in original):
            return stop(plan)
        if op != "count" and not column_score(h[j], qw, p) and not (p.entities or f):
            return stop(plan)
    proof = [(r, i, j, row[j]) for r, i, row in rows]
    if op not in OPS:
        if len(rows) > 1:
            if len({r.doc_id for r, i, row in rows}) > 1 and p.entities:
                current = [
                    e
                    for e in rows
                    if all(
                        e[0].doc_id == b[0].doc_id
                        or b[0].doc_id
                        in (
                            [e[0].metadata.get("supersedes")]
                            if isinstance(e[0].metadata.get("supersedes"), str)
                            else e[0].metadata.get("supersedes") or []
                        )
                        for b in rows
                    )
                ]
                if current:
                    rows = current
                    proof = [(r, i, j, row[j]) for r, i, row in rows]
                if len({e[3] for e in proof}) == 1 and len(
                    {e[0].doc_id for e in rows}
                ) == len(rows):
                    # Independent copies agree. Validate the value through the
                    # usual unit checks while retaining both citations.
                    rows = rows[:1]
                if len({e[3] for e in proof}) > 1:
                    return emit(
                        plan,
                        "",
                        proof,
                        status="conflicting_evidence",
                        verified=False,
                        message="Conflicting values — "
                        + ", ".join(f"{r.title}: {v}" for r, i, k, v in proof),
                    )
            if len(rows) > 1:
                return stop(
                    p,
                    "ambiguous_question",
                    "Several records match. Specify the document or another filter.",
                )
        value = proof[0][3]
        if cell(value) in {"", "n/a", "na", "null", "-", "—"}:
            return emit(
                plan,
                value or "Unavailable",
                proof,
                mode="table",
                status="partial_data",
                column=j,
                verified=False,
                message=f"{h[j]} is missing ({value or 'blank'}).",
            )
        if p.answer_type in ("money", "number") and number(value) is None:
            return stop(plan)
        if (
            p.answer_type == "money"
            and unit(value)
            and unit(value) not in MONEY.values()
        ):
            return stop(plan)
        if unit(h[j]) and unit(value) and unit(h[j]) != unit(value):
            return stop(
                plan, "conflicting_evidence", "Cell unit disagrees with its header."
            )
        if (
            unit(h[j])
            and unit(h[j]) != h[j].casefold()
            and "_" not in h[j]
            and not unit(value)
            and number(value) is not None
        ):
            value = display(number(value), unit(h[j]))
        if (
            p.unit
            and unit(p.unit)
            and unit(p.unit) != (unit(value) or unit(h[j]))
            and not any(
                present(p.unit, normal(v)) and present(v, p.query.casefold())
                for _, _, v in f
            )
        ):
            return stop(plan)
        if kinds([entry[2] for entry in rows])[j] == "numeric":
            value = canonical_groups(value)
        return emit(plan, value, proof, mode="table", column=j)
    if op == "days":
        values = [date(v) for _, _, _, v in proof]
        if len(values) != 2 or None in values:
            return stop(plan)
        return emit(
            plan,
            str(abs((values[1] - values[0]).days)) + " days",
            proof,
            mode="aggregate",
            column=j,
            calc={"operation": op, "inputs": [x[3] for x in proof]},
        )
    valid = []
    excluded = []
    units = set()
    for r, i, k, v in proof:
        d = Decimal(1) if op == "count" else number(v)
        if d is None:
            excluded.append(
                {"doc_id": r.doc_id, "chunk": r.chunk_index, "row": i, "raw": v}
            )
            continue
        if op != "count":
            if unit(v) and unit(h[j]) and unit(v) != unit(h[j]):
                return stop(
                    plan, "conflicting_evidence", "The header and cell units disagree."
                )
            units.add(unit(v) or (unit(h[j]) if "_" not in h[j] else ""))
        valid.append((r, i, d))
    if not valid:
        return emit(
            plan,
            "",
            proof,
            mode="aggregate",
            status="insufficient_evidence",
            verified=False,
            column=j,
            calc={
                "operation": op,
                "included": 0,
                "excluded": len(rows),
                "missing": excluded,
                "complete": False,
            },
            message=f"No readable numbers in the selected column. 0 included, {len(rows)} excluded.",
        )
    if (
        len(units) == 2
        and "" in units
        and (units - {""}) <= set(MONEY.values())
        and all(
            unit(v) or number(v) is None or v.strip().startswith("(")
            for _, _, _, v in proof
        )
    ):
        units.discard("")
    if len(units) > 1:
        return stop(
            plan,
            "unsupported_operation"
            if re.search(r"\b(convert|conversion|single|common)\b", q)
            else "conflicting_evidence",
            "Cannot combine mixed or unspecified units without an exchange rate.",
        )
    u = next(iter(units), "")
    if p.unit and unit(p.unit) != u and op not in {"percent", "change", "days"}:
        return stop(plan)

    def compute(nums):
        a = sum(nums)
        if op in ("sum", "count"):
            return display(a, u)
        if op == "average":
            return display(a / len(nums), u)
        if op in {"minimum", "maximum"}:
            selected = (min if op == "minimum" else max)(nums)
            # An extremum selects an existing value. Keep its source sign
            # placement when currency presentations agree across the column.
            if selected < 0 and u in MONEY.values():
                negatives = [
                    raw
                    for _, _, _, raw in proof
                    if number(raw) is not None and number(raw) < 0
                ]
                if negatives and all(raw.startswith(u + "-") for raw in negatives):
                    return u + "-" + display(-selected, u)[len(u) :]
            return display(selected, u)
        if len(nums) != 2:
            raise ValueError
        x, y = nums
        if op == "difference":
            return display(x - y if "minus" in q else abs(x - y), u)
        if op == "ratio":
            return display(x / y)
        if op == "percent":
            return display(x * 100 / y, "%")
        if op == "change":
            return display((y - x) * 100 / x, "%")
        raise ValueError

    nums = [v for r, i, v in valid]
    group = re.search(r"\b(?:group(?:ed)? by|per|by)\s+(.+?)(?:\s+where|\?|$)", q)
    try:
        if op == "rank":
            limit = re.search(r"(?:top|bottom) (\d+)", q)
            pairs = sorted(valid, key=lambda x: x[2], reverse="bottom" not in q)[
                : int(limit[1]) if limit else 5
            ]
            value = ", ".join(
                f"{r.table['rows'][i][0]} = {display(v, u)}" for r, i, v in pairs
            )
        elif group:
            col = [normal(x) for x in h].index(group[1].strip())
            bins = defaultdict(list)
            for r, i, d in valid:
                bins[r.table["rows"][i][col]].append(d)
            value = ", ".join(
                f"{label} = {compute(xs)}" for label, xs in sorted(bins.items())
            )
        else:
            if op in PAIR and excluded:
                raise ValueError
            value = compute(nums)
    except (ValueError, ArithmeticError):
        return stop(
            plan,
            "unsupported_operation",
            "Check group names, operand count and nonzero denominators.",
        )
    calc = {
        "operation": op,
        "inputs": [str(n) for n in nums],
        "unit": u,
        "included": len(valid),
        "excluded": len(excluded),
        "missing": excluded,
        "summary_rows_excluded": summaries,
        "total": len(rows),
        "complete": not excluded,
    }
    if op != "count" and sum(nums) != sum(
        number(r.table["rows"][i][j]) for r, i, d in valid
    ):
        return stop(plan)
    msg = (
        f"{op.title()} · {h[j] if op != 'count' else 'records'} = {value}. "
        + ("Partial" if excluded else "Complete")
        + f" — {len(valid)} of {len(rows)} included, {len(excluded)} excluded"
        + (" (missing or invalid)." if excluded else ".")
        + (f" Excluded {len(summaries)} precomputed summary rows." if summaries else "")
    )
    return emit(
        plan,
        # Keep direct arithmetic results canonical for decimal-denominated
        # ledgers. The summary retains local thousands separators.
        value.replace(",", "")
        if not group
        and op != "rank"
        and u in MONEY.values()
        and all(re.search(r"\.\d+\)?$", v) for _, _, _, v in proof)
        else value,
        proof,
        mode="count" if op == "count" else "aggregate",
        column=j,
        calc=calc,
        status="partial_data" if excluded else "answered",
        verified=not any(re.search(r"\d", x["raw"]) for x in excluded),
        message=msg,
    )


def named_measure(p, results):
    """Distinguish a minimum *requirement* from the minimum over records."""
    q = p.normalized
    if p.intent not in {"requirement", "minimum", "maximum", "extract", "lookup"}:
        return None
    extremum = re.search(
        r"\b(?:highest|largest|greatest|lowest|smallest|least)\b", p.query, re.I
    )
    subject = re.search(r"\b(?:which|what)\s+(?:is the )?([\w-]+)", q)
    arg = bool(extremum and subject)
    if p.intent != "requirement" and not arg:
        return None
    ignored = set(
        words(
            "what which how many much is are the a an for in on of does do has have need require required requirement needs with at value threshold minimum maximum show tell me please"
        )
    )
    groups = defaultdict(list)
    for r in results:
        if r.table:
            groups[(r.doc_id, r.section, tuple(r.table["headers"]))].append(r)
    hits = []
    for (_, _, headers), parts in groups.items():
        if len(headers) < 2:
            continue
        measures = [
            i
            for i, h in enumerate(headers)
            if tokens(h) & (tokens(q) - ignored)
            and (not h.isdecimal() or h in p.years)
            and (not p.attribute or tokens(p.attribute) <= tokens(h))
        ]
        if arg:
            keys = [j for j, h in enumerate(headers) if tokens(subject[1]) == tokens(h)]
            measures = [j for j in measures if j not in keys]
            if len(keys) != 1 or len(measures) != 1:
                continue
            key = keys[0]
        else:
            if len(measures) != 1:
                continue
            key = 0
        j = measures[0]
        if key == j:
            continue
        scope = tokens(q) - ignored - tokens(headers[j]) - tokens(headers[key])
        rows = [
            (r, i, row)
            for r in parts
            for i, row in enumerate(r.table["rows"])
            if len(row) == len(headers)
        ]
        if arg:
            scope -= tokens("had have has been")
            scope -= tokens(
                parts[0].section + " " + parts[0].title + " " + parts[0].doc_id
            )
            if scope or not rows:
                continue
            rows = [e for e in rows if not summary_row(e[2])]
            if not rows or any(
                j in r.table.get("incomplete", ()) for r, i, row in rows
            ):
                return stop(p)
            nums = [number(row[j]) for _, _, row in rows]
            if None in nums or len({unit(row[j]) for _, _, row in rows}) != 1:
                return stop(
                    p,
                    "insufficient_evidence",
                    "Ranking requires complete comparable values.",
                )
            op = (
                "maximum"
                if extremum[0].lower() in {"highest", "greatest", "largest"}
                else "minimum"
            )
            best = (max if op == "maximum" else min)(nums)
            if nums.count(best) != 1:
                return stop(
                    p, "ambiguous_question", "Several records share the extreme value."
                )
            r, i, row = rows[nums.index(best)]
            proof = [(x, k, j, entry[j]) for x, k, entry in rows] + [
                (r, i, key, row[key])
            ]
            calc = {
                "operation": "arg" + op,
                "inputs": [str(v) for v in nums],
                "winning_value": row[j],
            }
            hits.append((row[key], proof, calc, key, headers[j]))
        else:
            for r, i, row in rows:
                label = cell(row[key])
                if len(label) < 2 or not present(label, q) or scope - tokens(label):
                    continue
                if number(row[j]) is None:
                    continue
                # The usual table path checks units, cell coordinates and filters.
                hits.append((row[j], [(r, i, j, row[j])], None, j, headers[j]))
    if len(hits) > 1:
        return stop(p, "ambiguous_question", "Choose a specific source or measurement.")
    if hits:
        v, proof, calc, j, h = hits[0]
        if not calc:
            candidate = tables(p, results)
            if (
                candidate
                and candidate.direct_answer
                and (
                    candidate.direct_answer != v
                    or candidate.primary_source.doc_id != proof[0][0].doc_id
                )
            ):
                return stop(
                    p,
                    "ambiguous_question",
                    "The requested label and measure do not identify a unique value.",
                )
            return candidate
        return emit(
            replace(p, attribute=h, intent=calc["operation"]),
            v,
            proof,
            mode="aggregate",
            calc=calc,
            column=j,
            message=f"{v} — {h}: {calc['winning_value']}",
        )
    return None


def spans(p, results):
    q = p.normalized
    candidates = []

    def add(r, m, value, score=0):
        text = m[0] if isinstance(m, re.Match) else m
        if text in r.text:
            candidates.append((score, r, text, value))

    for r in results:
        s = r.text
        if len(p.entities) == 1:
            k = re.escape(p.entities[0])
            if not present(p.entities[0], s.upper()):
                continue
            if "order" in q and re.search(r"linked|belongs|reference|order", q):
                m = re.search(
                    k
                    + r"\s+(?:is )?(?:linked to|belongs to|refers to|corrected to)\s+("
                    + ID.pattern
                    + r")",
                    s,
                    re.I | re.ASCII,
                )
                if m:
                    add(
                        r, m, m[1], 8 if re.search("correction|revised", s, re.I) else 4
                    )
            if p.attribute == "balance":
                m = re.search(
                    k
                    + r"\s+(?:balance|outstanding)(?: due)?\s*(?:is|=|:)?\s*((?:₹|\$|€|£|INR )?"
                    + NUM
                    + r")",
                    s,
                    re.I,
                )
                if m:
                    add(r, m, m[1], 6)
            if "cancel" in q:
                m = re.search(
                    k
                    + r"[^;]{0,130}?\b(no cancellation|not cancelled|was cancelled)\b",
                    s,
                    re.I,
                )
                if m and len(set(ID.findall(m[0]))) == 1:
                    add(r, m, "No" if m[1].lower().startswith("n") else "Yes", 5)
            continue
        if p.intent == "requirement":
            if r.table:
                continue
            n = normal(s)
            if p.attribute in ("cpi", "spi"):
                if any(
                    present(x, q) and not present(x, n)
                    for x in ("pg", "honors", "repeat", "dd", "de", "graduation")
                ):
                    continue
                for m in re.finditer(
                    r"\b"
                    + p.attribute
                    + r"\s+(?:(?:is|of|must be|at least|less than|above|below|minimum|>=|<)\s+){0,3}(\d+(?:\.\d+)?)(?: or above)?",
                    s,
                    re.I,
                ):
                    local = s[max(0, m.start() - 115) : m.end() + 105]
                    add(r, m, m[1], len(tokens(q) & tokens(local)))
            elif p.attribute == "grade points":
                m = re.search(
                    r"(?:minimum )?(?:number of )?grade points[^.;]{0,75}?\bis\s+(\d+)",
                    s,
                    re.I,
                )
                if m:
                    add(r, m, m[1], len(tokens(q) & tokens(s)))
            elif p.attribute == "credit":
                if any(
                    t in q and t not in n
                    for t in ("honor", "honour", "internship", "project")
                ):
                    continue
                for m in re.finditer(
                    r"((?:[\w-]+\s+){0,4})(\d+(?:\.\d+)?)\s+(?:specified |additional |extra )?credits?\b",
                    s,
                    re.I,
                ):
                    context = tokens(m[1])
                    if any(
                        label in q and label not in context
                        for label in ("minor", "honors")
                    ):
                        continue
                    if "internship" in q and (
                        "internship" not in context
                        or not (
                            tokens(q)
                            & context
                            - {"internship", "of", "the", "for", "and", "credit"}
                        )
                    ):
                        continue
                    if "total" in q and "total" not in context:
                        continue
                    if "internship" not in q and not (
                        tokens(q)
                        & tokens(s)
                        - {
                            "credit",
                            "the",
                            "what",
                            "for",
                            "how",
                            "many",
                            "is",
                            "a",
                            "of",
                            "and",
                        }
                    ):
                        continue
                    add(r, m, m[2], 2 * len(tokens(q) & context) + 1)
                for m in re.finditer(
                    r"(?:total |minimum |number of )*credits?\s+(?:for [^.]{0,90}?|for .{1,90}?)?(?:is|are|required is|:)\s*(\d+)",
                    s,
                    re.I,
                ):
                    if "internship" in q and "internship" not in m[0].lower():
                        continue
                    add(r, m, m[1], len(tokens(q) & tokens(m[0])) + 4)
            elif "audit" in q and "audit" in n:
                m = re.search(
                    r"(?:permitted|allowed|available)\s+from\s+(\w+ semester)[^.]{0,120}?(?:maximum|at most)\s+(\w+ courses?)",
                    s,
                    re.I,
                )
                if m:
                    add(r, m, m[1] + " onwards, maximum " + m[2], 4)
        if "version" in q:
            for m in re.finditer(r"\b([\w.-]+)\s+v?(\d+\.\d+\.\d+)\b", s):
                if m[1].lower() in q:
                    add(r, m, m[2], 5)
        if re.search(r"quer(?:y|ies)", q):
            for m in re.finditer(r"(\d+)[- ]quer(?:y|ies)\b", s, re.I):
                if len(tokens(q) & tokens(s)) >= 2:
                    add(r, m, m[1], len(tokens(q) & tokens(s)))
        if "cve" in q:
            m = re.search(r"\bCVE-\d{4}-\d+\b", s, re.I)
            if m and len(tokens(q) & tokens(s)) >= 2:
                add(r, m, m[0], len(tokens(q) & tokens(s)))
    if candidates:
        candidates.sort(key=lambda e: e[0], reverse=True)
        top, r, text, value = candidates[0]
        evidence = [(x, None, None, t) for score, x, t, v in candidates if score == top]
        if len({v for score, x, t, v in candidates if score == top}) > 1:
            return emit(
                p,
                "",
                evidence,
                status="conflicting_evidence",
                verified=False,
                message="Multiple applicable spans disagree. "
                + " / ".join(x[3] for x in evidence[:4]),
            )
        return emit(p, value, [(r, None, None, text)], verified=False, message=text)
    return None


def resolve(p: Plan, results: list[SearchResult], fallback) -> Answer:
    if not results:
        return stop(p)
    if (
        p.intent in OPS
        and re.search(
            r"\b(?:before|after|until|since|during|above|below|at least|at most|over|under|more than|less than|between \d|or)\b",
            p.normalized,
        )
        and not p.conditions
    ):
        return stop(
            p,
            "unsupported_operation",
            "Use explicit conditions such as where amount > 100 and city = Pune.",
        )
    if (
        not p.entities
        and not p.conditions
        and re.fullmatch(
            r"(?:(?:what|which|when|who|how much|tell me|show me|show|give me|is|was|the|a|its|it|that|this|please)\s*)+(?:amount|net amount|price|cost|rate|fee|charge|fare|budget|revenue|profit|loss|salary|tax|spend|deficit|population|inflation|income|score|quantity|date|customer|status|balance|stock|total|value|order|invoice)?[?.! ]*",
            p.normalized,
        )
    ):
        return stop(p, "ambiguous_question", "Which item or document should I use?")
    if p.intent == "unsupported":
        return stop(p, "unsupported_operation", "This calculation is not supported.")
    if p.entities:
        found = {
            k.upper()
            for r in results
            for k in ID.findall(r.text) + CODE.findall(r.text)
        }
        if not set(p.entities) <= found:
            return stop(
                p,
                "entity_not_found",
                "No exact match for "
                + ", ".join(sorted(set(p.entities) - found))
                + ".",
            )
    if not p.entities and not p.conditions:
        from .reader import polar

        checked = polar(p, results, emit, stop)
        if checked:
            return checked
    if p.intent == "summary":
        a = fallback()
        if not a.primary_source:
            return stop(p)
        title = a.primary_source.title
        if title and not a.summary.startswith(title):
            a = replace(
                a,
                summary=title + " — " + a.summary,
                summary_segments=(TextSegment(title + " — "),) + a.summary_segments,
            )
        return replace(
            a, plan=p.to_dict(), verification={"method": "extractive overview"}
        )
    if p.attribute == "grade points" and re.search(
        r"\b[a-z]{1,2}\s+grade\b", p.normalized
    ):
        return tables(p, results) or stop(p)
    if (
        p.intent == "requirement"
        and len(words(p.normalized)) == 1
        and p.normalized.isascii()
    ):
        return stop(
            p, "ambiguous_question", "Which course, program or condition do you mean?"
        )
    if not p.entities and not p.conditions and not p.negated:
        named = named_measure(p, results)
        if named:
            return named
    if (
        not p.entities
        and not p.conditions
        and p.intent in ("extract", "lookup", "difference")
    ):
        fact = read_relations(p, results, emit, stop)
        if fact:
            return fact
    if not (p.conditions or p.intent in OPS or p.negated or p.years):
        a = spans(p, results)
        if a:
            return a
    if p.intent in {"maximum", "minimum"} and re.search(r"\bwhich\b", p.normalized):
        return stop(p, "ambiguous_question", "The grouping field is not resolved.")
    if p.intent != "requirement":
        a = tables(p, results)
        if a:
            return a
    if p.intent in OPS or p.conditions:
        return stop(
            p, "unsupported_operation", "No matching table supports this calculation."
        )
    if p.intent == "requirement" or p.attribute in {"closing stock", "opening stock"}:
        return stop(p)
    # Require lexical support for English questions even when E5 ranks a passage highly.
    anchors = set(words(ID.sub("", p.normalized))) - set(
        "a and an are could tell give would please about the this what when where which how who is it for of in on does to do can will i my was were has that if many much with from at did me or by ka ke ki hai hain kya kitna kitne kitni kis se ye ko kar aur".split()
    )
    overlap = max(
        (len(anchors & set(words(r.title + " " + r.text))) for r in results[:5]),
        default=0,
    )
    if anchors and (not overlap or overlap / len(anchors) < 0.34):
        return stop(p)
    if p.entities and not any(
        all(present(k, r.text.upper()) for k in p.entities) and not r.table
        for r in results[:6]
    ):
        return stop(p)
    # Prefer a complete sentence with a sole value anchored to a named property.
    if (
        not p.entities
        and not p.negated
        and not p.years
        and not p.attribute
        and anchors
        and re.search(
            r"\b(?:how many|how much|what|which|when|quantity|number|price)\b",
            p.normalized,
        )
    ):
        likely = []
        for r in results[:4]:
            if r.table:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", r.text):
                if not sentence.endswith((".", "!", "?")):
                    continue
                if any(
                    w.lower() not in sentence.lower()
                    for w in re.findall(r"\b[A-Z]{2,}\b", p.query)
                ):
                    continue
                local = tokens(sentence) & anchors
                if len(local) < 2 or len(local) < len(anchors) * 0.6:
                    continue
                clean = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", sentence)
                values = re.findall(
                    r"(?<![\w.-])(?:[₹$£€]?\d[\d,]*(?:\.\d+)?(?:%|\s(?:GHz|MHz|GB|kg|km|mm|cm)\b)?)(?!\w)",
                    clean,
                )
                if len(values) == 1 and not re.search(
                    r"\b(?:not|except|unless|previously|formerly)\b", clean, re.I
                ):
                    likely.append((len(local), r, sentence, values[0]))
        if likely:
            top = max(v[0] for v in likely)
            hits = [e for e in likely if e[0] == top]
            if len({e[-1] for e in hits}) == 1:
                _, r, t, v = hits[0]
                return emit(p, v, [(r, None, None, t)], verified=False)
    a = fallback()
    if not a or not a.primary_source:
        return stop(p)
    if p.entities and not all(present(k, a.summary.upper()) for k in p.entities):
        return stop(p)
    if p.attribute in {
        "amount",
        "net amount",
        "price",
        "quantity",
        "balance",
        "invoice total",
    } and not set(words(p.attribute)) & set(words(a.summary)):
        return stop(p)
    direct = a.direct_answer
    if re.search(
        r"\b(?:how many times|how much more|ratio of|times larger)\b", p.normalized
    ):
        return stop(
            p, "unsupported_operation", "A comparison requires two explicit values."
        )
    if (
        direct.lower() in {"yes", "no"}
        and re.search(r"\b(?:always|never|must|except|unless)\b", p.normalized)
        and not re.search(r"\b(?:always|never|must|except|unless)\b", a.summary.lower())
    ):
        direct = ""
    if direct.lower() in {"yes", "no"} and re.search(
        r"\b(?:mandatory|optional|compulsory|obligatory)\b", p.normalized
    ):
        # A modal question needs explicit clause-level polarity support.
        return stop(p)
    if direct and (
        re.search(r"^\d+(?:\.\d+)+\s+[A-Za-z]", a.summary)
        and a.summary.startswith(direct)
        or p.answer_type == "money"
        and number(direct) is None
        or p.intent not in OPS
        and a.mode in {"count", "aggregate"}
    ):
        direct = ""
    if a.mode in {"count", "aggregate"}:
        return stop(p)
    return replace(
        a,
        direct_answer=direct,
        plan=p.to_dict(),
        verified=False,
        verification={
            "method": "extractive candidate only",
            "lexical_anchors": overlap,
        },
    )


def localize(a, language):
    if not language or language == "source":
        return a
    labels = {
        "hi": "उत्तर",
        "ta": "விடை",
        "bn": "উত্তর",
        "te": "సమాధానం",
        "mr": "उत्तर",
        "gu": "જવાબ",
        "kn": "ಉತ್ತರ",
        "ml": "ഉത്തരം",
        "en": "Answer",
    }
    if language in labels and a.direct_answer and a.verified:
        prefix = labels[language] + " — " + a.direct_answer + ". "
        return replace(
            a,
            summary=prefix + a.summary,
            summary_segments=(TextSegment(prefix),) + a.summary_segments,
            localization="label_only:" + language,
        )
    return replace(a, localization="localization_unavailable")
