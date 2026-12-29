"""Resolve scalar object properties and separate projections from reductions."""

import json
import re
from collections import defaultdict
from dataclasses import replace

from .planner import normal
from .reasoning import MONEY, OPS, cell, emit, present, stop, summary_row, tokens, unit


def _path_match(path, query):
    literal = path.casefold()
    if not literal or len(literal) < 2:
        return 0
    if present(literal, query):
        return (4 if any(c in literal for c in "._") else 2) * 1000 + len(literal)
    parts = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", path).casefold()
    parts = re.sub(r"[._-]+", " ", parts)
    if present(parts, query):
        return 2000 + len(parts)
    return 0


def properties(p, results, encoder=None):
    """Only match full paths. Unqualified leaf names cannot select a parent."""
    by_doc = defaultdict(list)
    for r in results:
        if r.kind == "properties":
            by_doc[r.doc_id].append(r)
    if not by_doc:
        return None
    q = p.query.casefold()
    focus = re.split(r"\b(?:excluding|except|without|instead of|rather than)\b", q)[0]
    matches = []
    linked = []
    for doc, items in by_doc.items():
        fields = []
        for r in items:
            for line in r.text.split("\n"):
                try:
                    path, value = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(path, str) or not isinstance(value, str):
                    continue
                fields.append((path, value, r))
        subjects = {str(v).casefold() for _, v, _ in fields if 2 < len(v) < 90}
        subjects.update(
            [
                items[0].title.casefold(),
                doc.casefold(),
                doc.rsplit(".", 1)[0].casefold(),
            ]
        )
        named = any(present(x, q) for x in subjects if len(x) > 2)
        if (
            not named
            and not any(x.doc_id == doc for x in results[:3])
            and len(by_doc) == 1
        ):
            continue
        if named and doc == results[0].doc_id and results[0].dense_score >= 0.78:
            linked.append(fields)
        for path, value, r in fields:
            score = _path_match(path, focus)
            # A plain leaf embedded in a different qualified path cannot win.
            if not score or not value.strip():
                continue
            if not named and (len(path) <= 3 or "." not in path and "_" not in path):
                continue
            if not named and re.search(
                r"\b(?:for|of|in|from)\s+(?!the\b|a\b|this\b)[\w-]+", focus
            ):
                continue
            if re.search(
                r"(?<![\w.])\w+\." + re.escape(path.casefold()) + r"\b", focus
            ) and not present(" " + path.casefold() + " ", focus):
                continue
            matches.append((int(named), score, path, value, r))
    # Contrast property terms of a cross-script question against the
    # linked object's scalar keys. Require both token and sentence support.
    if (
        not matches
        and len(linked) == 1
        and encoder is not None
        and not p.negated
        and not p.conditions
        and p.intent not in OPS
    ):
        terms = [s.strip("?,.।") for s in q.split() if not s.isascii() and len(s) >= 3]
        fields = [x for x in linked[0] if "." not in x[0] and x[1] and len(x[1]) < 120]
        if 2 <= len(terms) <= 30 and 2 <= len(fields) <= 96:
            matrix = (
                encoder.embed_queries([q, *terms])
                @ encoder.embed_passages([x[0].replace("_", " ") for x in fields]).T
            )
            ranked = set()
            for scores in matrix[1:]:
                j, k = scores.argsort()[-2:]
                if (
                    scores[k] >= 0.9
                    and scores[k] - scores[j] > 0.025
                    and matrix[0, k] >= 0.78
                    and matrix[0, k] >= matrix[0].max() - 0.02
                ):
                    ranked.add(k)
            if len(ranked) == 1:
                matches.append((1, 0, *fields[ranked.pop()]))
    if not matches:
        return None
    best = max(m[:2] for m in matches)
    winners = [m for m in matches if m[:2] == best]
    if len(winners) != 1:
        return stop(
            p, "ambiguous_question", "More than one object contains this property."
        )
    named, score, path, value, r = winners[0]
    if p.intent in OPS and p.intent != "count" and p.intent not in tokens(path):
        return None
    if value not in r.text:
        return stop(p)
    # Schema alignment is extractive. The object identity is not a verified row key.
    answer = emit(
        replace(p, attribute=path),
        value,
        [(r, None, None, value)],
        mode="extractive",
        verified=False,
    )
    return replace(
        answer,
        verification={**answer.verification, "method": "object property", "path": path},
    )


def plan_projection(p, results):
    """Separate row-level selectors, quantity fields and summary-row exclusions."""
    from .planner import plan_query

    q = p.normalized
    groups = defaultdict(list)
    for r in results:
        if r.table and not r.table.get("inferred"):
            groups[(r.doc_id, r.section, tuple(r.table["headers"]))].append(r)
    if not groups:
        return p, None
    # Ignore exclusions which refer exclusively to precomputed summaries.
    exclusion = re.search(
        r"\b(?:excluding|without|except|exclude)\s+(?:the\s+)?(?:grand\s+total|sub\s*total|total|summary)(?:\s+(?:rows?|lines?|entries))?\s*[?.!]*$",
        q,
    )
    if exclusion and any(
        summary_row(row)
        for rs in groups.values()
        for r in rs
        for row in r.table["rows"]
    ):
        trimmed = q[: exclusion.start()].rstrip(" ,")
        parsed = plan_query(trimmed)
        if parsed.intent in {"sum", "average", "count", "minimum", "maximum"}:
            p = replace(
                p, normalized=trimmed, intent=parsed.intent, negated=parsed.negated
            )
            q = trimmed
    for (_, _, headers), rs in groups.items():
        cols = [
            j for j, h in enumerate(headers) if len(h) > 1 and present(normal(h), q)
        ]
        if p.entities:
            if not any(
                any(cell(x).upper() in p.entities for x in row)
                for r in rs
                for row in r.table["rows"]
            ):
                continue
            if any(j in r.table.get("incomplete", ()) for r in rs for j in cols):
                return p, stop(p, msg="The selected column contains uncached formulas.")
            if (
                p.intent == "count"
                and len(p.entities) == 1
                and not tokens(q) & {"row", "entry", "record"}
            ):
                qty = [h for h in headers if tokens(h) & tokens(q) and len(h) > 1]
                if len(qty) == 1 and (
                    re.search(r"\bhow many\b", q) or re.search(r"\w+\s+count\b", q)
                ):
                    p = replace(
                        p, intent="lookup", attribute=qty[0], answer_type="passage"
                    )
            continue
        if p.conditions or p.years or p.intent in OPS - {"count"}:
            continue
        rows = [row for r in rs for row in r.table["rows"] if not summary_row(row)]
        if len(rows) < 2:
            continue
        if not cols and not re.match(r"(?:where|which|what|how)\b", q):
            continue
        if not cols and not any(r.rank <= 3 for r in rs):
            continue
        # Look for exact category matches independently of header order.
        hits = [
            (i, j, cell(x))
            for i, row in enumerate(rows)
            for j, x in enumerate(row)
            if j not in cols
            and 3 <= len(x) <= 96
            and not x[0].isdigit()
            and x.casefold() not in {"the", "not", "and", "yes", "none", "null"}
            and present(cell(x), q)
        ]
        if not hits:
            continue
        if (
            len(cols) == 1
            and "net" in tokens(q)
            and "net" not in tokens(headers[cols[0]])
            and p.intent not in OPS
        ):
            j = cols[0]
            if not any(unit(row[j]) in MONEY.values() for row in rows):
                continue
            # Context preceding a comma may describe an adjustment, not a filter.
            head, sep, body = q.partition(",")
            if (
                sep
                and re.match(r"^(?:after|including|following)\b", head)
                and present(normal(headers[j]), body)
            ):
                if not any(present(x, head) for _, _, x in hits):
                    return p, stop(p)
                q = body.strip()
            return replace(p, intent="sum", normalized=q), None
        if p.intent == "count" and (not cols or not re.search(r"\bhow many\b", q)):
            continue
        selected = {i for i, j, x in hits}
        for j in {j for i, j, x in hits}:
            selected &= {i for i, k, x in hits if k == j}
        if len(selected) > 1 and (cols or any(len(x.split()) > 1 for i, j, x in hits)):
            if re.search(
                r"\b(?:all|list|each|summary|compare|difference|between)\b", q
            ):
                continue
            return p, stop(
                p,
                "ambiguous_question",
                "Several rows match. Specify a unique row or a reduction.",
            )
    return p, None
