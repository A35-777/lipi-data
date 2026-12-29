"""Conservative worksheet coordinate and multi-tier projections."""

import re

from .reasoning import OPS, cell, emit, present, stop, tokens


def worksheet(p, results):
    sheets = [r for r in results if r.table and r.table.get("sheet_rows")]
    if not sheets:
        return None
    q = p.query.casefold()
    named = [r for r in sheets if r.section and present(r.section.casefold(), q)]
    address = re.search(r"\b([a-z]{1,3})([1-9]\d{0,6})\b", q)
    if (
        address
        and (named or re.search(r"\bcell\b", q))
        and (not p.entities or (named and set(p.entities) == {address[0].upper()}))
    ):
        if not named or len({(r.doc_id, r.section) for r in named}) != 1:
            return stop(p, "ambiguous_question", "Specify exactly one worksheet.")
        if (
            len(
                re.findall(
                    r"\b[a-z]{1,3}[1-9]\d{0,6}\b",
                    q.replace(named[0].section.casefold(), ""),
                )
            )
            != 1
        ):
            return stop(p, "unsupported_operation")
        j = 0
        for c in address[1]:
            j = 26 * j + ord(c) - 96
        j -= 1
        for r in named:
            t = r.table
            if j >= len(t["headers"]) or j in t["incomplete"]:
                return stop(p)
            if int(address[2]) in t["sheet_rows"]:
                i = t["sheet_rows"].index(int(address[2]))
                value = t["rows"][i][j]
                if not value:
                    return stop(p)
                return emit(
                    p,
                    value,
                    [(r, i, j, value)],
                    column=j,
                    mode="extractive" if t.get("inferred") else "table",
                )
        return stop(p)
    if p.conditions or p.intent in OPS or p.negated:
        return None
    hits = []
    for r in named or sheets:
        t = r.table
        if not t.get("hierarchy"):
            continue
        for i, row in enumerate(t["rows"]):
            label = cell(row[0]).lstrip(". ")
            if len(label) < 2 or not present(label, q):
                continue
            rest = q.replace(label, " ")
            scores = []
            for j, h in enumerate(t["headers"][1:], 1):
                *parts, leaf = h.casefold().split(" / ")
                if not parts or not present(leaf, rest):
                    continue
                if p.years and not all(present(y, h) for y in p.years):
                    continue
                shared = tokens(" ".join(parts)) & tokens(rest)
                if shared:
                    scores.append((len(shared), j))
            if scores:
                best = max(scores)[0]
                for score, j in scores:
                    if score == best:
                        hits.append((r, i, j, row[j]))
    if hits and len({(r.doc_id, r.section, j, v) for r, i, j, v in hits}) == 1:
        hits = hits[:1]
    if len(hits) > 1:
        return stop(p, "ambiguous_question", "Multiple grouped labels matched.")
    if hits:
        r, i, j, v = hits[0]
        if v and j not in r.table["incomplete"]:
            # A reconstructed parent span is an inference.
            return emit(p, v, hits, column=j, mode="extractive", verified=False)
        return stop(p)
    return None
