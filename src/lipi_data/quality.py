"""Structural checks independent of any particular source schema."""

import re
from collections import Counter


def problem(headers, rows, pdf=False):
    n = len(headers)
    if not n or not rows or any(len(row) != n for row in rows):
        return "empty or irregular grid"
    unnamed = sum(
        bool(re.fullmatch(r"Column \d+", h)) or not h.strip() for h in headers
    )
    short = sum(len(h.strip()) <= 2 and not h.isdigit() for h in headers)
    # A dense numerical matrix can legitimately have variable codes. Figure
    # text is still rejected even if a PDF extractor fabricated numbers.
    if not pdf and unnamed <= 1 and short >= n * 0.65 and n >= 4:
        fields = [h for h in headers if not h.startswith("Column ")]
        if (
            len(set(fields)) == len(fields)
            and all(re.fullmatch(r"[A-Za-z](?:\d+)?", h) or len(h) > 2 for h in fields)
            and sum(kind == "numeric" for kind in kinds(rows)) >= n * 0.6
        ):
            return ""
    if unnamed > n / 3 or (n >= 4 or pdf) and short >= n * 0.65:
        return "fragmented or anonymous headers"
    if pdf:
        if (
            n > 12
            and sum(len(h.split()[-1]) <= 2 for h in headers if h.split()) >= n * 0.35
        ):
            return "fragmented figure text"
        vals = [x for row in rows for x in row if x]
        if len(set(headers)) != n or len(vals) < len(rows) * n * 0.4:
            return "sparse or repeated headers"
        if (
            not vals
            or sum(len(x) == 1 and not x.isdigit() for x in vals) > len(vals) * 0.42
        ):
            return "diagram fragments"
        if any(
            len(x) > 100 or len(re.findall(r"\b[A-Za-z]\b", x)) > 4 for x in headers
        ):
            return "unreliable reading order"
    return ""


def kinds(rows):
    def classify(v):
        if re.search(r"[₹€£$]|\b(?:inr|usd|gbp|eur)\b", v, re.I):
            return "currency"
        if re.fullmatch(r"\d{1,4}[-/.]\d\d?[-/.]\d{1,4}(?:T.*)?", v):
            return "date"
        if re.fullmatch(r"[-+(\d][\d.,%)* ]*", v):
            return "numeric"
        return "text"

    return [
        next(iter(dict(Counter(classify(v) for v in col if v).most_common(1))), "text")
        for col in zip(*rows)
    ]
