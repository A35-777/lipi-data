"""Route on schema evidence before reading free text."""

import re
from dataclasses import replace

from .planner import normal, CODE, ID, words
from .quality import problem, kinds
from .reasoning import tables, resolve, emit, stop, OPS, tokens, present, summary_row
from . import reader

PERSON = re.compile(
    r"\b(?:who|whom|kaun|yaaru|kon|evaru|aaru)\b|कौन|कोण|কে(?:\s|[?।])|யார்|ఎవరు|ಯಾರು|ആരാണ്|કોણ|ਕੌਣ|کون",
    re.I,
)


def nearest(text, labels, encoder, threshold, margin):
    if not text.strip() or not 2 <= len(labels) <= 256:
        return ""
    vec = encoder.embed_queries([text])[0]
    scores = encoder.embed_passages(labels) @ vec
    j, k = scores.argsort()[-2:]
    return (
        labels[k] if scores[k] >= threshold and scores[k] - scores[j] >= margin else ""
    )


def semantic_plan(p, results, encoder):
    if p.conditions or p.intent in ("requirement", "summary"):
        return p
    tables = [r for r in results if r.table and not r.table.get("inferred")]
    if p.entities:
        if len(p.entities) != 1 or p.intent in OPS:
            return p
        key = p.entities[0]
        hits = [
            (r, row)
            for r in tables
            for row in r.table["rows"]
            if key in [v.upper() for v in row]
        ]
        if len(hits) != 1:
            return p
        r, row = hits[0]
        h = r.table["headers"]
        if any(present(normal(x), p.normalized) for x in h):
            return p
        if p.attribute and p.attribute != "order":
            return p
        residual = ID.sub("", CODE.sub("", p.query)).strip()
        label = ""
        if PERSON.search(residual):
            names = [
                x
                for x, v in zip(h, row)
                if 1 <= len(v.split()) <= 8
                and all(w[:1].isupper() for w in v.split())
                and any(c.islower() for c in v)
                and not any(c.isdigit() for c in v)
            ]
            if len(names) == 1:
                label = names[0]
        if not label:
            label = nearest(residual, h, encoder, 0.80, 0.028)
        if label:
            return replace(
                p,
                normalized=normal(label) + " " + key.lower(),
                attribute=label,
                answer_type="passage",
            )
    elif not p.query.isascii() and (
        p.years or p.intent in OPS or "total" in p.normalized
    ):
        vals = set()
        for r in tables:
            h = r.table["headers"]
            if p.years:
                if not set(p.years) <= set(h):
                    continue
                if not (
                    tokens(r.section + " " + r.title + " " + r.doc_id)
                    & tokens(p.normalized) - set(p.years)
                ):
                    # Cross-lingual fallback: match query topic against table title/headers with dense E5.
                    residual_q = re.sub(r"\b\d{4}\b", " ", p.query).strip()
                    cand_label = " ".join(
                        dict.fromkeys(
                            [r.title or r.doc_id.rsplit(".", 1)[0]]
                            + [x for x in h if not x.isdecimal()][:3]
                        )
                    )
                    if not residual_q or not cand_label:
                        continue
                    sim = float(
                        (
                            encoder.embed_passages([cand_label])
                            @ encoder.embed_queries([residual_q])[0]
                        ).item()
                    )
                    if sim < 0.78:
                        continue
            elif not "currency" in r.table.get("types", ()):
                continue
            for row in r.table["rows"]:
                if summary_row(row):
                    continue
                for v in row[:1] if p.years else row:
                    if 2 < len(v) < 42 and all(x.isalpha() or x in " .," for x in v):
                        vals.add(v)
        if any(present(v.lower(), p.normalized) for v in vals):
            return p
        label = nearest(
            re.sub(r"[a-zA-Z\d_]+", " ", p.query), sorted(vals), encoder, 0.775, 0.02
        )
        if label:
            return replace(
                p,
                normalized=p.normalized + " " + label.casefold(),
                intent="sum" if not p.years and "total" in p.normalized else p.intent,
                answer_type="money" if not p.years else p.answer_type,
            )
    return p


def vertical(p, pool, encoder):
    """Resolve a property/value grid only with evidence for its row and type."""
    if p.years or p.conditions or p.entities:
        return None
    for r in pool[:5]:
        if not r.table or r.table.get("inferred") or r.table.get("incomplete"):
            continue
        rows = r.table["rows"]
        if not 2 <= len(rows) <= 128 or not 2 <= len(rows[0]) <= 6:
            continue
        if not sum(len(row[0].split()) >= 2 for row in rows) >= len(rows) * 0.6:
            continue
        from .reasoning import number, unit

        fields = [
            j
            for j in range(1, len(rows[0]))
            if all(number(row[j]) is not None for row in rows)
        ]
        if len(fields) != 1:
            continue
        col = fields[0]
        labels = [row[0] for row in rows]
        scores = encoder.embed_passages(labels) @ encoder.embed_queries([p.query])[0]
        types = [unit(row[col]) for row in rows]
        duration = re.search(r"\bhow long\b", p.normalized)
        if duration and not p.unit:
            choices = [
                i for i, u in enumerate(types) if u in {"hours", "days", "hour", "day"}
            ]
        elif p.unit:
            choices = [i for i, u in enumerate(types) if u == unit(p.unit)]
            if not choices:
                continue
        else:
            choices = [i for i, u in enumerate(types) if not u]
        if not choices:
            continue
        best = max(choices, key=lambda i: scores[i])
        if scores.max() < 0.785 or scores[best] < 0.74:
            continue
        if p.query.isascii() and not reader.anchors(p.query, r.text):
            continue
        if not p.unit and not duration:
            # Distinguish an explicitly requested subgroup from the overall quantity.
            totals = [i for i in choices if "total" in tokens(labels[i])]
            if (
                len(totals) == 1
                and scores[best] - scores[totals[0]] < 0.065
                and tokens(labels[best]) & tokens(labels[totals[0]])
            ):
                discriminators = tokens(labels[best]) - tokens(labels[totals[0]])
                qualifiers = discriminators - {
                    v.lower() for v in re.findall(r"\b[A-Z]{2,}\b", labels[best])
                }
                if not (qualifiers or discriminators) & tokens(p.query):
                    best = totals[0]
            elif (
                len(choices) > 1
                and scores[best] - max(scores[i] for i in choices if i != best) < 0.012
            ):
                continue
        if r.dense_score < 0.785 or (
            r.dense_score < 0.81 and not reader.anchors(p.query, r.text)
        ):
            continue
        # An unrepresented subgroup or temporal qualifier cannot be
        # answered by a total just because the table shares a subject.
        if p.query.isascii() and "total" in tokens(labels[best]):
            missing = reader.anchors(p.query, r.text)
            qualifiers = reader.anchors(p.query, p.query) - missing
            if len(qualifiers) >= 3 and any(
                len(reader.anchors(p.query, x.text) & qualifiers) >= 2
                for x in pool
                if x.doc_id == r.doc_id and not x.table
            ):
                continue
        value = rows[best][col]
        answer = emit(
            p,
            value,
            [(r, best, col, value)],
            column=col,
            verified=False,
            mode="extractive",
        )
        return replace(
            answer,
            verification={
                **answer.verification,
                "method": "semantic property alignment",
                "similarity": float(scores[best]),
            },
        )
    return None


def linked_property(p, results, encoder):
    """Contrast multilingual property descriptions on one exactly linked row.

    Restrict to small homogeneous records. Never certify a semantic projection
    or guess a row from a vector. Require a margin over the identifier itself.
    """
    if p.entities or p.conditions or p.negated or p.years or p.intent in OPS or p.unit:
        return None
    if not results or not results[0].table or results[0].dense_score < 0.78:
        return None
    q = p.query.casefold()
    links = []
    for r in results:
        t = r.table
        if (
            not t
            or t.get("incomplete")
            or t.get("hierarchy")
            or not 2 <= len(t["headers"]) <= 16
        ):
            continue
        hs = t["headers"]
        if any(present(h.casefold(), q) for h in hs):
            continue
        for i, row in enumerate(t["rows"]):
            for j, key in enumerate(row):
                if (
                    len(key) >= 3
                    and any(c.isalpha() for c in key)
                    and present(key.casefold(), q)
                ):
                    links.append((r, i, j, key))
    if len(links) != 1:
        return None
    r, i, j, key = links[0]
    if r.doc_id != results[0].doc_id or r.dense_score < 0.76:
        return None
    residual = q.replace(key.casefold(), " ").strip(" ?.")
    if not residual or re.search(r"\d", residual):
        return None
    h = r.table["headers"]
    labels = [x.replace("_", " ") for x in h]
    scores = encoder.embed_passages(labels) @ encoder.embed_queries([residual])[0]
    runner, k = map(int, scores.argsort()[-2:])
    if k == j or scores[k] < 0.81 or scores[k] - scores[runner] < 0.04:
        return None
    value = r.table["rows"][i][k]
    if not value or summary_row(r.table["rows"][i]):
        return None
    a = emit(p, value, [(r, i, k, value)], mode="extractive", verified=False, column=k)
    return replace(
        a,
        verification={
            **a.verification,
            "method": "semantic property on literal row",
            "similarity": float(scores[k]),
            "margin": float(scores[k] - scores[runner]),
        },
    )


def route(p, results, fallback, encoder=None):
    valid = [
        r
        for r in results
        if not r.table
        or (
            not r.table.get("inferred")
            and not problem(
                r.table["headers"], r.table["rows"], r.metadata.get("format") == "pdf"
            )
        )
    ]
    if not results:
        return stop(p)
    # Multiple reductions in a flat plan have no operand tree.
    reductions = {"sum", "average", "maximum", "minimum", "count"}
    if p.intent in reductions and len(tokens(p.normalized) & reductions) > 1:
        return stop(p, msg="Multiple reductions need separate, explicit operands.")
    from .coordinates import worksheet

    cell_answer = worksheet(p, results)
    if cell_answer:
        return cell_answer
    from .binding import properties, plan_projection

    prop = properties(p, results, encoder)
    if prop:
        return prop
    p, refusal = plan_projection(p, valid)
    if refusal:
        return refusal
    if p.intent == "summary" and not p.entities and not p.query.isascii():
        # A native reference to a report may introduce a concrete property.
        direct = tables(replace(p, intent="lookup"), valid)
        if direct and direct.direct_answer and direct.table:
            return direct
    if encoder is None:
        # Custom retrievers may supply scores without cosine semantics. Do not
        # use those scores as evidence for an ungrounded native-language span.
        if not p.conditions and p.query.isascii():
            prose_only = [r for r in valid if not r.table]
            if prose_only:
                pol = reader.polar(replace(p, entities=()), prose_only, emit, stop)
                if pol and pol.direct_answer:
                    return pol
                from .passages import quantity

                explicit_q = quantity(p, valid)
                if explicit_q and explicit_q.direct_answer:
                    return explicit_q
        a = resolve(p, valid, fallback)
        if (
            not p.normalized.isascii()
            and not a.verified
            and a.direct_answer
            and not p.entities
            # An explicit property plus a unique transliteration can support
            # an unverified readback, even for a non-cosine custom retriever.
            and not (
                a.verification.get("method") == "cell"
                and a.verification.get("inferred_filter")
                and a.verification.get("source_match")
                and len(a.verification.get("evidence", [])) == 1
                and tokens(p.attribute)
                and tokens(p.attribute) <= tokens(a.plan.get("attribute", ""))
            )
            and not any(reader.anchors(p.query, r.text) for r in valid[:5])
        ):
            return stop(p)
        return a
    if p.intent == "summary" and not p.entities:
        a = resolve(p, valid, fallback)
        return replace(a, direct_answer="", verified=False)
    grouped = [r for r in valid if r.table]
    known = set(p.entities)
    keys = {
        x.upper()
        for r in grouped
        for row in r.table["rows"]
        for x in row
        if x.upper() in known
    }
    if known and not keys:
        # A code-shaped word in a prose question is not necessarily a record ID.
        if all(
            any(present(k, r.text.upper()) for r in valid if not r.table) for k in known
        ):
            prose_match = [
                r
                for r in valid
                if not r.table and all(present(k, r.text.upper()) for k in known)
            ]
            # Handle yes/no polarity questions containing prose labels (e.g., Severity-2, Tier-4).
            pol = reader.polar(replace(p, entities=()), prose_match, emit, stop)
            if pol and pol.direct_answer:
                return pol
            result = resolve(p, valid, fallback)
            if not result.direct_answer and result.status != "conflicting_evidence":
                alternative = reader.extract(p, prose_match, emit, stop)
                if alternative.direct_answer:
                    return alternative
            return result
        if any(
            any(
                v.upper().startswith(re.split(r"[-/\d]", k)[0])
                and (CODE.fullmatch(v) or ID.fullmatch(v))
                for r in grouped
                for row in r.table["rows"]
                for v in row
            )
            or re.search(r"^[A-Z]+[-/]\d+", k)
            for k in known
        ):
            return stop(p, "entity_not_found", "No matching record key.")
        p = replace(p, entities=())
    if known and keys and keys != known:
        return stop(p, "entity_not_found")
    if not p.entities and not p.conditions and not p.years and p.query.isascii():
        terms = tokens(p.normalized) - set(
            words(
                "what which how much where is was the a me tell show give please two this that my it"
            )
        )
        bare_nouns = {
            "cost",
            "rate",
            "fee",
            "charge",
            "fare",
            "budget",
            "revenue",
            "profit",
            "loss",
            "salary",
            "tax",
            "spend",
            "deficit",
            "population",
            "inflation",
            "income",
            "score",
            "price",
            "amount",
            "total",
            "value",
            "date",
            "status",
            "balance",
            "quantity",
            "count",
            "number",
            "average",
            "sum",
            "limit",
        }
        if len(terms) <= 1 and (
            p.attribute
            or terms <= bare_nouns
            or any(terms & tokens(r.text + " " + r.title) for r in grouped)
        ):
            return stop(p, "ambiguous_question", "Specify an item or a source.")
        if p.intent == "difference" and not any(
            present(v.lower(), p.normalized)
            for r in grouped
            for row in r.table["rows"]
            for v in row
            if len(v) > 2
        ):
            if len(terms) <= 2:
                return stop(p, "ambiguous_question")
    enriched = semantic_plan(p, valid, encoder)
    if enriched is not p:
        candidate = tables(enriched, valid)
        if candidate and candidate.direct_answer:
            return replace(
                candidate,
                verified=False,
                mode="extractive",
                verification={
                    **candidate.verification,
                    "method": "semantic schema alignment",
                },
            )
    if p.negated and p.intent in OPS and len(p.entities) == 1 and p.entities[0] in keys:
        key = p.entities[0]
        fields = {
            r.table["headers"][j]
            for r in grouped
            for row in r.table["rows"]
            for j, v in enumerate(row)
            if v.upper() == key
        }
        if len(fields) == 1 and re.search(
            r"(?:except|excluding|without|exclude)\s+" + re.escape(key.lower()),
            p.normalized,
        ):
            p = replace(
                p,
                entities=(),
                conditions=p.conditions
                + (normal(next(iter(fields))) + " != " + key.lower(),),
            )
    if p.entities or p.conditions or p.intent == "requirement":
        return resolve(p, valid, fallback)
    from .passages import definition, heading, quantity

    from .linguistic import event_subject, cardinal, year

    if not p.years and not p.conditions and not p.negated:
        fact = (
            event_subject(p, valid, emit, stop)
            or cardinal(p, valid, emit)
            or year(p, valid, emit)
        )
        if fact:
            return fact
    outline = heading(p, valid) or definition(p, valid)
    if outline:
        return outline
    polar = reader.polar(p, valid, emit, stop)
    if polar:
        return polar
    explicit = None
    if not p.entities and not p.conditions:
        explicit = quantity(p, valid)
        if explicit and (
            p.intent in {"maximum", "minimum"}
            or re.search(
                r"\b(?:time|hours?|minutes?|seconds?|temperature|temp|latency|noise|loudness|voltage|power|energy|frequency|weight|mass|distance|length)\b",
                p.query,
                re.I,
            )
            or (re.search(r"\bhow long\b", p.query, re.I) and re.search(r"\d", p.query))
        ):
            return explicit
    if (
        p.query.isascii()
        and not p.years
        and p.intent in {"extract", "lookup", "difference"}
    ):
        from .relations import read_relations

        a = read_relations(p, valid, emit, stop)
        if a and (a.direct_answer or a.status == "conflicting_evidence"):
            return a
    top = results[0]
    if top.is_correction:
        top = next((r for r in grouped if r.doc_id == top.doc_id), top)
    if (
        top.table
        and not top.table.get("inferred")
        and not p.years
        and p.intent not in OPS
    ):
        # Prefer explicit projection + row constraints over presentation summaries.
        if not top.is_correction:
            bound = tables(p, valid)
            if bound and (
                bound.direct_answer or bound.status == "conflicting_evidence"
            ):
                return bound
        # Preserve label-based tables, including abbreviated row labels and corrections.
        labels = [row[0] for row in top.table["rows"] if row]
        qwords = tokens(p.normalized)
        if any(tokens(h) & qwords for h in top.table["headers"][1:]) and any(
            (
                len(tokens(v) & qwords) >= 2
                or any(
                    len(t) > 1 and t in qwords
                    for t in re.findall(r"\(([A-Za-z]+)\)", v.lower())
                )
            )
            for v in labels
        ):
            excerpt = fallback()
            if (
                excerpt
                and excerpt.table
                and excerpt.mode == "table"
                and excerpt.primary_source
                and excerpt.primary_source.doc_id == top.doc_id
            ):
                return replace(
                    excerpt,
                    verified=False,
                    plan=p.to_dict(),
                    verification={"method": "table excerpt"},
                )
    if (
        not p.years
        and p.intent in {"extract", "lookup"}
        and not top.is_correction
        and not top.table
    ):
        direct = tables(p, valid)
        if (
            direct
            and direct.direct_answer
            and direct.table
            and present(direct.plan.get("attribute", "").casefold(), p.query.casefold())
        ):
            return direct
    if p.intent not in OPS or p.intent == "count":
        property_answer = vertical(p, results, encoder)
        if property_answer:
            return property_answer
    if (
        p.years
        or p.intent in OPS
        or results[0].table
        and not results[0].table.get("inferred")
    ):
        a = (
            resolve(p, valid, fallback)
            if p.intent in {"maximum", "minimum"}
            else tables(p, valid)
        )
        if a:
            if (
                a.direct_answer
                or a.status == "conflicting_evidence"
                or a.summary.startswith("Uncached")
            ):
                return a
            if (
                p.intent in OPS
                and results[0].table
                and not results[0].table.get("inferred")
            ):
                return a
    if p.query.isascii() and re.match(
        r"^(?:is|are|does|can|did|was|were|must|has|have|should)\b", p.normalized
    ):
        return stop(p)
    if (
        any(r.table for r in results[:1])
        and not results[0].table.get("inferred")
        and not p.years
    ):
        if not reader.anchors(p.query, results[0].text):
            return stop(p)
    if (
        p.intent in {"sum", "average", "count"}
        and results[0].table
        and not results[0].table.get("inferred")
    ):
        return stop(p)
    if (
        top.table
        and not top.table.get("inferred")
        and p.normalized.startswith("how many ")
    ):
        return stop(p, msg="No measured field matches the requested quantity.")
    aligned = linked_property(p, valid, encoder)
    if aligned:
        return aligned
    answer = reader.extract(p, results, emit, stop)
    if (
        not answer.direct_answer
        and answer.status == "insufficient_evidence"
        and explicit
    ):
        return explicit
    if (
        not p.entities
        and not p.years
        and p.intent not in OPS
        and top.dense_score >= 0.75
        and (top.lexical_score > 0 or reader.anchors(p.query, top.text))
    ):
        excerpt = fallback()
        if (
            excerpt
            and excerpt.primary_source
            and (excerpt.mode == "steps" or not answer.direct_answer)
        ):
            return replace(
                excerpt,
                direct_answer="",
                verified=False,
                status=answer.status if not answer.direct_answer else "answered",
                plan=p.to_dict(),
                verification={"method": "retrieved context only"},
            )
    return answer
