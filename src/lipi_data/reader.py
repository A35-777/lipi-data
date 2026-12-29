"""Local extractive reader. Never generates tokens or loads remote code."""

from __future__ import annotations
import os, re, sys
from functools import lru_cache
from pathlib import Path
from dataclasses import replace

from .planner import words
from .ranking import romanize_query_tokens


DEFAULT_READER = "deepset/xlm-roberta-base-squad2"


def directory():
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "reader"
    if os.getenv("LIPI_DATA_READER"):
        return Path(os.environ["LIPI_DATA_READER"])
    cached = Path.home() / ".cache" / "lipi-data" / "reader"
    if cached.exists():
        return cached
    return DEFAULT_READER


@lru_cache(maxsize=1)
def load(path):
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering

    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForQuestionAnswering.from_pretrained(
            path, local_files_only=True, use_safetensors=True, trust_remote_code=False
        )
        .to("cpu")
        .eval()
    )
    if not tokenizer.is_fast:
        raise ValueError("Reader requires a fast tokenizer for exact offsets")
    return tokenizer, model


def candidates(query, contexts):
    import torch

    tok, model = load(directory())
    if len(tok(query)["input_ids"]) > 144:
        return []
    enc = tok(
        [query] * len(contexts),
        contexts,
        max_length=384,
        truncation="only_second",
        padding=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping").tolist()
    with torch.inference_mode():
        logits = model(**enc)
    result = []
    for i, txt in enumerate(contexts):
        start, end = logits.start_logits[i], logits.end_logits[i]
        null = float(start[0] + end[0])
        seq = enc.sequence_ids(i)
        valid = [
            j
            for j, k in enumerate(seq)
            if k == 1 and offsets[i][j][1] > offsets[i][j][0]
        ]
        if not valid:
            continue
        a = start.tolist()
        b = end.tolist()
        pairs = (
            (a[j] + b[k] - null, j, k)
            for j in valid
            for k in range(j, min(valid[-1] + 1, j + 36))
        )
        score, j, k = max(pairs)
        left, right = offsets[i][j][0], offsets[i][k][1]
        raw = txt[left:right]
        left += len(raw) - len(raw.lstrip())
        right = left + len(raw.strip())
        if left < right:
            result.append((score, i, left, right))
    return result


def anchors(q, text):
    query = set(words(q)) - set(
        "what is the a how which number of on in are why that do does many where much to at it from for was has were an who this and when did be by".split()
    )
    hits = query & set(words(text))
    if not q.isascii():
        trans = {w.lower() for w in romanize_query_tokens(q) if len(w) > 3}
        hits |= trans & set(words(text))
    return hits


def grounded(q, r, others):
    text = r.text + " " + r.title + " " + r.section
    # Acronyms and publication numbers may be in a running title or a
    # neighboring chunk. Require support from the same document.
    support = (
        text
        + " "
        + " ".join(
            o.text
            for o in others
            if o.doc_id == r.doc_id and not getattr(o, "table", None)
        )
    )
    numbers = set(re.findall(r"\d+(?:\.\d+)?", q))
    if numbers - set(re.findall(r"\d+(?:\.\d+)?", support)):
        return False
    hit = anchors(q, text)
    rivals = [
        other.dense_score
        for other in others
        if other is not r and other.doc_id != r.doc_id
    ]
    margin = r.dense_score - max(rivals, default=0)
    if r.dense_score < 0.77 or margin < -0.045:
        return False
    # Sparse contact or attribution blocks often match a single requested
    # field but omit the organization or event it belongs to.
    if q.isascii() and len(words(r.text)) < 32 and r.dense_score < 0.825:
        requested = anchors(q, q)
        if len(requested) >= 3 and len(hit) < 2:
            return False
    entities = set(re.findall(r"\b[A-Z]{2,}\b", q))
    if entities and any(x.lower() not in support.lower() for x in entities):
        return False
    if not hit and not q.isascii() and r.dense_score >= 0.8 and margin >= -0.01:
        from .linguistic import cognates

        names = cognates(q, text)
        if len(names) >= 2 or any(len(x) >= 5 for x in names):
            return True
    return bool(hit) or (not q.isascii() and r.dense_score >= 0.845 and margin >= 0.008)


def polar(p, results, emit, stop):
    if not re.match(
        r"^(?:am|are|is|did|does|do|was|were|can|has|have|must|will|should)\b",
        p.normalized,
    ):
        return None
    terms = set(words(p.normalized)) - set(
        "a an at the on to in by of for from can are is did does do was were has have must be will should any it that not".split()
    )
    evidence = []
    for r in results[:5]:
        if r.table:
            continue
        for clause in re.split(r"(?<=[.!?;])\s+|,\s+(?:while|although|but)\s+", r.text):
            text = clause.lower()
            neg = re.search(
                r"\b(?:not|never|no|no longer|cannot|prohibited|forbidden|barred|discontinued|ceased|abolished|stopped|cancelled|withdrawn|retired|eliminated|deprecated|expired|terminated|halted|suspended|ended|inactive|ineligible|unavailable)\b",
                text,
            )
            inverse = any(
                len(t) > 4
                and re.search(r"\b(?:un|non-?|dis)" + re.escape(t) + r"s?\b", text)
                for t in terms
            )
            hits = {t for t in terms if t in text}
            if (
                (neg or inverse)
                and hits
                and (len(hits) + inverse) >= max(2, len(terms) * 0.46)
            ):
                evidence.append((len(hits), r, clause))
    # A withdrawal can be expressed in a second coordinated clause.
    if not evidence:
        for r in results[:4]:
            if r.table or not grounded(p.query, r, results[:5]):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", r.text):
                if re.search(
                    r"\b(?:discontinued|abolished|withdrawn|ceased|cancelled)\b",
                    sentence,
                    re.I,
                ):
                    hits = terms & set(words(sentence))
                    if len(hits) >= max(3, len(terms) * 0.50):
                        evidence.append((len(hits), r, sentence))
    if evidence:
        _, r, s = max(evidence, key=lambda x: x[0])
        if p.negated:
            return stop(p)
        return emit(p, "No", [(r, None, None, s)], verified=False, mode="extractive")
    if terms and not terms & {"mandatory", "optional", "required", "compulsory"}:
        for r in results[:4]:
            if r.table:
                continue
            for clause in re.split(
                r"(?<=[.!?;])\s+|,\s+(?:while|although|but)\s+", r.text
            ):
                if (
                    all(t in clause.casefold() for t in terms)
                    and not re.search(
                        r"\b(?:if|unless|not|never|except|no|without)\b", clause, re.I
                    )
                    and not p.negated
                ):
                    return emit(
                        p,
                        "Yes",
                        [(r, None, None, clause)],
                        verified=False,
                        mode="extractive",
                    )
    return None


def _available(loc) -> bool:
    if isinstance(loc, Path):
        return (loc / "model.safetensors").is_file()
    try:
        load(loc)
        return True
    except Exception:
        return False


def extract(p, results, emit, stop):
    q = p.query
    if not _available(directory()):
        return stop(p, msg="Local QA weights unavailable. Set LIPI_DATA_READER.")
    pool = [
        r
        for r in results[: (6 if q.isascii() else 16)]
        if r.kind != "properties" and (not r.table or r.table.get("inferred"))
    ]
    selected = [r for r in pool if grounded(q, r, results[:6])][:2]
    if not q.isascii() and pool:
        from .linguistic import loan_phrase

        borrowed = [
            r
            for r in pool
            if r.doc_id == pool[0].doc_id
            and r.dense_score >= 0.79
            and r.dense_score >= pool[0].dense_score - 0.035
            and loan_phrase(q, r.text)
        ]
        if borrowed:
            selected = (borrowed + [r for r in selected if r not in borrowed])[:3]
    if not selected:
        return stop(p)
    # A person question requires support for the requested event, not
    # just the co-occurrence of a person's name with the event's topic.
    predicate = re.match(r"(?i)^who\s+([a-z]+ed)\b", q.strip())
    if predicate and not re.match(
        r"(?i)^\s+(?:at|in|on|with|for|by|during)\b", q[predicate.end() :]
    ):
        stem = predicate[1][:-2].lower()
        selected = [
            r for r in selected if any(t.startswith(stem) for t in words(r.text))
        ]
        if not selected:
            return stop(p)
    if not q.isascii():
        # Resolve loanwords back to their local spelling in the question.
        # Keep only exact sentence spans. Do not lower the null threshold.
        from .linguistic import loan_phrase

        aligned = []
        for r in selected:
            for match in re.finditer(r"[^.!?]+(?:[.!?]|$)", r.text):
                for phrase in loan_phrase(q, match[0]):
                    aligned.append((r, match, phrase))
        if (
            1 <= len(aligned) <= 6
            and len({phrase.casefold() for _, _, phrase in aligned}) == 1
        ):
            # Use a shared source-language gloss for every competing sentence.
            gloss = aligned[0][2]
            paired = sorted(
                candidates(q + " (" + gloss + ")", [m[0] for _, m, _ in aligned]),
                reverse=True,
            )
            if paired:
                margin, index, a, b = paired[0]
                item, match, _ = aligned[index]
                span = match[0][a:b]
                if (
                    margin >= 0
                    and (len(paired) == 1 or margin - paired[1][0] >= 0.65)
                    and len(span) > 1
                    and span.casefold() not in (q + " " + gloss).casefold()
                ):
                    answer = emit(
                        p,
                        span,
                        [(item, None, None, span)],
                        verified=False,
                        mode="extractive",
                    )
                    return replace(
                        answer,
                        verification={
                            **answer.verification,
                            "method": "local extractive QA",
                            "start": match.start() + a,
                            "end": match.start() + b,
                            "null_margin": round(margin, 4),
                            "floor": 0.0,
                            "aligned_terms": gloss,
                        },
                    )
    spans = candidates(q, [r.text for r in selected])
    if not spans:
        return stop(p)
    spans.sort(reverse=True)
    score, i, left, right = spans[0]
    if not q.isascii() and score < 0:
        # A second pass over independently grounded sentences avoids
        # unrelated nearby prose displacing the reader's null token.
        from .linguistic import cognates

        chunks = []
        coords = []
        for item in selected:
            for match in re.finditer(r"[^.!?]+(?:[.!?]|$)", item.text):
                line = match.group()
                linked = cognates(q, line)
                if not (len(linked) >= 2 or any(len(x) >= 5 for x in linked)):
                    continue
                chunks.append(line)
                coords.append((item, match.start()))
        if 1 <= len(chunks) <= 6:
            rerun = candidates(q, chunks)
            spans = sorted(
                [(v, j, a + coords[j][1], b + coords[j][1]) for v, j, a, b in rerun],
                reverse=True,
            )
            if not spans:
                return stop(p)
            score, i, left, right = spans[0]
            selected = [item for item, _ in coords]
    r = selected[i]
    value = r.text[left:right]
    if not value.strip():
        return stop(p)
    if value[-1:] in ".,;:" and value[:-1].strip() and value[-2:-1].isdigit():
        right -= 1
    if value.endswith(")") and "(" not in value:
        right -= 1
    article = re.match(r"^(?:A|An)\s+(?=[a-z])", value)
    if article:
        left += article.end()
    value = r.text[left:right]
    # Development null/answer parity point. See evaluation/v05/calibrate.py.
    floor = 0.0
    if (
        score < floor
        or (len(value) < 2 and not value.isnumeric())
        or not any(c.isalnum() for c in value)
    ):
        return stop(p)
    if len(spans) > 1:
        rival, k, a, b = spans[1]
        if (
            score - rival < 0.65
            and selected[k].text[a:b].casefold() != value.casefold()
        ):
            return stop(p, "ambiguous_question")
    # A complete physical unit belongs to the quantity. Keep the actual
    # source offset, even for a leading parenthesis or variable assignment.
    from .passages import MEASURE

    if value.startswith("(") and ")" not in value:
        left += 1
    assignment = re.fullmatch(
        r"[\w₀-₉]+\s*=\s*([-+]?\d+(?:\.\d+)?%?)", r.text[left:right]
    )
    if assignment:
        left += assignment.start(1)
    # Trim bounds outside a single measured quantity. Keep the highlighted
    # offsets tied to the original passage.
    bounded = re.match(
        r"(?i)(?:up to|at most|at least|about|roughly|approximately)\s+",
        r.text[left:right],
    )
    if bounded and MEASURE.match(r.text, left + bounded.end()):
        left += bounded.end()
    m = MEASURE.match(r.text, left)
    if (
        m
        and m.end() > right
        and (m[2].casefold() in q.casefold() or "long" in words(q))
    ):
        right = m.end()
    value = r.text[left:right]
    if re.match(r"(?i)^who\b", q) and not any(c.isalpha() for c in value):
        return stop(p)
    if value.isdecimal():
        # A count followed by a proper compound modifier and the requested
        # noun is incomplete without its source qualifier.
        compound = re.match(
            r"(?:\s+[A-Z][A-Za-z0-9-]+)+\s+([A-Za-z]+)\b", r.text[right:]
        )
        if compound and compound[1].casefold() in q.casefold().split():
            right += compound.end()
            value = r.text[left:right]
    if not value.strip() or value.casefold() in q.casefold().split():
        return stop(p)
    # In a request for a name, a generic head noun after a proper name
    # describes its type. Preserve the exact source offsets of the name.
    if "name" in words(q) and " " in value:
        name, tail = value.rsplit(" ", 1)
        if name.istitle() and tail.islower() and tail in words(q):
            right = left + len(name)
            value = name
    # For an identifier keep the exact token, not a preceding class label.
    code = re.fullmatch(r"[A-Za-z]+\s+([A-Z][A-Z0-9]*(?:[-/]\w+)+)", value)
    if code and any(c.isdigit() for c in code[1]):
        left += code.start(1)
        value = code[1]
    # A capitalized type noun can be part of a multi-token organization name.
    tail = re.match(r"\s+([A-Z][a-z]+)\b", r.text[right:])
    if (
        tail
        and value[0].isupper()
        and tail[1].lower() in words(q)
        and not value.isnumeric()
    ):
        right += tail.end()
        value = r.text[left:right]
    # Preserve verbatim offsets. Canonicalize single cardinal answers
    # independently of the highlighted passage for numeric comparisons.
    cardinal = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    head = value.casefold().split()[0]
    direct = value
    if head in cardinal:
        suffix = value[len(head) :]
        if suffix and suffix.strip().split()[0] in {"times", "times/year"}:
            suffix = ""
        measure = re.match(
            r"\s+(?:days?|weeks?|months?|years?|minutes?|hours?|seconds?)\b",
            r.text[right:],
            re.I,
        )
        if (
            measure
            and len(value) == len(head)
            and re.search(r"\b" + measure[0].strip() + r"\b", q, re.I)
        ):
            right += measure.end()
            value = r.text[left:right]
            suffix = measure[0]
        if suffix or p.answer_type == "number":
            direct = str(cardinal.index(head)) + suffix
    answer = emit(
        p, direct, [(r, None, None, value)], mode="extractive", verified=False
    )
    return replace(
        answer,
        verification={
            **answer.verification,
            "method": "local extractive QA",
            "start": left,
            "end": right,
            "null_margin": round(score, 4),
            "floor": floor,
        },
    )
