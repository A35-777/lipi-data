"""Explicit, in-memory follow-ups. No global conversation state."""

from __future__ import annotations
from dataclasses import replace
import re
from .planner import plan_query, ID
from .reasoning import localize, stop
from .types import Answer, TextSegment, SearchResponse


class Session:
    def __init__(self, retriever):
        self.retriever = retriever
        self.history: list[SearchResponse] = []

    def clear(self) -> None:
        self.history.clear()

    def search(self, query: str, **options) -> SearchResponse:
        q = query.strip()
        n = q.casefold().strip(" ?.!")
        prev = self.history[-1] if self.history else None
        if prev and prev.answer and prev.answer.primary_source:
            a = prev.answer
            if n in {
                "which document says that",
                "source",
                "explain that calculation",
                "isko hindi mein batao",
                "in hindi",
            }:
                if "hindi" in n:
                    answer = localize(a, "hi")
                else:
                    msg = ", ".join(s.citation or s.title for s in a.sources)
                    if "calculation" in n:
                        c = a.calculation
                        msg = (
                            (
                                c["operation"]
                                + "("
                                + ", ".join(c["inputs"])
                                + ") = "
                                + a.direct_answer
                            )
                            if c
                            else "No calculation was used."
                        )
                    answer = replace(
                        a,
                        summary=msg,
                        summary_segments=(TextSegment(msg),),
                        direct_answer="",
                        verified=False,
                    )
                return replace(
                    prev, query=q, answer=replace(answer, query=q), latency_ms=0
                )
            if n in {
                "what about the previous year",
                "previous year",
                "and the previous year",
            }:
                years = plan_query(a.query).years
                if len(years) == 1:
                    q = a.query.replace(years[0], str(int(years[0]) - 1))
                else:
                    return replace(
                        prev,
                        query=q,
                        results=(),
                        answer=stop(
                            plan_query(q),
                            "ambiguous_question",
                            "Specify the reference year.",
                        ),
                    )
            elif (
                n in {"how much higher is that", "how much higher"}
                and len(self.history) >= 2
            ):
                other = self.history[-2].answer
                if (
                    other
                    and len(plan_query(a.query).entities)
                    == len(plan_query(other.query).entities)
                    == 1
                    and a.plan.get("attribute") == other.plan.get("attribute")
                ):
                    q = (
                        "difference in "
                        + a.plan["attribute"]
                        + " between "
                        + plan_query(a.query).entities[0]
                        + " and "
                        + plan_query(other.query).entities[0]
                    )
            elif (
                n in {"and for the second product", "and the second product"}
                and a.table
                and len(a.table.rows) >= 2
            ):
                q = a.plan.get("attribute", "") + " for " + a.table.rows[1][0]
            elif n in {"is there an exception", "any exceptions"}:
                q = "exceptions to " + a.query
                options.setdefault("document_ids", [a.primary_source.doc_id])
            elif (
                re.fullmatch(r"(?:what about|and|and for)\s+\S+", n)
                and len(ID.findall(n)) == 1
            ):
                q = (a.plan.get("attribute") or "") + " for " + ID.findall(q)[0]
        result = self.retriever.search(q, **options)
        self.history.append(result)
        self.history = self.history[-50:]
        return result

    def ask(self, query: str, **kwargs) -> Answer:
        if not query.strip():
            return self.retriever.ask(query)
        return self.search(query, **kwargs).answer or stop(plan_query(query))
