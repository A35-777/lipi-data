"""New documents exercise the same failure classes without fixture-specific values."""

import json
from pathlib import Path
import numpy as np
import pytest
from lipi_data import Retriever, plan_query


class Constant:
    dimension = 2
    name = "constant"

    def embed_queries(self, batch):
        return np.ones((len(batch), 2))

    embed_passages = embed_queries


@pytest.fixture
def lib():
    return Retriever(embedder=Constant())


@pytest.mark.parametrize(
    "clause,q,value",
    [
        ("An access ticket is mandatory.", "Is an access ticket optional?", "No"),
        ("The rain shield is optional.", "Is the rain shield compulsory?", "No"),
        ("Late registration is not required.", "Is late registration mandatory?", "No"),
        ("A nameplate is required.", "Is a nameplate mandatory?", "Yes"),
        ("A stencil is optional.", "Is a stencil optional?", "Yes"),
        (
            "A senior engineer may reset the fuse for backup units.",
            "Who may reset the fuse for backup units?",
            "senior engineer",
        ),
        (
            "Overnight stays require an adult escort.",
            "What do overnight stays require?",
            "adult escort",
        ),
        (
            "The retry parameter accepts fast or slow.",
            "Which values does the retry parameter accept?",
            "fast or slow",
        ),
        (
            "The backup unit has eleven bypass ports.",
            "How many bypass ports are there?",
            "11",
        ),
        ("It has twenty-four copper leads.", "How many copper leads?", "24"),
        (
            "The Raptor uses the JF72 processor.",
            "Which processor does the Raptor use?",
            "JF72",
        ),
        ("A NUL byte separates strings.", "What byte separates strings?", "NUL"),
        (
            "The oscillator runs at 84 kHz.",
            "What frequency does the oscillator run at?",
            "84 kHz",
        ),
        (
            "The export format has media type image/webp.",
            "What is the export media type?",
            "image/webp",
        ),
        (
            "Symbols containing spaces are enclosed in angle brackets.",
            "What surrounds symbols containing spaces?",
            "angle brackets",
        ),
        (
            "The 2034 schedule lists a rebate of £3,591 for vendors.",
            "What is the rebate for vendors?",
            "£3,591",
        ),
        (
            "For overseas delegates the amount is €340.",
            "Amount for overseas delegates?",
            "€340",
        ),
    ],
)
def test_relation(lib, clause, q, value):
    lib.add_text(clause, doc_id="manual")
    a = lib.ask(q)
    assert a.direct_answer == value, (a.summary, a.status)
    assert not a.verified and a.highlights[0].text in clause


def test_money_difference(lib):
    lib.add_text(
        "The adult ticket price is €113. The child ticket price is €38.", doc_id="fares"
    )
    a = lib.ask("What is the ticket price difference between adult and child?")
    assert a.direct_answer == "€75" and len(a.verification["evidence"]) == 2
    assert not a.verified


def test_incompatible_prose_amounts(lib):
    lib.add_text(
        "The fee for visitors is $87. The fee for residents is £23.", doc_id="fees"
    )
    a = lib.ask("Fee difference between visitors and residents?")
    assert not a.direct_answer and a.status == "conflicting_evidence"


def test_condition_is_not_unconditional(lib):
    lib.add_text("A pass is optional only if the driver is present.")
    assert not lib.ask("Is a pass mandatory?").direct_answer


def test_where_question(lib):
    lib.add_records([{"Code": "JP-953", "Price": "₹600"}], "catalogue")
    assert not plan_query("Where can I find a map?").conditions
    assert lib.ask("Where can I find a map?").status == "insufficient_evidence"
    assert plan_query("Average price where code = JP-953").conditions


@pytest.mark.parametrize(
    "phrase",
    [
        "Price gap between",
        "Gap in price between",
        "Compare price of",
        "Absolute difference in price between",
    ],
)
def test_comparison_paraphrases(lib, phrase):
    for k, v in [("VX-708", "£10"), ("VX-626", "£35")]:
        lib.add_records([{"Code": k, "Price": v}], k)
    a = lib.ask(phrase + " VX-708 and VX-626")
    assert a.verified and a.direct_answer == "£25" and len(a.sources) == 2


def test_percent_order(lib):
    for k, v in [("BX-92", 68), ("BX-89", 85)]:
        lib.add_records([{"Code": k, "Length": v}], k)
    assert lib.ask("Length of BX-92 as a percentage of BX-89").direct_answer == "80%"
    assert lib.ask("Length of BX-89 as a percentage of BX-92").direct_answer == "125%"
    assert not lib.ask(
        "Length of BX-92 as a percentage of BX-89 for expired contracts"
    ).direct_answer


@pytest.mark.parametrize(
    "phrase", ["recorded as", "reported as", "shown as", "listed as", "given as"]
)
def test_conflict_precedence(lib, phrase):
    for name, v in [("summary", "₹520"), ("refund", "₹710")]:
        lib.add_records([{"Ref": "AG-73", "Amount": v}], name)
    q = "How much is " + phrase + " the amount for AG-73?"
    a = lib.ask(q)
    assert a.status == "conflicting_evidence" and not a.verified and not a.direct_answer
    assert {s.doc_id for s in a.sources} == {"summary", "refund"}
    assert all(x in a.summary for x in ["₹520", "₹710"])
    lib.add_records(
        [{"Ref": "AG-73", "Amount": "₹710"}],
        "refund",
        metadata={"supersedes": ["summary"]},
    )
    assert lib.ask(q).direct_answer == "₹710"


def test_agreeing_duplicates(lib):
    for f in ("copy", "main"):
        lib.add_records([{"Key": "XY-36", "Amount": "$200"}], f)
    a = lib.ask("Amount for XY-36")
    assert a.direct_answer == "$200" and len(a.sources) == 2


@pytest.mark.parametrize(
    "key,val",
    [("Marine Studies", "8.52"), ("Architecture", "7.65"), ("History", "6.10")],
)
def test_named_thresholds(lib, key, val):
    lib.add_records(
        [
            {"Track": k, "Minimum CPI": v}
            for k, v in [
                ("Marine Studies", "8.52"),
                ("Architecture", "7.65"),
                ("History", "6.10"),
            ]
        ],
        "registrar",
    )
    a = lib.ask(f"What is the minimum CPI for {key}?")
    assert a.verified and a.direct_answer == val
    a = lib.ask("Which track has the highest CPI?")
    assert (
        a.direct_answer == "Marine Studies" and a.calculation["winning_value"] == "8.52"
    )
    assert lib.ask("Which track has the lowest CPI?").direct_answer == "History"


def test_argmax_ties(lib):
    lib.add_records(
        [{"Region": "West", "Density": "13"}, {"Region": "East", "Density": "13"}],
        "survey",
    )
    a = lib.ask("Which region has the highest density?")
    assert not a.direct_answer and a.status == "ambiguous_question"


def test_reordered_conflict_and_explicit_supersession(lib):
    lib.add_records([{"Claim": "WD-88", "Cost": "£43", "Area": "Riga"}], "initial")
    lib.add_records([{"Area": "Riga", "Cost": "£52", "Claim": "WD-88"}], "recheck")
    a = lib.ask("Cost for WD-88")
    assert a.status == "conflicting_evidence"
    assert len(a.verification["evidence"]) == 2
    lib.add_records(
        [{"Area": "Riga", "Cost": "£52", "Claim": "WD-88"}],
        "recheck",
        metadata={"supersedes": ["initial"]},
    )
    assert lib.ask("Cost for WD-88").direct_answer == "£52"


def test_absent_program(lib):
    lib.add_records(
        [
            {"Track": "Illustration", "CPI": "6.28"},
            {"Track": "Mathematics", "CPI": "7.53"},
        ],
        "guide",
    )
    assert not lib.ask("Minimum CPI for Design?").direct_answer


def test_unknown_comparison_constraint(lib):
    lib.add_records(
        [{"Code": "PQ-11", "Price": "₹124"}, {"Code": "PQ-12", "Price": "₹170"}],
        "market",
    )
    a = lib.ask("Gap between PQ-11 and PQ-12 in price after discount")
    assert not a.direct_answer and not a.verified


def test_polarity_collision(lib):
    lib.add_text("The waiver is optional.", "west")
    lib.add_text("The waiver is mandatory.", "east")
    assert lib.ask("Is the waiver mandatory?").status == "conflicting_evidence"


@pytest.mark.parametrize(
    "q,v",
    [
        ("How many required credits for Forestry?", "135"),
        ("What is the minimum CPI for Forestry?", "7.35"),
        ("How many credits does Robotics require?", "143"),
    ],
)
def test_named_track_question_forms(lib, q, v):
    lib.add_records(
        [
            {"Course": k, "Required credits": n, "Minimum CPI": g}
            for k, n, g in [("Forestry", 135, "7.35"), ("Robotics", 143, "8.17")]
        ],
        "degrees",
    )
    a = lib.ask(q)
    assert a.direct_answer == v and a.verified


def test_reordered_implicit_payment(lib):
    lib.add_records([{"No": "WR-85", "Period": 2035, "Fee": "€10"}], "a")
    lib.add_records([{"Fee": "€43", "No": "WR-85", "Period": 2035}], "b")
    a = lib.ask("How much is recorded for WR-85?")
    assert a.status == "conflicting_evidence" and len(a.sources) == 2
    assert (
        lib.ask("How much is recorded for WR-85?", document_ids=["b"]).direct_answer
        == "€43"
    )


def test_multiple_money_fields(lib):
    lib.add_records([{"Code": "GD-52", "Cost": "€87", "Price": "€102"}], "store")
    a = lib.ask("How much for GD-52?")
    assert a.status == "ambiguous_question" and not a.direct_answer


@pytest.mark.parametrize("verb", ["Represent", "Write", "Express", "State"])
def test_percentage_verb(lib, verb):
    lib.add_records(
        [{"Ref": "CK-62", "Seats": 12}, {"Ref": "CK-78", "Seats": 16}], "table"
    )
    assert (
        lib.ask(
            f"{verb} seats on CK-62 as a percentage of seats on CK-78."
        ).direct_answer
        == "75%"
    )


def test_action_object(lib):
    lib.add_text("Special requests need a written explanation.")
    assert (
        lib.ask("What do special requests need?").direct_answer == "written explanation"
    )


def test_descriptive_location(lib):
    lib.add_text("The laboratory occupies the front building.")
    assert (
        lib.ask("Which building does the laboratory occupy?").direct_answer
        == "front building"
    )
