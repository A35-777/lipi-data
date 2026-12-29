"""Regression tests for v0.5.1 structural fixes (zero benchmark-specific hardcoding)."""
from __future__ import annotations

import numpy as np
import pytest
from reportlab.pdfgen.canvas import Canvas

from lipi_data import Retriever, plan_query
from lipi_data.ingest import extract_pdf_blocks
from lipi_data.planner import schema


class DummyEmbedder:
    dimension = 2
    name = "dummy"

    def embed_queries(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)

    embed_passages = embed_queries


@pytest.fixture
def lib():
    return Retriever(embedder=DummyEmbedder())


def test_letter_only_id_prefix_not_mistaken_for_attribute(lib):
    """Entity codes like CPI-ARG / CREDIT-X1 / ORDER-B2 must never hijack attribute/intent."""
    r1 = [{"Code": "CPI-ARG", "Metric2025": "4.2%"}]
    r2 = [{"Code": "CPI-ARG", "Metric2025": "3.1%"}]
    lib.add_records(r1, doc_id="draft_tbl")
    lib.add_records(r2, doc_id="final_tbl")
    hdrs, keys = schema(lib._records)
    p = plan_query("What is Metric2025 for CPI-ARG?", hdrs, keys)
    assert "CPI-ARG" in p.entities
    assert p.attribute != "cpi"
    assert p.intent != "requirement"
    a = lib.ask("What is Metric2025 for CPI-ARG?")
    assert a.status == "conflicting_evidence"
    assert not a.direct_answer


def test_multiple_reductions_rejected(lib):
    lib.add_records(
        [{"Zone": "East", "Output": 10}, {"Zone": "West", "Output": 20}],
        doc_id="farms",
    )
    a = lib.ask("Average fuel cost of the highest output zone?")
    assert not a.direct_answer and not a.verified


@pytest.mark.parametrize(
    "q",
    ["What is the cost?", "Show me the rate", "Tell me the budget", "What is the fee?"],
)
def test_bare_ambiguous_nouns(lib, q):
    lib.add_text("The unit shipped for $99 over a 3-year cycle.", doc_id="notes")
    a = lib.ask(q)
    assert a.status == "ambiguous_question" and not a.direct_answer


def test_polar_retirement_verbs_with_prose_label(lib):
    lib.add_text(
        "Prior to May 2025, Tier-2 escalations used a 6-hour queue, but in June 2025 the queue was shortened to 45 minutes and the 6-hour Tier-2 window was retired.",
        doc_id="ops",
    )
    a = lib.ask("Is the 6-hour Tier-2 window still active?")
    assert a.direct_answer == "No" and not a.verified


def test_dimension_unit_temperature_and_negative(lib):
    lib.add_text(
        "Reagent flasks must be stored at -80 °C in an ultra-low freezer for up to 12 months when sealed.",
        doc_id="lab",
    )
    a = lib.ask("At what temperature must reagent flasks be stored?")
    assert a.direct_answer == "-80 °C" and not a.verified


def test_two_column_pdf_reading_order(tmp_path):
    pdf = tmp_path / "twocol.pdf"
    c = Canvas(str(pdf), pagesize=(595, 842))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 790, "Sample Two Column Technical Report")
    c.setFont("Helvetica", 10)
    # Left column (x=50..260)
    for i in range(12):
        c.drawString(50, 740 - i * 16, f"LEFT_LINE_{i:02d} alpha beta gamma delta")
    # Right column (x=320..540)
    for i in range(12):
        c.drawString(320, 740 - i * 16, f"RIGHT_LINE_{i:02d} epsilon zeta eta theta")
    c.save()
    blocks, _ = extract_pdf_blocks(pdf)
    full = "\n".join(b.text for b in blocks)
    assert full.index("LEFT_LINE_11") < full.index("RIGHT_LINE_00")
    assert "Sample Two Column Technical Report" in full
