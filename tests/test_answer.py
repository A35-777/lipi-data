"""Tests for deterministic extractive answers, highlights and ranking signals."""

from __future__ import annotations

import json

import pytest

from lipi_data.answer import compose_answer, split_sentences
from lipi_data.ranking import (
    CORRECTION_BOOST,
    detect_correction,
    expand_query_tokens,
    find_highlight_spans,
)
from lipi_data.types import SearchResult


def _result(
    text: str,
    *,
    rank: int = 1,
    score: float = 0.9,
    doc_id: str = "doc.md",
    title: str = "Doc Title",
    citation: str = "",
    kind: str = "text",
    table=None,
    table_stats=None,
    page_start=None,
    page_end=None,
    section: str = "",
    source: str = "",
    source_link: str = "",
    is_correction: bool = False,
    correction_boost: float = 0.0,
    correction_label: str = "",
) -> SearchResult:
    return SearchResult(
        rank=rank,
        score=score,
        dense_score=score,
        lexical_score=score,
        text=text,
        doc_id=doc_id,
        chunk_index=0,
        best_view="raw",
        title=title,
        citation=citation or title,
        source=source,
        source_link=source_link,
        page_start=page_start,
        page_end=page_end,
        section=section,
        kind=kind,
        table=table,
        table_stats=table_stats,
        is_correction=is_correction,
        correction_boost=correction_boost,
        correction_label=correction_label,
    )


# ---------------------------------------------------------------------------
# Ranking helpers
# ---------------------------------------------------------------------------
def test_split_sentences_handles_abbreviations_and_bullets():
    sentences = split_sentences(
        "The minimum deposit is Rs. 1,000 per year. Visit any post office.\n\n"
        "- First bullet item here\n- Second bullet item here"
    )
    assert sentences == [
        "The minimum deposit is Rs. 1,000 per year.",
        "Visit any post office.",
        "First bullet item here",
        "Second bullet item here",
    ]
    assert split_sentences("") == []


def test_detect_correction_markers():
    assert detect_correction("Some text", title="Corrigendum: Rates")[:2] == (True, 1.0)
    assert detect_correction("Some text", title="Corrigendum: Rates")[3] == "Corrigendum"
    # A passing mention deep inside a longer document must NOT mark the whole
    # document as a correction (e.g. a ledger containing a "correction slip").
    body = detect_correction("x" * 700 + " This circular supersedes the earlier rate table.")
    assert body[0] is False
    long_doc = detect_correction(
        "Synthetic benchmark corpus for Lipi Data. " + "x" * 700 + " *Correction slip: INV-704 is linked to SO-2606."
    )
    assert long_doc[0] is False
    # A leading correction-slip notice is a correction (strength 0.9).
    slip = detect_correction("*Correction slip: INV-704 is linked to SO-2606, not SO-2604.")
    assert slip[0] is True and slip[1] == 0.9 and slip[3] == "Correction slip"
    head = detect_correction("This circular supersedes the earlier rate table.")
    assert head[0] is True and head[1] == 0.9 and head[3] == "Supersedes"
    # A folder named "corrections" must not turn every file inside it into a correction.
    folder = detect_correction(
        "Ordinary ledger rows.", title="Ledger", metadata={"source": r"D:\corrections\ledger.pdf"}
    )
    assert folder[0] is False
    assert detect_correction("Aadhaar update: change your address online.")[0] is False
    assert detect_correction("Please update the mobile number in the app.")[0] is False
    assert detect_correction("Erratum to the notification", title="Erratum")[0] is True


def test_expand_query_tokens_acronyms_and_plurals():
    weights = dict(expand_query_tokens(["nsc", "rates", "mis"]))
    assert weights["nsc"] == 1.0
    assert weights["national"] == pytest.approx(0.75)
    assert weights["savings"] == pytest.approx(0.75)
    assert weights["certificate"] == pytest.approx(0.75)
    assert weights["rates"] == 1.0
    assert weights["rate"] == pytest.approx(0.30)
    assert weights["monthly"] == pytest.approx(0.75)
    assert weights["income"] == pytest.approx(0.75)
    assert weights["scheme"] == pytest.approx(0.75)
    assert CORRECTION_BOOST == pytest.approx(0.18)


def test_find_highlight_spans_word_boundaries_and_indic():
    text = "PF money and PFRDA; पीएफ का पैसा and pf again"
    spans = find_highlight_spans(text, ["PF", "पीएफ"])
    matched = [span["text"] for span in spans]
    assert matched == ["PF", "पीएफ", "pf"]
    for span in spans:
        assert text[span["start"] : span["end"]] == span["text"]
    assert find_highlight_spans("", ["pf"]) == ()
    assert find_highlight_spans("some text", []) == ()
    assert find_highlight_spans("some text", ["x"]) == ()


# ---------------------------------------------------------------------------
# Extractive answer composition (no embedder needed)
# ---------------------------------------------------------------------------
def test_compose_answer_lead_highlight_citation_and_points():
    text = (
        "A Time Deposit account can be opened at any post office with a completed form. "
        "Deposits can be made by cash or cheque, and the passbook is issued at the post office."
    )
    result = _result(
        text,
        doc_id="savings.md",
        title="Savings Schemes",
        citation="Savings Schemes",
        source="C:/docs/savings.md",
        source_link="file:///C:/docs/savings.md",
    )
    answer = compose_answer("How can I open a time deposit account?", [result])
    assert answer.mode in {"general", "steps"}
    assert answer.primary_source is not None
    assert answer.primary_source.index == 1
    assert answer.primary_source.citation == "Savings Schemes"
    assert answer.primary_source.source_link == "file:///C:/docs/savings.md"
    assert answer.summary.startswith("A Time Deposit account can be opened")
    assert answer.summary.endswith("[1]")
    assert answer.summary_segments[0].highlight is True
    assert answer.summary_segments[0].text == "A Time Deposit account can be opened at any post office with a completed form."
    assert answer.highlights[0].primary is True
    assert answer.highlights[0].text == answer.summary_segments[0].text
    assert answer.highlights[0].source_index == 1
    assert answer.sources[0].doc_id == "savings.md"
    assert answer.sources[0].index == 1
    assert answer.table is None


def test_compose_answer_steps_for_howto_query():
    text = (
        "Members can withdraw PF after leaving a job. "
        "Log in to the EPFO member portal to withdraw your PF money. "
        "Submit the PF withdrawal form online to withdraw your money. "
        "The employer must verify the PF claim before you withdraw the money."
    )
    result = _result(text, doc_id="pf.md", title="PF Withdrawal Rules")
    answer = compose_answer("How can I withdraw my PF money?", [result])
    assert answer.mode == "steps"
    assert len(answer.steps) >= 2
    step_texts = [step.text for step in answer.steps]
    assert any("The employer must verify" in t for t in step_texts)
    assert any(("Members can withdraw" in t) or ("Log in" in t) or ("Submit the PF withdrawal" in t) for t in step_texts)
    assert all(step.source_index == 1 for step in answer.steps)
    assert all(step.citation == "PF Withdrawal Rules" for step in answer.steps)
    # Steps are presented in document order.
    positions = [text.index(step.text) for step in answer.steps]
    assert positions == sorted(positions)


def test_compose_answer_table_excerpt_and_highlighted_rows():
    headers = ["Scheme", "Interest rate"]
    rows = [
        ["Sukanya Samriddhi Yojana", "8.2% per year"],
        ["Kisan Vikas Patra", "7.5% per year"],
        ["Monthly Income Scheme", "7.4% per year"],
    ]
    table = {"headers": headers, "rows": rows, "caption": "Rates"}
    text = "| Scheme | Interest rate |\n| --- | --- |\n" + "\n".join(
        f"| {a} | {b} |" for a, b in rows
    )
    result = _result(
        text,
        doc_id="rates.pdf",
        title="Rates",
        citation="Rates · p. 1 · table",
        kind="table",
        table=table,
        page_start=1,
        section="Rates",
        source="C:/docs/rates.pdf",
        source_link="file:///C:/docs/rates.pdf#page=1",
    )
    answer = compose_answer("What is the interest rate of Kisan Vikas Patra?", [result])
    assert answer.mode == "table"
    assert "7.5%" in answer.summary
    assert answer.table is not None
    assert answer.table.headers == ("Scheme", "Interest rate")
    assert answer.table.highlighted_rows == (1,)
    assert answer.table.source_index == 1
    assert answer.table.page_start == 1
    assert answer.table.is_correction is False
    assert answer.table.source_link == "file:///C:/docs/rates.pdf#page=1"
    assert answer.highlights[0].kind == "table_row"
    assert "7.5%" in answer.highlights[0].text
    assert answer.primary_source.page_start == 1
    assert answer.primary_source.kind == "table"


def test_compose_answer_correction_supersedes_old_table():
    old_table = {
        "headers": ["Scheme", "Interest rate"],
        "rows": [["1-Year Time Deposit", "6.9% per year"], ["5-Year Time Deposit", "7.5% per year"]],
    }
    new_table = {
        "headers": ["Scheme", "Interest rate"],
        "rows": [["1-Year Time Deposit", "7.1% per year"], ["5-Year Time Deposit", "7.5% per year"]],
    }
    old = _result(
        "| Scheme | Interest rate |\n| --- | --- |\n| 1-Year Time Deposit | 6.9% per year |",
        rank=2,
        score=0.88,
        doc_id="savings.md",
        title="Post Office Small Savings Schemes: Interest Rates and Tenures",
        citation="Post Office Small Savings Schemes: Interest Rates and Tenures · table",
        kind="table",
        table=old_table,
    )
    new = _result(
        "| Scheme | Interest rate |\n| --- | --- |\n| 1-Year Time Deposit | 7.1% per year |",
        rank=1,
        score=0.91,
        doc_id="corrigendum.md",
        title="Corrigendum: Post Office Small Savings Schemes Interest Rates",
        citation="Corrigendum: Post Office Small Savings Schemes Interest Rates · table: Corrected Rate",
        kind="table",
        table=new_table,
        is_correction=True,
        correction_boost=0.02,
        correction_label="Corrigendum",
    )
    answer = compose_answer("1 year time deposit interest rate", [new, old])
    assert "7.1%" in answer.summary
    assert "6.9%" not in answer.summary
    assert answer.primary_source is not None
    assert answer.primary_source.is_correction is True
    assert answer.primary_source.doc_id == "corrigendum.md"
    assert answer.table is not None and answer.table.is_correction is True
    assert answer.table.highlighted_rows == (0,)
    assert all(source.doc_id != "savings.md" for source in answer.sources)


def test_compose_answer_empty_and_unrelated_cross_doc_points():
    empty = compose_answer("anything", [])
    assert empty.mode == "none"
    assert empty.summary == ""
    assert empty.primary_source is None
    assert empty.sources == ()

    lead = _result(
        "The PPF interest rate is 7.1% per year and the tenure is 15 years.",
        rank=1,
        score=0.92,
        doc_id="ppf.md",
        title="PPF Rules",
    )
    other = _result(
        "Kisan Vikas Patra matures after 115 months from the date of deposit.",
        rank=2,
        score=0.90,
        doc_id="kvp.md",
        title="KVP Rules",
    )
    answer = compose_answer("PPF interest rate", [lead, other])
    assert "7.1%" in answer.summary
    assert all("Kisan Vikas Patra" not in point.text for point in answer.key_points)
    assert all(source.doc_id == "ppf.md" for source in answer.sources)


def test_compose_answer_summary_mode():
    results = [
        _result(
            "Synthetic benchmark corpus for Lipi Data. Fictional company and records. Data period: January–March 2026.",
            rank=1,
            score=0.86,
            doc_id="ledger.pdf",
            title="Operations Files",
            citation="Operations Files · p. 1",
            page_start=1,
            section="Cover",
        ),
        _result(
            "Currency: INR. Amounts are net of tax unless the row says otherwise.",
            rank=2,
            score=0.80,
            doc_id="ledger.pdf",
            title="Operations Files",
            citation="Operations Files · p. 1 · FILE A",
            page_start=1,
            section="FILE A — SALES REGISTER",
        ),
        _result(
            "Accounts note: No receipt is listed for INV-707 or INV-708 in this file.",
            rank=3,
            score=0.78,
            doc_id="ledger.pdf",
            title="Operations Files",
            citation="Operations Files · p. 1 · FILE B",
            page_start=1,
            section="FILE B — RECEIPTS",
        ),
        _result(
            "Stockkeeper note: the closing stock figures were physically counted.",
            rank=4,
            score=0.76,
            doc_id="ledger.pdf",
            title="Operations Files",
            citation="Operations Files · p. 3 · FILE E",
            page_start=3,
            section="FILE E — INVENTORY",
        ),
    ]
    answer = compose_answer("summary", results)
    assert answer.mode == "summary"
    assert answer.summary.startswith("Synthetic benchmark corpus for Lipi Data.")
    assert answer.summary.endswith("[1]")
    assert answer.direct_answer == ""
    assert answer.sections == (
        "Cover",
        "FILE A — SALES REGISTER",
        "FILE B — RECEIPTS",
        "FILE E — INVENTORY",
    )
    assert len(answer.key_points) >= 2
    assert all(point.source_index >= 1 and point.citation for point in answer.key_points)
    assert answer.highlights[0].primary is True
    assert answer.table is None

    about = compose_answer("What is this document about?", results)
    assert about.mode == "summary"
    assert about.summary.startswith("Synthetic benchmark corpus for Lipi Data.")


def test_compose_answer_aggregate_and_count():
    headers = ["Order", "Customer", "Net amount"]
    rows = [["SO-1", "Aarav Stores", "₹48,000"], ["SO-2", "Meera Traders", "₹32,000"]]
    table = {"headers": headers, "rows": rows, "caption": "FILE A — SALES REGISTER"}
    stats = {
        "caption": "FILE A — SALES REGISTER",
        "headers": headers,
        "row_count": 2,
        "columns": {
            "Net amount": {
                "sum": 80000.0,
                "count": 2,
                "min": 32000.0,
                "max": 48000.0,
                "currency": True,
            }
        },
    }
    text = "| Order | Customer | Net amount |\n| --- | --- | --- |\n| SO-1 | Aarav Stores | ₹48,000 |\n| SO-2 | Meera Traders | ₹32,000 |"
    result = _result(
        text,
        doc_id="ledger.pdf",
        title="Operations Files",
        citation="Operations Files · p. 1 · table: FILE A — SALES REGISTER",
        kind="table",
        table=table,
        table_stats=stats,
        page_start=1,
        section="FILE A — SALES REGISTER",
    )
    total = compose_answer("What is the total of net amounts?", [result])
    assert total.mode == "aggregate"
    assert total.direct_answer == "₹80,000"
    assert "Total Net amount" in total.summary
    assert "₹80,000" in total.summary
    assert "2 row(s)" in total.summary
    assert total.primary_source is not None and total.primary_source.doc_id == "ledger.pdf"
    assert total.table is not None
    assert total.table.highlighted_rows == (0, 1)
    assert total.highlights[0].primary is True

    count = compose_answer("How many orders are there?", [result])
    assert count.mode == "count"
    assert count.direct_answer == "2"
    assert "2 row(s)" in count.summary
    assert count.table is not None and count.table.highlighted_rows == (0, 1)

    # Without table_stats the composer falls back to normal extractive answers.
    plain = _result(text, doc_id="ledger.pdf", title="Operations Files", kind="table", table=table)
    fallback = compose_answer("What is the total of net amounts?", [plain])
    assert fallback.mode != "aggregate"


def test_compose_answer_direct_answers():
    # Table row -> exact cell value for the asked column.
    headers = ["Order", "Customer", "Net amount"]
    rows = [["SO-2606", "Dev Supplies", "₹44,000"]]
    table = {"headers": headers, "rows": rows, "caption": "FILE A — SALES REGISTER"}
    row_text = "SO-2606 — Customer: Dev Supplies; Net amount: ₹44,000"
    row_result = _result(
        "| Order | Customer | Net amount |\n| --- | --- | --- |\n| SO-2606 | Dev Supplies | ₹44,000 |",
        doc_id="ledger.pdf",
        title="Operations Files",
        kind="table",
        table=table,
    )
    who = compose_answer("Who is the customer for SO-2606?", [row_result])
    assert who.direct_answer == "Dev Supplies"
    assert who.mode == "table"
    amount = compose_answer("What is the net amount for order SO-2606?", [row_result])
    assert amount.direct_answer == "₹44,000"

    # Sentence -> corrected value.
    correction = _result(
        "The interest rate for the 1-Year Time Deposit is corrected from 6.9% per year to 7.1% per year with effect from 1 October 2026.",
        doc_id="corr.md",
        title="Corrigendum: Rates",
        is_correction=True,
    )
    corr = compose_answer("What is the corrected interest rate for the 1-Year Time Deposit?", [correction])
    assert corr.direct_answer == "7.1% per year"

    # Sentence -> duration.
    pf = _result(
        "Normally the money is credited to the member's bank account within 7 to 10 working days after the claim is approved.",
        doc_id="pf.md",
        title="PF Rules",
    )
    when = compose_answer("PF ka paisa kab milega?", [pf])
    assert when.direct_answer.startswith("within 7 to 10 working days")

    # Yes/no with negation in the supporting sentence.
    note = _result(
        "Sales desk note: SO-2610 was delivered in full. No cancellation recorded.",
        doc_id="notes.md",
        title="Sales Notes",
    )
    cancelled = compose_answer("Is SO-2610 cancelled?", [note])
    assert cancelled.direct_answer == "No"

    # "Which invoices ..." -> IDs of the right entity type.
    accounts = _result(
        "Accounts note: Receipt RC-804 is a partial payment. No receipt is listed for INV-707 or INV-708 in this file.",
        doc_id="accounts.md",
        title="Accounts Note",
    )
    invoices = compose_answer("Which invoices have no receipt?", [accounts])
    assert invoices.direct_answer == "INV-707 or INV-708"


# ---------------------------------------------------------------------------
# End-to-end answers with the real local model
# ---------------------------------------------------------------------------
def test_real_correction_query_ranks_corrigendum_first_and_answers_7_1(retriever):
    query = "1 saal ki time deposit par kitna interest rate milta hai?"
    response = retriever.search(query, top_k=3)
    top = response.results[0]
    assert top.doc_id == "savings-schemes-corrigendum.md"
    assert top.is_correction is True
    assert top.correction_boost > 0.0
    assert top.correction_label == "Corrigendum"
    assert top.citation.startswith("Corrigendum: Post Office Small Savings Schemes Interest Rates")

    answer = response.answer
    assert answer is not None
    assert answer.mode == "table"
    assert answer.primary_source is not None
    assert answer.primary_source.is_correction is True
    assert answer.primary_source.doc_id == "savings-schemes-corrigendum.md"
    assert "7.1%" in answer.summary
    assert answer.direct_answer == "7.1% per year"
    assert all(
        source.doc_id != "savings-schemes.md" for source in answer.sources
    ), "the superseded rate table must not be cited"
    assert answer.table is not None
    assert answer.table.is_correction is True
    assert 0 in answer.table.highlighted_rows
    assert answer.table.rows[answer.table.highlighted_rows[0]][0] == "1-Year Time Deposit"
    assert answer.sources[0].is_correction is True
    assert answer.highlights[0].primary is True
    assert "7.1%" in answer.highlights[0].text


def test_real_unrelated_query_does_not_boost_corrigendum(retriever):
    response = retriever.search("PPF ka interest rate kya hai?", top_k=5)
    top = response.results[0]
    assert top.doc_id == "post-office-savings-schemes.pdf"
    assert top.page_start == 1
    assert top.kind == "table"
    assert "p. 1" in top.citation
    assert top.source_link.startswith("file:///") and top.source_link.endswith("#page=1")
    assert all(
        result.correction_boost == 0.0
        for result in response.results
        if result.is_correction
    )

    answer = response.answer
    assert answer is not None
    assert answer.mode == "table"
    assert "Public Provident Fund" in answer.summary
    assert "7.1%" in answer.summary
    assert answer.table is not None
    assert answer.table.highlighted_rows == (3,)
    assert answer.table.page_start == 1
    assert answer.primary_source is not None
    assert answer.primary_source.page_start == 1
    assert answer.primary_source.source_link.endswith("#page=1")


def test_real_pdf_table_answer_has_page_citation_and_highlight(retriever):
    response = retriever.search("Sukanya Samriddhi Yojana interest rate kya hai?", top_k=3)
    top = response.results[0]
    assert top.doc_id == "post-office-savings-schemes.pdf"
    assert top.page_start == 1
    assert top.kind == "table"
    assert "p. 1" in top.citation and "table" in top.citation
    assert top.source_link.endswith("#page=1")
    assert top.table is not None and top.table["headers"][0] == "Scheme"

    answer = response.answer
    assert answer is not None
    assert answer.mode == "table"
    assert "8.2%" in answer.summary
    assert answer.table is not None
    assert answer.table.highlighted_rows == (0,)
    assert answer.table.rows[0][0] == "Sukanya Samriddhi Yojana (SSY)"
    assert answer.table.page_start == 1
    assert answer.table.source_link.endswith("#page=1")
    assert answer.primary_source is not None
    assert answer.primary_source.page_start == 1
    assert answer.highlights[0].primary is True
    assert answer.highlights[0].text == answer.summary_segments[0].text
    assert answer.summary_segments[0].highlight is True


def test_real_steps_answer_for_howto_query(retriever):
    query = "EPFO se PF withdrawal kaise kare, document kya chahiye?"
    response = retriever.search(query, top_k=3)
    answer = response.answer
    assert answer is not None
    assert answer.mode == "steps"
    assert len(answer.steps) >= 2
    assert answer.primary_source is not None
    assert answer.primary_source.doc_id == "epfo-pf-withdrawal.md"
    for step in answer.steps:
        assert step.source_index >= 1
        assert step.citation
        assert step.doc_id == "epfo-pf-withdrawal.md"
    assert any("EPFO" in step.text for step in answer.steps)
    assert answer.summary.endswith("[1]")
    assert answer.highlights[0].primary is True


def test_real_nsc_query_answers_nsc_sentence(retriever):
    response = retriever.search("NSC premature closure", top_k=3)
    answer = response.answer
    assert answer is not None
    assert "National Savings Certificate" in answer.summary
    assert "Sukanya" not in answer.summary
    assert answer.primary_source is not None
    assert answer.primary_source.doc_id == "savings-schemes.md"
    assert all("Sukanya" not in point.text for point in answer.key_points)


def test_real_hindi_query_answer_and_highlights(retriever):
    response = retriever.search("मेरा पीएफ का पैसा कब मिलेगा?", top_k=3)
    answer = response.answer
    assert answer is not None
    assert answer.primary_source is not None
    assert answer.primary_source.doc_id == "epfo-pf-withdrawal.md"
    assert answer.summary.endswith("[1]")
    assert answer.highlights[0].primary is True
    assert answer.summary_segments[0].highlight is True
    # The romanized lexical bridge also highlights the matched English terms
    # (e.g. "PF", "money") in the retrieved chunk.
    spans = response.results[0].highlights
    assert spans
    for span in spans:
        assert response.results[0].text[span["start"] : span["end"]] == span["text"]


def test_real_native_query_lexical_bridge_and_weight_override(retriever):
    query = "किसान विकास पत्र कितने समय में दोगुना होता है?"
    response = retriever.search(query, top_k=3)
    top = response.results[0]
    assert top.doc_id == "post-office-savings-schemes.pdf"
    assert top.lexical_score > 0.5
    # Native-script queries with strong romanized anchors use lexical weight 0.25.
    assert top.score == pytest.approx(
        0.75 * top.dense_score + 0.25 * top.lexical_score, abs=1e-4
    )
    # An explicit lexical_weight=0.0 must stay dense-only (no hidden lexical boost).
    dense_only = retriever.search(query, top_k=3, lexical_weight=0.0)
    for result in dense_only.results:
        assert result.score == pytest.approx(result.dense_score, abs=1e-5)
    # The previously missed PMAY query now ranks the expected document first.
    pmay = retriever.search("पीएम आवास योजना में किस्त कब मिलती है?", top_k=3)
    assert pmay.results[0].doc_id == "pmay-housing.md"


def test_real_include_answer_false_and_result_highlights(retriever):
    query = "What documents are needed for a fresh passport?"
    response = retriever.search(query, top_k=3, include_answer=False)
    assert response.answer is None
    top = response.results[0]
    assert top.doc_id == "passport.md"
    assert top.highlights, "expected exact-term highlight spans"
    for span in top.highlights:
        assert top.text[span["start"] : span["end"]] == span["text"]
    assert top.source_link.startswith("file:///")
    assert "#page=" not in top.source_link
    assert top.citation.startswith("Passport Application, Documents and Police Verification")
    assert top.is_correction is False

    with_answer = retriever.search(query, top_k=3)
    assert with_answer.answer is not None
    payload = json.loads(json.dumps(with_answer.to_dict(), ensure_ascii=False))
    assert payload["answer"]["summary"] == with_answer.answer.summary
    assert payload["answer"]["primary_source"]["doc_id"] == "passport.md"
    assert payload["answer"]["highlights"][0]["primary"] is True
    assert payload["results"][0]["highlights"]
