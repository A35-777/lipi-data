"""Regression tests for anchored spans, structured calculations and abstention."""

import json
import numpy as np
import pytest
from lipi_data import Retriever, plan_query, __version__
from lipi_data.ingest import _clean, _clean_table
from lipi_data.ranking import detect_correction


class EqualScores:
    name = "constant"
    dimension = 2

    def embed_passages(self, items):
        return np.ones((len(items), 2), dtype=np.float32)

    embed_queries = embed_passages


@pytest.fixture()
def r():
    return Retriever(embedder=EqualScores())


@pytest.fixture()
def ledger(r):
    r.add_records(
        [
            {
                "Ref": ref,
                "Date": date,
                "City": city,
                "Qty": n,
                "Net amount": amount,
                "Status": status,
            }
            for ref, date, city, n, amount, status in [
                ("AB-201", "2025-01-02", "Pune", 3, "₹1,200", "Paid"),
                ("AB-202", "2025-01-12", "Pune", 4, "₹600", "Open"),
                ("AB-203", "2026-01-10", "Delhi", 5, "N/A", "Paid"),
                ("AB-204", "2025-02-12", "Kochi", 8, "₹200", "Paid"),
            ]
        ],
        "ledger",
    )
    return r


@pytest.mark.parametrize(
    "text",
    [
        "Subject to amendments",
        "Rules are subject to amendments from time to time.",
        "The amendments were discussed last year.",
        "History of amendments",
        "Error correction techniques",
        "The prior notice was superseded.",
        "Policy may be revised.",
        "The 2017 amendment was withdrawn.",
    ],
)
def test_not_notice(text):
    assert not detect_correction(text, title=text)[0]


@pytest.mark.parametrize(
    "text",
    [
        "Revised policy",
        "Amendment to the bus rules",
        "This notice replaces the previous policy.",
        "Corrigendum: Tariffs",
        "Correction slip: Record replaced.",
    ],
)
def test_is_notice(text):
    assert detect_correction(text)[0]


@pytest.mark.parametrize(
    "q,expected",
    [
        ("AB-201 का नेट अमाउंट कितना है?", "₹1,200"),
        ("AB-201 ka net amount kitna hai", "₹1,200"),
        ("AB-201 নেট টাকা কত", "₹1,200"),
        ("AB-201 நிகர தொகை என்ன", "₹1,200"),
        ("AB-201 నికర రాశి ఎంత", "₹1,200"),
        ("AB-201 ची नेट रक्कम किती", "₹1,200"),
        ("AB-201 ચોખ્ખી રકમ કેટલી", "₹1,200"),
        ("AB-201 ನಿವ್ವಳ ಮೊತ್ತ ಎಷ್ಟು", "₹1,200"),
        ("AB-201 അറ്റ തുക എത്ര", "₹1,200"),
        ("AB-202 quantity", "4"),
        ("sum of net amounts", "₹2,000"),
        ("how many records", "4"),
        ("sum of net amounts where city = Pune and qty > 3", "₹600"),
        ("sum of qty excluding Pune", "13"),
        ("average qty", "5"),
        ("maximum qty", "8"),
        ("minimum qty", "3"),
        ("sum qty in 2025", "15"),
        ("difference in net amount between AB-201 and AB-202", "₹600"),
        ("percentage change in net amount from AB-201 to AB-202", "-50%"),
        ("ratio of net amount AB-201 to AB-202", "2"),
        ("days between AB-201 and AB-202 date", "10 days"),
        ("sum qty by city", "Delhi = 5, Kochi = 8, Pune = 7"),
        ("top 2 by qty", "AB-204 = 8, AB-203 = 5"),
    ],
)
def test_typed(ledger, q, expected):
    a = ledger.ask(q)
    assert a.direct_answer == expected, (a.status, a.summary)
    assert a.verified and a.verification["evidence"]
    assert a.sources and a.table.highlighted_rows
    json.dumps(a.to_dict())


def test_missing(ledger):
    a = ledger.ask("sum of net amounts")
    assert (
        a.status == "partial_data"
        and a.calculation["excluded"] == 1
        and a.calculation["included"] == 3
    )
    assert a.calculation["missing"][0]["raw"] == "N/A"
    assert "3 of 4" in a.summary
    assert ledger.ask("AB-203 amount").status == "partial_data"


@pytest.mark.parametrize("q", ["     ", "...", "?!!", "—"])
def test_invalid(ledger, q):
    assert ledger.ask(q).status == "invalid_query"


@pytest.mark.parametrize("q", ["AB-2010 amount", "AB-9999 date", "ZXQ-88421 status"])
def test_id(ledger, q):
    assert ledger.ask(q).status == "entity_not_found"


@pytest.mark.parametrize(
    "q",
    [
        "who won the cricket cup",
        "Which planet has rings?",
        "sum qty where planet = Earth",
        "sum qty in Chennai",
        "sum qty before 2025",
        "median qty",
        "AB-201 net amount USD",
        "sum qty where city = Delhi and bad = 22",
    ],
)
def test_negative(ledger, q):
    a = ledger.ask(q)
    assert not a.direct_answer and not a.verified


def test_headers(r):
    r.add_records(
        [
            {
                "Invoice": "INV-234",
                "Invoice date": "02/06/2021",
                "Invoice total*": "₹78,777",
                "Number": 12,
            }
        ],
        "x",
    )
    assert r.ask("INV-234 ka invoice total kitna hai").direct_answer == "₹78,777"
    assert r.ask("INV-234 invoice date").direct_answer == "02/06/2021"


def test_inventory(r):
    r.add_records(
        [
            {
                "Item": "Paper rolls",
                "Opening stock (1 Jan)": 300,
                "Closing stock (31 Mar)": 365,
            }
        ],
        "x",
    )
    assert r.ask("पेपर रोल्स का क्लोजिंग स्टॉक कितना है?").direct_answer == "365"
    assert r.ask("Paper rolls opening stock").direct_answer == "300"


def test_version(r):
    r.add_records([{"ID": "PT-42", "Price": "₹35"}], "old")
    r.add_records([{"ID": "PT-42", "Price": "₹41"}], "new")
    a = r.ask("PT-42 price")
    assert a.status == "conflicting_evidence" and len(a.sources) == 2
    r.add_records(
        [{"ID": "PT-42", "Price": "₹41"}], "new", metadata={"supersedes": ["old"]}
    )
    assert r.ask("PT-42 price").direct_answer == "₹41"
    assert r.ask("PT-42 price", document_ids=["old"]).direct_answer == "₹35"


def test_multidoc(r):
    for k, v in enumerate([50, 75]):
        r.add_records([{"Key": "RT-" + str(k + 1), "Price": v}], "book" + str(k))
    a = r.ask("difference in price between RT-1 and RT-2")
    assert a.direct_answer == "25" and len(a.sources) == 2
    assert r.ask("sum price across all records").direct_answer == "125"


def test_missing_invalid_and_currency(r):
    r.add_records(
        [
            {"Ref": i, "Amount": v}
            for i, v in enumerate(
                [
                    "₹1,12,000",
                    "₹3,500",
                    "N/A",
                    "",
                    "invalid",
                    "-",
                    "12/10/21",
                    "3,12",
                    "12xyz",
                ]
            )
        ],
        "ledger",
    )
    a = r.ask("sum amount")
    assert a.direct_answer == "₹1,15,500" and a.calculation["excluded"] == 7
    r.add_records([{"Amount": "₹2"}, {"Amount": "$5"}], "ledger")
    assert r.ask("sum amount").status == "conflicting_evidence"


def test_conversation(ledger):
    s = ledger.session()
    assert s.ask("AB-201 net amount").direct_answer == "₹1,200"
    assert s.ask("And AB-202?").direct_answer == "₹600"
    assert s.ask("How much higher is that?").direct_answer == "₹600"
    assert "difference" in s.ask("Explain that calculation").summary
    assert s.ask("isko hindi mein batao").localization == "label_only:hi"
    assert s.ask("AB-204 qty").direct_answer == "8"
    s.clear()
    assert not s.history


def test_requirements(r):
    r.add_text(
        "2.2 Registration for Post Graduate Level Courses: Students with a CPI of 8.3 or above may be permitted to register. 2.1 Registration of courses for AUDIT is permitted from sixth semester onwards under the following conditions: a) A student can take maximum three courses under audit. 4.7 Internships: Pass Rural Internship of 6 credits and Research Internship of 4 credits. The total minimum credits for the degree with Honors program is 179. Honors students must reach a minimum CPI of 7.1."
    )
    for q, v in [
        ("CPI for PG courses?", "8.3"),
        ("मेरा BTech ICT CPI எவ்வளவு for PG courses?", "8.3"),
        (
            "audit course kab se aur kitne course?",
            "sixth semester onwards, maximum three courses",
        ),
        ("Rural Internship எத்தனை credit?", "6"),
        ("Research Internship kitne credits?", "4"),
        ("Honors total credits chahiye", "179"),
    ]:
        a = r.ask(q)
        assert a.direct_answer == v, (q, a.summary)
        assert a.primary_source and a.highlights[0].text in r._records[0]["text"]


def test_glyph_caption_and_repeated_headers(r):
    assert _clean("a (cid:127) b") == "a b"
    assert _clean_table([["a", "b"], ["a", "b"], ["x", "1"]]).rows == [["x", "1"]]
    r.add_text(
        "# West Division\n\nA short subtitle\n\nMonthly costs include rent, fuel and equipment for the workshop."
    )
    assert r.ask("summary").summary.startswith("West Division")


@pytest.mark.parametrize("fmt", ["csv", "tsv", "json", "xlsx", "docx", "html"])
def test_files(r, tmp_path, fmt):
    f = tmp_path / ("data." + fmt)
    if fmt == "xlsx":
        from openpyxl import Workbook

        b = Workbook()
        b.active.append(["Ref", "Price"])
        b.active.append(["R-12", 41])
        b.save(f)
    elif fmt == "docx":
        from docx import Document

        d = Document()
        t = d.add_table(2, 2)
        for i, s in enumerate(["Ref", "Price", "R-12", "41"]):
            t.cell(i // 2, i % 2).text = s
        d.save(f)
    elif fmt == "json":
        f.write_text('[{"Ref":"R-12","Price":41}]')
    elif fmt == "html":
        f.write_text(
            "<script>unsafe</script><table><tr><th>Ref</th><th>Price</th></tr><tr><td>R-12</td><td>41</td></tr></table>"
        )
    else:
        f.write_text("Ref,Price\nR-12,41".replace(",", "\t" if fmt == "tsv" else ","))
    r.add_file(f)
    assert r.ask("R-12 price").direct_answer == "41"
    assert "unsafe" not in r._records[0]["text"]


def test_legacy_index():
    from pathlib import Path

    r = Retriever.load(Path(__file__).parents[1] / "examples" / "index")
    assert len(r) == 54 and r.stats()["dimension"] == 384
    assert __version__ == "4.5.0"


def test_empty_matches_do_not_compete(r):
    for i in (1, 2):
        r.add_records([{"Year": 2020 + i, "Qty": i, "State": "Goa"}], "s" + str(i))
    assert r.ask("sum qty where state = Goa and year = 2021").direct_answer == "1"
    assert not r.ask("sum qty where state = Goa and year = 2024").direct_answer


def test_ambiguous_pair_never_raises(r):
    r.add_records(
        [
            {"Code": "L-15", "Net amount": 3, "Gross amount": 5},
            {"Code": "L-22", "Net amount": 2, "Gross amount": 9},
        ],
        "a",
    )
    assert (
        r.ask("difference in amount between L-15 and L-22").status
        == "ambiguous_question"
    )


def test_wrapped_caption(monkeypatch):
    from lipi_data import ingest
    from types import SimpleNamespace

    table = ingest.TableData(["Ref", "Price"], [["T-12", "₹4"]])
    monkeypatch.setattr(
        ingest, "_find_pdf_tables", lambda page: [((0, 60, 250, 100), table)]
    )
    monkeypatch.setattr(
        ingest,
        "_crop_text_lines",
        lambda page, top, bottom: [
            dict(text=t, top=i * 10, bottom=i * 10 + 9, bold=True, size=11)
            for i, t in enumerate(["Invoice report (format", "DD/MM/YYYY)"])
        ],
    )
    blocks, _ = ingest._extract_pdf_page(
        SimpleNamespace(height=100, width=250, chars=[]), 1, ""
    )
    assert blocks[0].table.caption == "Invoice report (format DD/MM/YYYY)"


def test_reference_correction_and_balance(r):
    r.add_text(
        "Correction slip: HX-521 is linked to RT-931, not RT-921. HX-521 balance = ₹7,100; HX-520 balance = ₹5,000."
    )
    assert r.ask("HX-521 kis order se linked hai?").direct_answer == "RT-931"
    assert r.ask("How much is outstanding on HX-521?").direct_answer == "₹7,100"


def test_grade_attribute(r):
    r.add_text(
        "The minimum number of grade points required for graduation is 410.\n\n|Letter grade|Corresponding points|\n|---|---|\n|AB|8|\n|BB|7|"
    )
    assert r.ask("What grade points correspond to AB grade?").direct_answer == "8"


def test_eight_of_nine_and_partial_trace(r):
    r.add_records(
        [
            {"Expense": i, "Amount": v}
            for i, v in enumerate(["₹15,000"] * 7 + ["₹10,500", "N/A"])
        ],
        "office",
    )
    a = r.ask("sum amount")
    assert a.direct_answer == "₹1,15,500" and a.status == "partial_data"
    assert "8 of 9" in a.summary and a.calculation["excluded"] == 1
    assert len(a.verification["evidence"]) == 9


def test_new_desktop_controls(tmp_path, monkeypatch):
    from lipi_data import desktop

    folder = tmp_path / "data"
    folder.mkdir()
    for i in [1, 2]:
        (folder / f"{i}.csv").write_text(f"Ref,Price\nPX-501,{11 * i}\n")
    monkeypatch.setattr(desktop, "bundled_docs_dir", lambda: None)
    monkeypatch.setattr(desktop, "build_embedder", EqualScores)
    b = desktop.DesktopBackend(home=tmp_path / "home")
    assert b.index_folder(folder)["ok"]
    assert (
        b.search("PX-501 price")["response"]["answer"]["status"]
        == "conflicting_evidence"
    )
    data = b.search("PX-501 price", 3, "hi", "1.csv", True)["response"]["answer"]
    assert data["localization"] == "label_only:hi" and data["direct_answer"] == "11"
    assert b.clear_context()
    assert b.remove("1.csv")["state"]["documents"] == 1
    assert (folder / "1.csv").exists()
    assert b.search("PX-501 price")["response"]["answer"]["direct_answer"] == "22"


def test_no_network_and_updates(tmp_path, monkeypatch):
    from socket import socket

    def blocked(*args):
        raise AssertionError("unexpected network operation")

    monkeypatch.setattr(socket, "connect", blocked)
    r = Retriever(embedder=EqualScores())
    for v in ["£32", "£10"]:
        r.add_records([{"Job": "GH-90", "Cost": v}], "work")
    r.save(tmp_path)
    loaded = Retriever.load(tmp_path, embedder=EqualScores())
    assert [a.direct_answer for a in loaded.ask_many(["GH-90 cost", "sum cost"])] == [
        "£10",
        "£10",
    ]
    loaded.close()
    assert loaded.is_empty


def test_plan():
    p = plan_query("AA-400 का नेट अमाउंट कितना है?")
    assert (
        p.intent == "lookup"
        and p.attribute == "net amount"
        and p.entities == ("AA-400",)
    )


def test_unavailable_localization(r):
    r.add_text(
        "Employees should submit travel requests to the travel office at the terminal."
    )
    assert (
        r.ask("Travel requests", answer_language="fr").localization
        == "localization_unavailable"
    )
