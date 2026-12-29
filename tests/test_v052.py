"""Independent schema and layout fixtures for 0.5.2."""

import json

import openpyxl
from test_v05 import r as r


def test_single_object(r, tmp_path):
    src = tmp_path / "archive.json"
    src.write_text(
        json.dumps(
            {
                "alias": "Anvil",
                "id": 244,
                "site": {"id": 414, "postal_code": "42C", "stamp": "17:39"},
                "tags": ["x", "y"],
            }
        )
    )
    r.add_file(src)
    for key, v in [
        ("site.id", "414"),
        ("site.postal_code", "42C"),
        ("site.stamp", "17:39"),
    ]:
        a = r.ask("Read " + key + " for Anvil")
        assert a.direct_answer == v and not a.verified
    assert r.ask("Anvil id").direct_answer == "244"
    assert not r.ask("What is the site.id for Marble?").direct_answer


def test_no_cross_object_guess(r, tmp_path):
    for label in ("Harbour", "Forest"):
        x = tmp_path / (label + ".json")
        x.write_text(json.dumps({"record": label, "storage": {"serial": label[0]}}))
        r.add_file(x)
    assert not r.ask("Which storage.serial is on file?").direct_answer
    assert r.ask("Find storage.serial for Forest").direct_answer == "F"


def test_reordered_independent_agreement(r):
    r.add_records([{"Asset": "EQ-LIME", "Speed": 23, "Wing": "East"}], "day")
    r.add_records([{"Wing": "West", "Asset": "EQ-LIME", "Speed": 23}], "night")
    a = r.ask("Speed of EQ-LIME")
    assert a.direct_answer == "23" and a.verified and len(a.sources) == 2
    assert r.ask("Wing of EQ-LIME").status == "conflicting_evidence"


def test_aggregate_projection(r):
    r.add_records(
        [
            {
                "Identifier": "AC-710",
                "Branch": "Opal",
                "Payment": "₹50.00",
                "Label": "Sale",
            },
            {
                "Identifier": "AC-711",
                "Branch": "Opal",
                "Payment": "(₹19.50)",
                "Label": "Refund",
            },
            {"Identifier": "TOTAL", "Branch": "Opal", "Payment": "₹30.50", "Label": ""},
        ],
        "cards",
    )
    a = r.ask("After the refund, what is the net payment for Opal?")
    assert a.direct_answer == "₹30.5" and a.calculation["included"] == 2
    assert a.calculation["summary_rows_excluded"]
    assert (
        r.ask("Sum payment for Opal excluding the subtotal row").direct_answer
        == "₹30.5"
    )


def test_no_row_count_as_quantity(r):
    r.add_records(
        [
            {"Token": "ZX-103", "Venue": "Canal", "Seats": 9},
            {"Token": "ZX-104", "Venue": "Canal", "Seats": 17},
        ],
        "events",
    )
    a = r.ask("How many seats at Canal?")
    assert a.status == "ambiguous_question" and not a.direct_answer
    assert r.ask("How many seats for ZX-103?").direct_answer == "9"
    assert r.ask("Count records for Canal").direct_answer == "2"


def test_literal_cell_and_formula(r, tmp_path):
    x = tmp_path / "station.xlsx"
    b = openpyxl.Workbook()
    s = b.active
    s.title = "Locks"
    s.append(["Ref", "Flow", "Flow ratio"])
    s.append(["LG-804", 0, "=B2/10"])
    b.save(x)
    r.add_file(x)
    assert r.ask("Value in B2 of Locks").direct_answer == "0"
    a = r.ask("Stored flow ratio for LG-804")
    assert not a.direct_answer and a.status == "insufficient_evidence"


def test_multicolumn_academic_layout(tmp_path):
    from reportlab.pdfgen.canvas import Canvas

    from lipi_data.ingest import extract_pdf_blocks

    doc = tmp_path / "study.pdf"
    c = Canvas(str(doc), pagesize=(600, 810))
    c.setFont("Helvetica", 10)
    for n in range(15):
        c.drawRightString(
            292, 660 - n * 14, f"Left column paragraph with independent sample {n}"
        )
        c.drawString(308, 660 - n * 14, f"Right column new subjects and controls {n}")
    c.save()
    blocks, _ = extract_pdf_blocks(doc)
    text = " ".join(b.text for b in blocks)
    assert text.index("sample 14") < text.index("Right column")

