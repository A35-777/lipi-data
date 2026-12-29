"""Generated regression fixtures, independent of benchmark documents."""

from pathlib import Path
import numpy as np
import pytest
from lipi_data import Retriever
from lipi_data.embedder import DEFAULT_MODEL
from lipi_data.formats import read
from lipi_data.ingest import extract_blocks
from lipi_data.planner import plan_query
from lipi_data.quality import problem
from lipi_data.reasoning import number, column_score
from lipi_data.cli import _build_parser


class Fake:
    dimension = 2
    name = "fixture"

    def embed_passages(self, batch):
        return np.ones((len(batch), 2))

    embed_queries = embed_passages


@pytest.fixture
def r():
    return Retriever(embedder=Fake())


def test_d01():
    assert problem(list("azbhim"), [list("abcdef")], True)
    assert column_score("x", {"x"}, plan_query("box's")) == 0


def test_d02_html(tmp_path):
    p = tmp_path / "layout.html"
    p.write_text("""<aside>Bad</aside><table></table><nav>Bad</nav><h1>Info</h1>
    <table><thead><tr><th rowspan="2">Zone</th><th colspan="2">Area</th></tr>
    <tr><th>New</th><th>New</th></tr></thead><tbody><tr><td rowspan="2">F</td><td>12</td><td>4</td></tr>
    <tr><td>16</td></tr></tbody></table>""")
    blocks, info, text = read(p)
    assert "Bad" not in text and info["extraction_notes"]
    assert blocks[-1].table.headers == ["Zone", "Area / New", "Area / New (2)"]
    assert blocks[-1].table.rows[-1] == ["F", "16", ""]


def test_d02_json(tmp_path):
    p = tmp_path / "data.json"
    p.write_text('{"meta":{"n":1},"rows":[{"nested":{"code":"P-345","votes":[2,4]}}]}')
    blocks, _, s = read(p)
    assert "nested.votes.1" in s and "meta.n" in s


@pytest.mark.parametrize(
    "v,n",
    [
        ("(7,601)", -7601),
        ("₹(460)", -460),
        ("-₹27", -27),
        ("₹-38", -38),
        ("1.7 cr", 17000000),
        ("2 lakh", 200000),
        ("7 crore", 70000000),
        ("21[3]", 21),
        ("9(a)", 9),
    ],
)
def test_d03(v, n):
    assert number(v) == n


def test_d03_aggregate(r):
    r.add_records(
        [
            {"Depot": k, "Debit": x}
            for k, x in zip(["One", "Two", "GRAND TOTAL"], ["₹1,240", "(70)", "₹1,170"])
        ],
        "books",
    )
    a = r.ask("sum debit")
    assert (
        a.direct_answer == "₹1,170"
        and a.calculation["summary_rows_excluded"]
        and "summary" in a.summary
    )


def test_d03_currency(r):
    r.add_records(
        [{"Depot": k, "Debit": x} for k, x in zip(["One", "Two"], ["₹540", "$20"])],
        "books",
    )
    assert r.ask("sum debit").status == "conflicting_evidence"


def test_d04_unrelated(r):
    r.add_records([{"Region": "West", "2022": 18, "2023": 31}], "orchard")
    assert not r.ask("What is the insurance premium for West in 2023?").verified


def test_d04_formula(tmp_path, r):
    import openpyxl

    f = tmp_path / "data.xlsx"
    b = openpyxl.Workbook()
    s = b.active
    s.append(["Zone", "Volume", "Growth"])
    s.append(["North", 12, "=B2/2"])
    b.save(f)
    assert "Uncached formula" in str(extract_blocks(f)[1])
    r.add_file(f)
    assert not r.ask("What is growth for North?").verified


@pytest.mark.parametrize("key", ["ZED-WEST", "XX/FY23/97", "QA-ALPHA"])
def test_d05(key, r):
    r.add_records([{"Ref": key, "RAIN_2022_MM": 51, "RAIN2023_MM": 67}], "fields")
    for name, v in [("RAIN_2022_MM", "51"), ("RAIN2023_MM", "67")]:
        a = r.ask(f"What is {name} for {key}?")
        assert (
            a.direct_answer == v
            and not a.plan["years"]
            and a.plan["entities"] == (key,)
        )


@pytest.mark.parametrize("label", ["رقم", "ਰਕਮ", "thogai", "राशि"])
def test_d06(label, r):
    r.add_records([{"Tag": "ZZ-133", "Debit": "€17"}], "log")
    assert r.ask(f"ZZ-133 {label}?").direct_answer == "€17"


def test_d07_legacy():
    from lipi_data.ingest import _extract_pdf_page

    class Page:
        chars = [dict(fontname="ABC+KrutiDev", text=chr(96))]
        height = 50
        width = 70
        page_number = 1

        def filter(self, f):
            self.chars = [c for c in self.chars if f(c)]
            return self

        def extract_words(self, **kwargs):
            return []

    notes = []
    _extract_pdf_page(Page(), 1, "", notes)
    assert "OCR" in notes[0]


def test_d08():
    from lipi_data.reader import grounded
    from types import SimpleNamespace

    x = SimpleNamespace(
        doc_id="id", text="An empty yard", title="", section="", dense_score=0.6
    )
    assert not grounded("नदी कितनी लंबी है?", x, [x])


@pytest.mark.parametrize(
    "text,q",
    [
        ("The pipes are unsealed.", "Are pipes sealed?"),
        (
            "The weekly deliveries were discontinued.",
            "Are the weekly deliveries active?",
        ),
    ],
)
def test_d09(r, text, q):
    r.add_text(text)
    assert r.ask(q).direct_answer != "Yes"


def test_d10(monkeypatch, tmp_path):
    monkeypatch.setenv("LIPI_DATA_MODEL", str(tmp_path))
    a = Retriever()
    assert a.embedder.name == DEFAULT_MODEL
    a.save(tmp_path)
    monkeypatch.delenv("LIPI_DATA_MODEL")
    assert Retriever.load(tmp_path).embedder.name == DEFAULT_MODEL


def test_d11(capsys):
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["index", "--help"])
    text = capsys.readouterr().out
    assert all(
        x in text for x in (".xlsx", ".csv", ".docx", ".json", ".htm", "--json", ".tsv")
    )


def test_d12():
    script = Path(__file__).parents[1] / "packaging" / "sign.ps1"
    assert "signtool" in script.read_text().lower()


def test_count_projection_vs_cardinality(r):
    r.add_records(
        [{"Lot": "TK-28", "Failures": 14}, {"Lot": "TK-44", "Failures": 17}],
        "inspections",
    )
    assert r.ask("Failure count (Failures) for TK-28?").direct_answer == "14"
    assert r.ask("Count records").direct_answer == "2"


def test_operation_needs_a_measure(r):
    r.add_records([{"Location": "Harbor", "Average wave height": 4}], "water")
    assert not r.ask("What is the average trail length?").verified
    assert not r.ask("गावातील सरासरी वय किती?").verified


def test_preamble(tmp_path):
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["A very early draft"])
    sheet.append(["Ref", "Town", "Delivery"])
    sheet.append(["CS-34", "Puri", "26"])
    p = tmp_path / "log.xlsx"
    book.save(p)
    blocks, meta, _ = read(p)
    assert blocks[0].table.headers == ["Ref", "Town", "Delivery"]
    assert any("preamble" in x for x in meta["extraction_notes"])


def test_quantity_needs_counted_noun(r):
    r.add_records([{"Port": "Delta", "Number of cargo ships": 21}], "transport")
    assert not r.ask("How many workers are at the cargo port Delta?").verified


def test_requested_role_must_be_supported_by_schema(r):
    r.add_records([{"Station": "Bay View", "Ref": "YK-39", "Sector": "West"}], "stops")
    missing = r.ask("Which contractor manages the station with ref YK-39?")
    assert not missing.direct_answer and not missing.verified
    assert r.ask("Which sector is station YK-39 in?").direct_answer == "West"
    assert not r.ask("What is the contractor for station YK-39?").verified


def test_projection_tokens_follow_schema():
    from lipi_data.reasoning import projection_aligned

    p = plan_query("What date was YK-39 inspected?")
    assert projection_aligned(p, "InspectionDate", set(), "")
    p = plan_query("What was the rainfall in 2013?")
    assert projection_aligned(p, "2013", set(), "Rainfall by region")
    assert not projection_aligned(p, "2013", set(), "Temperature by region")


def test_mixed_script_preserves_literal_identifier(r):
    r.add_records(
        [{"Device": "Alto 340", "Load": 13}, {"Device": "Alto 360", "Load": 41}],
        "meters",
    )
    assert r.ask("Alto 340 का Load क्या है?").direct_answer == "13"
    assert not r.ask("Alto 350 का Load क्या है?").verified


def test_native_approximation_cannot_replace_latin(r):
    r.add_records(
        [{"Village": "Karas", "Houses": 41}, {"Village": "Kiris", "Houses": 65}],
        "survey",
    )
    a = r.ask("Kiris के Houses बताओ")
    assert a.direct_answer == "65" and a.verified
    assert not r.ask("Koras के Houses बताओ").verified


def test_space_groups_and_bad_boundaries():
    assert number("3 456 789") == 3456789
    assert number("6\u202f722") == 6722
    assert number("477 52") is None
    assert number("67  890") is None


def test_extrema_preserve_source_negative_sign(r):
    r.add_records([{"Net": "€-19"}, {"Net": "€43"}], "net")
    assert r.ask("Minimum Net").direct_answer == "€-19"


def test_xlsx_dates_match_cell_granularity(tmp_path):
    from datetime import datetime
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Instant", "Day"])
    sheet.append([datetime(2021, 10, 6), datetime(2021, 10, 6)])
    sheet["A2"].number_format = "yyyy-mm-dd hh:mm:ss"
    sheet["B2"].number_format = "yyyy-mm-dd"
    file = tmp_path / "date.xlsx"
    book.save(file)
    blocks, _, _ = read(file)
    assert list(blocks[0].table.rows[0]) == ["2021-10-06T00:00:00", "2021-10-06"]


def test_cardinality_or_numeric_coordinate(r):
    r.add_records([{"Rack": "Ash", "Number": 27}, {"Rack": "Elm", "Number": 31}], "inventory")
    assert r.ask("What is the number of Elm?").direct_answer == "31"
    assert r.ask("Count records").direct_answer == "2"



def test_transliteration_is_not_exact_verification(r):
    r.add_records([{"Item": "Marker", "Price": 46}], "catalog")
    response = r.ask("मार्कर की कीमत क्या है?")
    assert not response.verified
