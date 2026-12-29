from test_v05 import r
from lipi_data.passages import quantity, definition
from lipi_data.reader import grounded
from lipi_data.types import SearchResult
from lipi_data.planner import plan_query
import openpyxl


def test_superlative_in_argument_is_not_requested(r):
    r.add_records(
        [{"Site": "Quarry", "Depth": 20}, {"Site": "Canal", "Depth": 9}], "works"
    )
    assert not r.ask("What is the permit fee for the maximum depth?").direct_answer
    assert r.ask("What is the maximum depth?").direct_answer == "20"


def test_sparse_contact_support():
    item = SearchResult(
        1, 0.83, 0.79, 0.1, "Sales office. Fax 29333.", "contacts", 0, ""
    )
    assert not grounded("What is the fax number of the training academy?", item, [item])


def test_parent_periods(r, tmp_path):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Field", "Amount", None, None])
    sheet.append([None, 2014, 2015, 2016])
    sheet.append(["Nuts", 13, 14, 15])
    f = tmp_path / "counts.xlsx"
    book.save(f)
    r.add_file(f)
    a = r.ask("Amount for Nuts in 2015")
    assert a.direct_answer == "14" and not a.verified


def test_initialism():
    item = SearchResult(
        1,
        0.93,
        0.89,
        0.4,
        "Small Particle Sensor (SPS) units were shipped.",
        "list",
        0,
        "",
    )
    a = definition(plan_query("What does SPS stand for?"), [item])
    assert a.direct_answer == "Small Particle Sensor" and not a.verified


def test_grouping_is_not_a_clause_break():
    item = SearchResult(
        1,
        0.93,
        0.89,
        0.4,
        "The west furnace ran for 25,000 cycles or 23 hours. The east furnace ran for 5 hours.",
        "production",
        0,
        "",
    )
    a = quantity(plan_query("How many hours did the west furnace run?"), [item])
    assert a and a.direct_answer == "23 hours" and not a.verified
