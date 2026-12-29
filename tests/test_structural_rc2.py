"""Adversarial examples with independent labels and values."""

from test_v05 import r
from lipi_data.planner import plan_query
from lipi_data.passages import quantity, heading
from lipi_data.types import SearchResult
import openpyxl


def test_array_terms_do_not_restrict_literal_name(r):
    r.add_records(
        [
            {
                "label": "Gannet",
                "tags": ["bird", "water"],
                "record": {"group": "North"},
            },
            {
                "label": "Marsh",
                "tags": ["Gannet", "bird"],
                "record": {"group": "South"},
            },
        ],
        "reports",
    )
    assert r.ask("Find record.group for Gannet").direct_answer == "North"


def test_proper_name_and_possessive(r):
    r.add_records(
        [
            {"element": "Marble", "weight": 15, "tag": "A"},
            {"element": "Glass", "weight": 19, "tag": "s"},
        ],
        "store",
    )
    assert r.ask("Find Marble's weight").direct_answer == "15"


def test_filtered_dimension_is_not_the_target(r):
    r.add_records([{"A7": 2, "B1": 8}, {"A7": 2, "B1": 7}, {"A7": 1, "B1": 3}], "run")
    assert r.ask("Minimum B1 where A7 = 2").direct_answer == "7"


def test_measured_filter(r):
    r.add_records(
        [
            {"Sequence": "Near", "Period": "2 min", "Amplitude": 17},
            {"Sequence": "Near", "Period": "4 min", "Amplitude": 12},
        ],
        "signals",
    )
    assert (
        r.ask("Find amplitude where sequence = Near and period = 4 min").direct_answer
        == "12"
    )


def test_numeric_matrix_versus_fragmented_image(r, tmp_path):
    f = tmp_path / "timing.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Records"
    sheet.append([None, "J", "K", "L", "M", None, None])
    sheet.append(["2023-12-06", 10, 3, 4, 5])
    sheet.append([None] * 7)
    sheet.append(["2023-12-08", 23, 5, 4, 6])
    book.save(f)
    r.add_file(f)
    assert r.ask("column J for 2023-12-06 in Records").direct_answer == "10"
    assert not r.ask("Records 2023-12-06's j").verified
    assert r.ask("Read cell B4 on Records").direct_answer == "23"
    assert not r.ask("Read cell B3 on Records").direct_answer


def test_parent_boundary(r, tmp_path):
    f = tmp_path / "grid.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Shelf", "Spring", None, "Autumn", None])
    sheet.append([None, "Fresh", "Old", "Fresh", "Old"])
    sheet.append(["Quince", 1, 4, 8, 9])
    book.save(f)
    r.add_file(f)
    a = r.ask("Quince Autumn Fresh")
    assert a.direct_answer == "8" and not a.verified
    assert not r.ask("Quince Fresh").verified


def test_operation_across_dimension(r):
    r.add_records(
        [{"district": "Lake", "rainfall": 7}, {"district": "Ridge", "rainfall": 9}],
        "weather",
    )
    assert r.ask("average rainfall across districts").direct_answer == "8"
    assert r.ask("What is the value of rainfall in Lake?").direct_answer == "7"


def test_bound_unit_and_scope():
    result = SearchResult(
        1, 0.95, 0.92, 0.5, "The average assembly time is 18 minutes.", "shop", 0, ""
    )
    assert (
        quantity(plan_query("How long is the assembly time?"), [result]) is None
        or not quantity(plan_query("How long is the assembly time?"), [result]).verified
    )
    assert not quantity(
        plan_query("How long is the assembly time in Vilnius?"), [result]
    )


def test_outline_anchor():
    result = SearchResult(
        1,
        0.95,
        0.93,
        0.7,
        "Track the materials.",
        "manual",
        0,
        "",
        section="3.7. Materials Handling",
    )
    assert (
        heading(
            plan_query("Which section covers materials handling?"), [result]
        ).direct_answer
        == "3.7"
    )
    assert not heading(plan_query("Which section covers pricing?"), [result])
