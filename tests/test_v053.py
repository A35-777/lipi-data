"""Regression tests for Lipi Data 0.5.3 fixes."""

from __future__ import annotations

import numpy as np

from lipi_data import __version__
from lipi_data.planner import plan_query
from lipi_data.reasoning import tables
from lipi_data.routing import semantic_plan
from lipi_data.types import SearchResult


def _make_table_result(
    doc_id: str,
    title: str,
    section: str,
    headers: list[str],
    rows: list[list[str]],
    text: str = "",
    dense_score: float = 0.85,
) -> SearchResult:
    return SearchResult(
        rank=1,
        score=dense_score,
        dense_score=dense_score,
        lexical_score=0.5,
        text=text or " ".join(headers),
        doc_id=doc_id,
        chunk_index=0,
        best_view="raw",
        metadata={},
        title=title,
        section=section,
        kind="table",
        table={"headers": headers, "rows": rows, "types": ["year", "text"]},
    )


def test_version_is_053() -> None:
    assert __version__ == "4.5.0"


def test_numpy_2x_scalar_cast_in_non_ascii_year_fallback() -> None:
    """1-D (1,) matmul result must not raise TypeError under NumPy 2.x."""

    class FakeEncoder:
        def embed_passages(self, texts: list[str]) -> np.ndarray:
            return np.tile(np.array([[0.9, 0.1, 0.0]], dtype=np.float32), (len(texts), 1))

        def embed_queries(self, texts: list[str]) -> np.ndarray:
            return np.tile(np.array([[0.95, 0.05, 0.0]], dtype=np.float32), (len(texts), 1))

    r = _make_table_result(
        doc_id="world_pop.csv",
        title="World Population",
        section="Population",
        headers=["Country", "2023"],
        rows=[["India", "1428"], ["China", "1411"]],
    )
    p = plan_query("2023 में भारत की जनसंख्या कितनी थी?")
    # Before 0.5.3 this raised:
    # TypeError: only 0-dimensional arrays can be converted to Python scalars
    out = semantic_plan(p, [r], FakeEncoder())
    assert out is not None


def test_count_guard_rejects_unrelated_html_table_with_year_filter() -> None:
    """Year-only 'how many transactions ... 2025' must not count a Market share or volume table."""
    r = _make_table_result(
        doc_id="payments_wiki.html",
        title="Payments Wiki",
        section="Market share",
        headers=["Year", "Share"],
        rows=[["2024", "80%"], ["2025", "84%"]],
    )
    p = plan_query("How many annual transactions did UPI handle as of 2025?")
    ans = tables(p, [r])
    assert ans is None or not ans.verified

    vol = _make_table_result(
        doc_id="payments_wiki.html",
        title="Payments Wiki",
        section="Market share",
        headers=["Year", "No. of Payment Partners", "Transaction volume (in mn)", "INR value (in mn)"],
        rows=[["2024", "641", "139,995.98", "246,825,208.1"], ["2025", "684", "208,813.90", "298,624,713.0"]],
    )
    ans_vol = tables(p, [vol])
    assert ans_vol is None or not ans_vol.verified


def test_count_guard_allows_matching_csv_and_explicit_row_counts() -> None:
    orders = _make_table_result(
        doc_id="orders.csv",
        title="Orders",
        section="Sheet1",
        headers=["OrderID", "Year", "Amount"],
        rows=[["O-1", "2024", "100"], ["O-2", "2025", "200"], ["O-3", "2025", "300"]],
    )
    ans1 = tables(plan_query("How many orders were placed in 2025?"), [orders])
    assert ans1 is not None and ans1.verified and ans1.direct_answer == "2"

    generic = _make_table_result(
        doc_id="gapminder.csv",
        title="Gapminder",
        section="Sheet1",
        headers=["Country", "Continent"],
        rows=[
            ["France", "Europe"],
            ["Germany", "Europe"],
            ["Italy", "Europe"],
            ["United Kingdom", "Europe"],
            ["India", "Asia"],
        ],
    )
    ans2 = tables(plan_query("Count rows where Continent = Europe"), [generic])
    assert ans2 is not None and ans2.verified and ans2.direct_answer == "4"
