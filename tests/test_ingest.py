"""Tests for page/table-aware ingestion, citations and source links."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from lipi_data import Retriever
from lipi_data.ingest import (
    Block,
    TableData,
    chunk_blocks,
    extract_blocks,
    extract_pdf_blocks,
    format_citation,
    format_table_row,
    parse_text_blocks,
    serialize_table,
    source_link,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = ROOT / "examples" / "docs" / "post-office-savings-schemes.pdf"


class HashingEmbedder:
    def __init__(self, dim: int = 32, name: str = "fake-hashing") -> None:
        self._dim = int(dim)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed(self, texts):
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self._dim
                matrix[row, bucket] += 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms

    def embed_passages(self, texts):
        return self._embed(texts)

    def embed_queries(self, texts):
        return self._embed(texts)


# ---------------------------------------------------------------------------
# Markdown / text parsing
# ---------------------------------------------------------------------------
def test_parse_markdown_headings_tables_and_bullets():
    text = (
        "# Rates\n\n"
        "Intro paragraph line one\ncontinues here.\n\n"
        "## Table Section\n\n"
        "| Scheme | Rate |\n"
        "| --- | --- |\n"
        "| SSY | 8.2% |\n"
        "| KVP | 7.5% |\n\n"
        "- First bullet\n"
        "- Second bullet\n"
    )
    blocks = parse_text_blocks(text, "md")
    kinds = [(b.kind, b.heading, b.section) for b in blocks]
    assert kinds[0] == ("text", True, "Rates")
    assert kinds[1] == ("text", False, "Rates")
    assert blocks[1].text == "Intro paragraph line one continues here."
    assert kinds[2] == ("text", True, "Table Section")
    table_block = blocks[3]
    assert table_block.kind == "table"
    assert table_block.section == "Table Section"
    assert table_block.table is not None
    assert table_block.table.headers == ["Scheme", "Rate"]
    assert table_block.table.rows == [["SSY", "8.2%"], ["KVP", "7.5%"]]
    assert table_block.table.caption == "Table Section"
    assert "| SSY | 8.2% |" in table_block.text
    assert [b.text for b in blocks[4:]] == ["- First bullet", "- Second bullet"]


def test_parse_plain_text_does_not_treat_hash_as_heading():
    blocks = parse_text_blocks("# not a heading\n\nJust text.", "txt")
    assert [b.kind for b in blocks] == ["text", "text"]
    assert all(not b.heading for b in blocks)
    assert blocks[0].text == "# not a heading"


def test_parse_text_handles_ragged_table_and_escaped_pipes():
    text = (
        "| A | B | C |\n"
        "| --- | --- | --- |\n"
        "| x | y |\n"
        "| p \\| q | r | s |\n"
    )
    blocks = parse_text_blocks(text, "md")
    table = blocks[0].table
    assert table is not None
    assert table.headers == ["A", "B", "C"]
    assert table.rows == [["x", "y", ""], ["p / q", "r", "s"]]


def test_serialize_table_and_format_row():
    headers = ["Scheme", "Interest rate", "Tenure"]
    rows = [["SSY", "8.2% per year", "21 years"]]
    rendered = serialize_table(headers, rows, caption="Rates")
    assert rendered.splitlines()[0] == "Rates"
    assert rendered.splitlines()[1] == "| Scheme | Interest rate | Tenure |"
    assert rendered.splitlines()[2] == "| --- | --- | --- |"
    assert rendered.splitlines()[3] == "| SSY | 8.2% per year | 21 years |"
    assert (
        format_table_row(headers, rows[0])
        == "SSY — Interest rate: 8.2% per year; Tenure: 21 years"
    )
    assert format_table_row(headers, ["", "4.0%", "None"]) == "Interest rate: 4.0%; Tenure: None"
    assert format_table_row(headers, ["", "", ""]) == ""


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def test_chunk_blocks_keeps_tables_whole_and_headings_out_of_text():
    blocks = [
        Block(text="Rates", kind="text", section="Rates", heading=True),
        Block(text="Intro sentence about rates.", kind="text", section="Rates"),
        Block(
            text="| Scheme | Rate |\n| --- | --- |\n| SSY | 8.2% |",
            kind="table",
            section="Rates",
            table=TableData(headers=["Scheme", "Rate"], rows=[["SSY", "8.2%"]], caption="Rates"),
        ),
        Block(text="Closing sentence.", kind="text", section="Rates"),
    ]
    chunks = chunk_blocks(blocks, max_chars=500, overlap_chars=50)
    assert [c.kind for c in chunks] == ["text", "table", "text"]
    assert chunks[0].text == "Intro sentence about rates."
    assert chunks[1].text.startswith("| Scheme | Rate |")
    assert chunks[1].table is not None
    assert chunks[1].table.rows == [["SSY", "8.2%"]]
    assert chunks[1].section == "Rates"
    assert chunks[2].text == "Closing sentence."
    assert all("Rates" != c.text for c in chunks)


def test_chunk_blocks_splits_large_table_by_rows_and_repeats_header():
    rows = [[f"Scheme {i}", f"{i}.0%"] for i in range(12)]
    table = TableData(headers=["Scheme", "Rate"], rows=rows, caption="Big table")
    blocks = [Block(text=serialize_table(table.headers, rows), kind="table", table=table)]
    chunks = chunk_blocks(blocks, max_chars=120, overlap_chars=0)
    assert len(chunks) > 1
    seen_rows = []
    for chunk in chunks:
        assert chunk.kind == "table"
        assert chunk.table is not None
        assert chunk.table.headers == ["Scheme", "Rate"]
        lines = chunk.text.splitlines()
        assert lines[0] == "| Scheme | Rate |"
        assert lines[1] == "| --- | --- |"
        assert len(chunk.text) <= 120 or len(chunk.table.rows) == 1
        seen_rows.extend(row[0] for row in chunk.table.rows)
    assert seen_rows == [row[0] for row in rows]


def test_chunk_blocks_splits_text_runs_by_page_and_section():
    blocks = [
        Block(text="Page one text.", kind="text", page=1, section="A"),
        Block(text="More page one.", kind="text", page=1, section="A"),
        Block(text="Page two text.", kind="text", page=2, section="B"),
    ]
    chunks = chunk_blocks(blocks, max_chars=500, overlap_chars=0)
    assert [(c.page_start, c.section) for c in chunks] == [(1, "A"), (2, "B")]
    assert "Page one text." in chunks[0].text and "More page one." in chunks[0].text


# ---------------------------------------------------------------------------
# Citations and source links
# ---------------------------------------------------------------------------
def test_format_citation_variants():
    assert format_citation("Passport Rules") == "Passport Rules"
    assert format_citation("Passport Rules", page_start=2) == "Passport Rules · p. 2"
    assert (
        format_citation("Passport Rules", page_start=2, page_end=4)
        == "Passport Rules · pp. 2–4"
    )
    assert (
        format_citation("Rates", page_start=1, section="Rates", kind="table")
        == "Rates · p. 1 · table"
    )
    assert (
        format_citation("Rates", page_start=1, section="Corrected Rate", kind="table")
        == "Rates · p. 1 · table: Corrected Rate"
    )
    assert (
        format_citation("Passport Rules", section="Documents")
        == "Passport Rules · Documents"
    )
    assert format_citation("", page_start=3) == "p. 3"


def test_source_link_local_pdf_and_urls(tmp_path: Path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    link = source_link(str(pdf), 3, is_pdf=True)
    assert link.startswith("file:///")
    assert link.endswith("#page=3")
    assert "report.pdf" in link
    md_link = source_link(str(tmp_path / "notes.md"))
    assert md_link.startswith("file:///") and "#page=" not in md_link
    assert source_link("https://example.org/a.pdf", 2, is_pdf=True) == "https://example.org/a.pdf#page=2"
    assert source_link("https://example.org/a.pdf", 2, is_pdf=False) == "https://example.org/a.pdf"
    assert source_link("") == ""


# ---------------------------------------------------------------------------
# PDF extraction (bundled sample PDF)
# ---------------------------------------------------------------------------
def test_extract_pdf_blocks_pages_tables_and_sections():
    blocks, info = extract_pdf_blocks(SAMPLE_PDF)
    assert info["pages"] == 2
    tables = [b for b in blocks if b.kind == "table"]
    assert len(tables) == 1
    table_block = tables[0]
    assert table_block.page == 1
    assert table_block.table is not None
    assert table_block.table.headers == ["Scheme", "Interest rate", "Tenure / maturity", "Minimum deposit"]
    assert len(table_block.table.rows) == 4
    assert table_block.table.rows[0][0] == "Sukanya Samriddhi Yojana (SSY)"
    assert table_block.table.rows[0][1] == "8.2% per year"
    assert table_block.section.startswith("Sukanya Samriddhi Yojana")

    page_two = [b for b in blocks if b.page == 2 and not b.heading]
    assert page_two, "expected text blocks on page 2"
    assert all(b.page == 2 for b in page_two)
    assert any("Premature closure of a Sukanya Samriddhi account" in b.text for b in page_two)
    assert all(
        b.section == "Premature Closure, Deposits and Tax Rules" for b in page_two
    )
    # Headings are kept as heading blocks (not emitted as chunk text).
    headings = [b for b in blocks if b.heading]
    assert [h.page for h in headings] == [1, 2]


def test_extract_blocks_for_markdown_and_text(tmp_path: Path):
    md = tmp_path / "doc.md"
    md.write_text("# Title\n\nBody text.\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n", encoding="utf-8")
    blocks, info, text = extract_blocks(md)
    assert [b.kind for b in blocks] == ["text", "text", "table"]
    assert info == {}
    assert "# Title" in text

    txt = tmp_path / "doc.txt"
    txt.write_text("Plain text only.", encoding="utf-8")
    blocks, info, text = extract_blocks(txt)
    assert [b.text for b in blocks] == ["Plain text only."]
    assert text == "Plain text only."


def test_extract_pdf_rejects_corrupt_and_empty_files(tmp_path: Path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(ValueError, match="Could not read PDF"):
        extract_pdf_blocks(bad)
    with pytest.raises(ValueError, match="Could not read PDF"):
        extract_pdf_blocks(tmp_path / "missing.pdf")


# ---------------------------------------------------------------------------
# Retriever integration: PDF import, page citations, source links
# ---------------------------------------------------------------------------
def test_add_file_pdf_records_pages_tables_and_links():
    retriever = Retriever(embedder=HashingEmbedder())
    doc_id = retriever.add_file(SAMPLE_PDF)
    assert doc_id == SAMPLE_PDF.as_posix()
    docs = retriever.list_documents()
    assert len(docs) == 1
    meta = docs[0]["metadata"]
    assert meta["format"] == "pdf"
    assert meta["pages"] == 2
    assert meta["filename"] == SAMPLE_PDF.name

    response = retriever.search("Sukanya Samriddhi Yojana interest rate", top_k=5, lexical_weight=1.0)
    assert response.results
    assert all(r.doc_id == doc_id for r in response.results)
    table_hits = [r for r in response.results if r.kind == "table"]
    assert table_hits, "expected the ruled PDF table to be indexed as a table chunk"
    top = table_hits[0]
    assert top.page_start == 1
    assert "p. 1" in top.citation
    assert "table" in top.citation
    assert top.source_link.startswith("file:///")
    assert top.source_link.endswith("#page=1")
    assert top.table is not None
    assert top.table["headers"][0] == "Scheme"
    assert top.table["rows"][0][0] == "Sukanya Samriddhi Yojana (SSY)"
    # Index-time table aggregates (used for exact totals/counts).
    assert top.table_stats is not None
    assert top.table_stats["row_count"] == 4
    deposit = top.table_stats["columns"]["Minimum deposit"]
    assert deposit["sum"] == 2750.0
    assert deposit["count"] == 4
    assert deposit["currency"] is True

    page_two = retriever.search("premature closure Sukanya Samriddhi", top_k=5, lexical_weight=1.0)
    hit = next(r for r in page_two.results if r.page_start == 2)
    assert hit.kind == "text"
    assert "p. 2" in hit.citation
    assert hit.source_link.endswith("#page=2")
    assert hit.section == "Premature Closure, Deposits and Tax Rules"


def test_normalize_pdf_currency_glyph():
    from lipi_data.ingest import _normalize_pdf_chars

    class FakePage:
        chars = [
            {"fontname": "ZapfDingbats", "text": "n"},
            {"fontname": "Helvetica", "text": "4"},
            {"fontname": "ZapfDingbats", "text": "N"},
            {"fontname": "Helvetica", "text": "n"},
        ]

    page = FakePage()
    _normalize_pdf_chars(page)
    assert [c["text"] for c in page.chars] == ["₹", "4", "₹", "n"]


def test_extract_pdf_normalizes_zapfdingbats_currency(tmp_path: Path):
    """A PDF that draws the rupee sign with ZapfDingbats 'n' extracts as ₹."""
    import zlib

    def add(objects, body: bytes) -> int:
        objects.append(body)
        return len(objects)

    objects: list[bytes] = [b"", b""]
    f1 = add(objects, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f3 = add(objects, b"<< /Type /Font /Subtype /Type1 /BaseFont /ZapfDingbats >>")
    content = (
        "BT /F1 10 Tf 1 0 0 1 50 700 Tm (Amount: ) Tj /F3 10 Tf (n) Tj /F1 10 Tf (48,000) Tj ET\n"
        "BT /F1 10 Tf 1 0 0 1 50 680 Tm (Rent: ) Tj /F3 10 Tf (n) Tj /F1 10 Tf (25,000) Tj ET\n"
    ).encode("latin-1")
    comp = zlib.compress(content)
    cnum = add(objects, b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(comp) + comp + b"\nendstream")
    page = (
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        f"/Resources << /Font << /F1 {f1} 0 R /F3 {f3} 0 R >> >> /Contents {cnum} 0 R >>"
    ).encode("ascii")
    pnum = add(objects, page)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{pnum} 0 R] /Count 1 >>".encode("ascii")
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii") + b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode("ascii")
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    pdf = tmp_path / "currency.pdf"
    pdf.write_bytes(bytes(out))

    blocks, info = extract_pdf_blocks(pdf)
    text = "\n".join(block.text for block in blocks)
    assert info["pages"] == 1
    assert "₹48,000" in text
    assert "₹25,000" in text
    assert "n48,000" not in text


def test_add_directory_indexes_pdf_and_skips_corrupt_pdf(tmp_path: Path, caplog):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text("# Notes\n\nSome notes about passports.", encoding="utf-8")
    (docs / "broken.pdf").write_bytes(b"not a pdf at all")
    (docs / "table.pdf").write_bytes(SAMPLE_PDF.read_bytes())

    retriever = Retriever(embedder=HashingEmbedder())
    ids = retriever.add_directory(docs)
    assert ids == ["notes.md", "table.pdf"]
    formats = {d["doc_id"]: d["metadata"]["format"] for d in retriever.list_documents()}
    assert formats == {"notes.md": "md", "table.pdf": "pdf"}
    assert any("Skipping PDF" in record.message for record in caplog.records)
