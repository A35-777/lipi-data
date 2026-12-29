"""Page- and table-aware extraction for PDF, Markdown and plain-text documents.

The module turns a source file into a list of :class:`Block` objects (paragraph
groups and tables, each tagged with a page number for PDFs and the current
section heading), then chunks those blocks without ever cutting a table row in
half.  Tables are serialised as pipe tables with the header row repeated in
every chunk, which keeps both the embeddings and BM25 useful for row lookups.

Only local libraries are used (``pdfplumber`` for PDFs, the standard library
for text).  No OCR, network call, LLM or translation service is involved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .chunking import chunk_text
from functools import lru_cache
from .quality import kinds, problem

__all__ = [
    "TableData",
    "Block",
    "ChunkData",
    "extract_blocks",
    "extract_pdf_blocks",
    "parse_text_blocks",
    "chunk_blocks",
    "chunk_document_blocks",
    "serialize_table",
    "format_table_row",
    "format_citation",
    "source_link",
]

# Extensions handled by folder import and file import.
SUPPORTED_EXTENSIONS = (
    ".txt",
    ".md",
    ".markdown",
    ".pdf",
    ".csv",
    ".tsv",
    ".json",
    ".docx",
    ".xlsx",
    ".html",
    ".htm",
)
DEFAULT_PATTERNS = tuple("*" + ext for ext in SUPPORTED_EXTENSIONS)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class TableData:
    """A table normalised to a header row plus data rows."""

    headers: List[str]
    rows: List[List[str]]
    caption: str = ""
    incomplete: tuple = ()
    inferred: bool = False
    sheet_rows: tuple = ()
    hierarchy: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "headers": list(self.headers),
            "rows": [list(row) for row in self.rows],
            "caption": self.caption,
            "incomplete": list(self.incomplete),
            "inferred": self.inferred,
            "sheet_rows": list(self.sheet_rows),
            "hierarchy": self.hierarchy,
            "types": kinds(self.rows),
        }


@dataclass
class Block:
    """One content block in document order."""

    text: str
    kind: str = "text"  # "text" | "table"
    page: Optional[int] = None
    page_end: Optional[int] = None
    section: str = ""
    table: Optional[TableData] = None
    heading: bool = False


@dataclass
class ChunkData:
    """A chunk ready for embedding, with its citation metadata."""

    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section: str = ""
    kind: str = "text"
    table: Optional[TableData] = None

    def record_fields(self) -> Dict[str, Any]:
        return {
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "kind": self.kind,
            "table": self.table.to_dict() if self.table is not None else None,
        }


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------
_WS_RE = re.compile(r"\s+")
_PIPE_SPLIT_RE = re.compile(r"(?<!\\)\|")
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return _WS_RE.sub(" ", re.sub(r"\(cid:\d+\)", " ", str(value))).strip()


def _clean_cell(value: Any) -> str:
    return _clean(value).replace("|", "/")


def _clean_table(raw: Optional[Sequence[Sequence[Any]]]) -> Optional[TableData]:
    """Normalise raw extracted rows, drop empty rows/columns, split header."""
    if not raw:
        return None
    rows: List[List[str]] = []
    for raw_row in raw:
        if raw_row is None:
            continue
        cells = [_clean_cell(cell) for cell in raw_row]
        if any(cells):
            rows.append(cells)
    if len(rows) < 2:
        return None
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    keep = [j for j in range(width) if any(row[j] for row in rows)]
    if len(keep) < 2:
        return None
    rows = [[row[j] for j in keep] for row in rows]
    headers = [cell if cell else f"Column {j + 1}" for j, cell in enumerate(rows[0])]
    data_rows = [row for row in rows[1:] if row != rows[0]]
    if not data_rows:
        return None
    return TableData(headers=headers, rows=data_rows, caption="")


def serialize_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str = "",
) -> str:
    """Render a table as a Markdown-style pipe table (for display + retrieval)."""
    width = len(headers)
    lines: List[str] = []
    if caption:
        lines.append(caption)
    lines.append("| " + " | ".join(_clean_cell(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    for row in rows:
        cells = [_clean_cell(row[j]) if j < len(row) else "" for j in range(width)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_table_row(headers: Sequence[str], row: Sequence[str]) -> str:
    """Turn one table row into a readable sentence-ish line for answers.

    The first column names the row's subject; the remaining columns become
    ``Header: value`` pairs, e.g. ``1-Year Time Deposit — Interest rate: 7.1%
    per year; Tenure: 1 year``.
    """
    cells = [_clean(cell) for cell in row]
    heads = [_clean(h) for h in headers]
    if not any(cells):
        return ""
    if not cells[0]:
        return "; ".join(
            f"{heads[j]}: {cells[j]}"
            for j in range(1, min(len(cells), len(heads)))
            if cells[j]
        )
    subject = cells[0]
    details = [
        f"{heads[j] if j < len(heads) and heads[j] else f'Column {j + 1}'}: {cells[j]}"
        for j in range(1, min(len(cells), max(len(heads), len(cells))))
        if j < len(cells) and cells[j]
    ]
    return f"{subject} — " + "; ".join(details) if details else subject


# ---------------------------------------------------------------------------
# Markdown / plain-text parsing
# ---------------------------------------------------------------------------
def _split_pipe_row(line: str) -> List[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        text = text[:-1]
    parts = _PIPE_SPLIT_RE.split(text)
    return [_clean_cell(p.replace("\\|", "|")) for p in parts]


def _is_pipe_row(line: str) -> bool:
    return "|" in line and bool(line.strip())


def _is_table_start(lines: Sequence[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    head = lines[index]
    sep = lines[index + 1]
    if not _is_pipe_row(head) or "|" not in sep:
        return False
    if not _MD_TABLE_SEP_RE.match(sep):
        return False
    # A separator must describe at least one column; the header must too.
    return len(_split_pipe_row(head)) >= 1 and len(_split_pipe_row(sep)) >= 1


def parse_text_blocks(text: str, fmt: str = "md") -> List[Block]:
    """Parse Markdown or plain text into text/table blocks with sections.

    Markdown headings become section markers (and are kept as heading blocks
    so section text stays searchable).  Pipe tables become :class:`TableData`
    blocks.  Plain text still gets pipe-table support but ``#`` lines are
    treated as ordinary text.
    """
    if not text or not text.strip():
        return []
    markdown = fmt.lower() in {"md", "markdown"}
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: List[Block] = []
    section = ""
    paragraph: List[str] = []

    def flush() -> None:
        nonlocal paragraph
        if paragraph:
            body = " ".join(_clean(line) for line in paragraph if line.strip())
            if body:
                blocks.append(Block(text=body, kind="text", section=section))
            paragraph = []

    i = 0
    while i < len(lines):
        line = lines[i]
        if markdown:
            heading_match = _MD_HEADING_RE.match(line)
            if heading_match:
                flush()
                heading = _clean(heading_match.group(2))
                if heading:
                    section = heading
                    blocks.append(
                        Block(
                            text=heading,
                            kind="text",
                            section=section,
                            heading=True,
                        )
                    )
                i += 1
                continue
        if _is_table_start(lines, i):
            flush()
            headers = _split_pipe_row(lines[i])
            rows: List[List[str]] = []
            j = i + 2
            while j < len(lines):
                candidate = lines[j]
                if not candidate.strip() or not _is_pipe_row(candidate):
                    break
                if markdown and _MD_HEADING_RE.match(candidate):
                    break
                cells = _split_pipe_row(candidate)
                if not any(cells):
                    j += 1
                    continue
                rows.append(cells)
                j += 1
            width = max([len(headers)] + [len(r) for r in rows])
            headers = [
                (headers[k] if k < len(headers) and headers[k] else f"Column {k + 1}")
                for k in range(width)
            ]
            rows = [r + [""] * (width - len(r)) for r in rows]
            if rows:
                table = TableData(headers=headers, rows=rows, caption=section)
                blocks.append(
                    Block(
                        text=serialize_table(headers, rows),
                        kind="table",
                        section=section,
                        table=table,
                    )
                )
            i = j
            continue
        if not line.strip():
            flush()
            i += 1
            continue
        if markdown and _MD_BULLET_RE.match(line):
            # Keep each bullet as its own block so lists survive chunking.
            flush()
            cleaned = _clean(line)
            if cleaned:
                blocks.append(Block(text=cleaned, kind="text", section=section))
            i += 1
            continue
        paragraph.append(line)
        i += 1

    flush()
    return blocks


# ---------------------------------------------------------------------------
# PDF parsing (pdfplumber)
# ---------------------------------------------------------------------------
def _median(values: Iterable[float]) -> float:
    data = sorted(float(v) for v in values)
    if not data:
        return 0.0
    mid = len(data) // 2
    if len(data) % 2:
        return data[mid]
    return (data[mid - 1] + data[mid]) / 2.0


def _table_quality(data: Optional[TableData]) -> bool:
    if data is None or len(data.headers) < 2 or len(data.rows) < 2:
        return False
    non_empty_rows = sum(1 for row in data.rows if sum(1 for cell in row if cell) >= 2)
    return non_empty_rows >= max(2, int(0.6 * len(data.rows)))


def _normalize_pdf_chars(page: Any) -> None:
    """Fix known glyph-mapping quirks before text/table extraction.

    Some PDF generators draw the Indian rupee sign with a ZapfDingbats glyph
    (character ``n``), which pdfplumber faithfully extracts as ``n48,000``.
    Replacing that glyph with ``₹`` on the page's char objects fixes both the
    page text and the table cells extracted from the same page.
    """
    try:
        chars = page.chars
    except Exception:
        return
    for char in chars:
        try:
            font = str(char.get("fontname") or "").lower()
            if "zapfdingbats" in font and char.get("text") in {"n", "N"}:
                char["text"] = "₹"
        except Exception:
            continue


def _aligned_grid(page):
    """Cluster right edges of numeric cells on consecutive baselines.
    These are retrieval hints only. Retain the surrounding prose."""
    lines = []
    for w in sorted(page.extract_words(), key=lambda w: (round(w["top"] / 3), w["x0"])):
        if not lines or abs(lines[-1][0]["top"] - w["top"]) > 4:
            lines.append([])
        lines[-1].append(w)
    runs = []
    for i, line in enumerate(lines):
        line.sort(key=lambda w: w["x0"])
        nums = []
        for word in reversed(line):
            if not re.fullmatch(r"[-+(₹$€£]*\d[\d.,]*[%)*†]*", word["text"]):
                break
            nums.insert(0, word)
        label = " ".join(w["text"] for w in line[: len(line) - len(nums)])
        if len(nums) < 2 or not re.search(r"[^\W\d_]", label) or len(label) > 120:
            continue
        coords = [v["x1"] for v in nums]
        if (
            not runs
            or i - runs[-1][-1][0] > 3
            or len(coords) != len(runs[-1][0][1])
            or max(abs(x - y) for x, y in zip(coords, runs[-1][0][1])) > 9
        ):
            runs.append([])
        runs[-1].append((i, coords, [label] + [v["text"] for v in nums]))
    for run in runs:
        if len(run) < 3:
            continue
        i, x, _ = run[0]
        headers = ["Label"] + [f"Field {j + 1}" for j in range(len(x))]
        for head in reversed(lines[max(0, i - 5) : i]):
            if len(head) >= len(x) and all(
                abs(w["x1"] - c) < 25 for w, c in zip(head[-len(x) :], x)
            ):
                headers[1:] = [w["text"] for w in head[-len(x) :]]
                break
        yield TableData(headers, [v[2] for v in run], inferred=True)


def _find_pdf_tables(
    page: Any, notes=None
) -> List[Tuple[Tuple[float, float, float, float], TableData]]:
    """Find ruled (line-bordered) tables with pdfplumber.

    Only line-bordered tables are trusted.  Text-alignment heuristics produce
    false positives on headings and ordinary paragraphs, so borderless tables
    stay as page text (their rows are still searchable, just not tabular).
    """
    candidates: List[Tuple[Tuple[float, float, float, float], TableData]] = []
    try:
        raw_tables = page.find_tables(
            table_settings={
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
            }
        )
    except Exception:
        raw_tables = []
    for raw in raw_tables:
        data = _clean_table(raw.extract())
        if data is not None and (issue := problem(data.headers, data.rows, True)):
            if notes is not None:
                notes.append(f"Degraded table on page {page.page_number}: {issue}")
            continue
        if data is not None:
            candidates.append((tuple(raw.bbox), data))

    if not candidates:
        # For borderless tables require a compact, aligned numeric grid with a textual header.
        try:
            for raw in page.find_tables(
                {
                    "vertical_strategy": "text",
                    "horizontal_strategy": "text",
                    "min_words_vertical": 4,
                }
            ):
                data = _clean_table(raw.extract())
                if not data or len(data.rows) < 3 or not 2 <= len(data.headers) <= 10:
                    continue
                if any(
                    not re.search(r"[^\W\d_]", h)
                    or len(h) > 36
                    or h.startswith("Column ")
                    for h in data.headers
                ):
                    continue
                if all(
                    sum(bool(c) for c in row) >= 2
                    and any(re.fullmatch(r"[₹$€£]?[\d,.]+%?", c) for c in row)
                    for row in data.rows
                ):
                    if not problem(data.headers, data.rows, True):
                        data.inferred = True
                        candidates.append((tuple(raw.bbox), data))
        except (ValueError, AttributeError, TypeError):
            pass
    candidates.sort(key=lambda item: (item[0][1], item[0][0]))
    # Remove overlapping detections (keep the first / top-most one).
    filtered: List[Tuple[Tuple[float, float, float, float], TableData]] = []
    for bbox, data in candidates:
        overlap = False
        for prev_bbox, _ in filtered:
            y_overlap = min(bbox[3], prev_bbox[3]) - max(bbox[1], prev_bbox[1])
            if y_overlap > 0.5 * min(bbox[3] - bbox[1], prev_bbox[3] - prev_bbox[1]):
                overlap = True
                break
        if not overlap:
            filtered.append((bbox, data))
    return filtered


def _extract_lines_box(
    page: Any, x0: float, top: float, x1: float, bottom: float
) -> List[Dict[str, Any]]:
    if bottom - top < 1.0 or x1 - x0 < 1.0:
        return []
    try:
        region = page.crop(
            (
                max(0.0, x0),
                max(0.0, top),
                min(float(page.width), x1),
                min(float(page.height), bottom),
            )
        )
        kwargs = {"x_tolerance": 1.4, "y_tolerance": 3}
        try:
            lines = region.extract_text_lines(return_chars=True, **kwargs)
        except TypeError:
            lines = region.extract_text_lines(return_chars=True)
    except Exception:
        return []
    cleaned: List[Dict[str, Any]] = []
    for line in lines or []:
        text = _clean(line.get("text", ""))
        if not text:
            continue
        chars = line.get("chars") or []
        sizes = [float(c.get("size", 0.0)) for c in chars if c.get("size")]
        bold = False
        if chars:
            bold_chars = sum(
                1
                for c in chars
                if re.search(r"bold|[-,]medi(?:um)?$", str(c.get("fontname", "")), re.I)
            )
            bold = bold_chars >= max(1, int(0.6 * len(chars)))
            # A superscript citation attached to a word is not part of
            # its spelling. Leave digits in formulas and baseline IDs intact.
            if sizes:
                median = _median(sizes)
                for prev, c in zip(chars, chars[1:]):
                    if (
                        str(c.get("text", "")).isdigit()
                        and c.get("size", median) < median * 0.8
                        and float(c["bottom"]) < float(prev["bottom"]) - median * 0.23
                        and str(prev.get("text", "")).isalpha()
                    ):
                        prefix = re.escape(prev["text"] + c["text"])
                        text = re.sub(
                            r"(?<=[A-Za-z]{2})" + prefix + r"(?=\s|[.,;]|$)",
                            lambda m: m[0][:-1],
                            text,
                            count=1,
                        )
        cleaned.append(
            {
                "text": text,
                "top": float(line.get("top", 0.0)),
                "bottom": float(line.get("bottom", 0.0)),
                "size": _median(sizes) if sizes else 0.0,
                "bold": bold,
            }
        )
    return cleaned


def _detect_two_column_gutter(
    page: Any, top: float, bottom: float
) -> Optional[Tuple[float, float, float]]:
    """Detect a clear two-column vertical gutter inside [top, bottom].

    Returns ``(split_x, band_top, band_bottom)`` when a contiguous vertical
    band has substantial balanced left and right text separated by a clean
    center gutter, or ``None`` for single-column regions.
    """
    pw = float(page.width)
    ph = float(page.height)
    y0, y1 = max(0.0, top), min(ph, bottom)
    if pw < 300 or (y1 - y0) < 120:
        return None
    try:
        words_raw = page.crop((0, y0, pw, y1)).extract_words(x_tolerance=1.4)
    except Exception:
        return None
    if len(words_raw) < 60:
        return None

    # Find candidate x-split in [0.43*pw, 0.57*pw] with minimum crossing words.
    best_x = None
    best_cross = len(words_raw)
    for step in range(43, 58):
        sx = pw * step / 100.0
        cross = sum(1 for w in words_raw if w["x0"] < sx - 3.0 and w["x1"] > sx + 3.0)
        if cross < best_cross or (
            cross == best_cross and abs(sx - pw / 2) < abs((best_x or 0) - pw / 2)
        ):
            best_cross = cross
            best_x = sx
    if best_x is None:
        return None

    # Group words into horizontal rows (by top coordinate bucket).
    rows: List[Tuple[float, float, bool, bool, bool]] = []
    sorted_w = sorted(words_raw, key=lambda w: (round(w["top"] / 4.0), w["x0"]))
    cur: List[Dict[str, Any]] = []
    for w in sorted_w:
        if cur and abs(cur[0]["top"] - w["top"]) > 5.0:
            rt = min(x["top"] for x in cur)
            rb = max(x["bottom"] for x in cur)
            left_words = [x for x in cur if x["x1"] <= best_x + 2.0]
            right_words = [x for x in cur if x["x0"] >= best_x - 2.0]
            has_l = bool(left_words)
            has_r = bool(right_words)
            crosses = any(
                x["x0"] < best_x - 3.0 and x["x1"] > best_x + 3.0 for x in cur
            )
            # A full-width title/line with a normal inter-word space across best_x is NOT two-column.
            if not crosses and has_l and has_r:
                gutter_gap = min(x["x0"] for x in right_words) - max(
                    x["x1"] for x in left_words
                )
                if gutter_gap < max(10.0, pw * 0.02):
                    crosses = True
            rows.append((rt, rb, has_l, has_r, crosses))
            cur = []
        cur.append(w)
    if cur:
        rt = min(x["top"] for x in cur)
        rb = max(x["bottom"] for x in cur)
        left_words = [x for x in cur if x["x1"] <= best_x + 2.0]
        right_words = [x for x in cur if x["x0"] >= best_x - 2.0]
        has_l = bool(left_words)
        has_r = bool(right_words)
        crosses = any(x["x0"] < best_x - 3.0 and x["x1"] > best_x + 3.0 for x in cur)
        if not crosses and has_l and has_r:
            gutter_gap = min(x["x0"] for x in right_words) - max(
                x["x1"] for x in left_words
            )
            if gutter_gap < max(10.0, pw * 0.02):
                crosses = True
        rows.append((rt, rb, has_l, has_r, crosses))

    # Find longest contiguous vertical band with zero crossing words.
    best_band = None
    best_len = 0
    i = 0
    while i < len(rows):
        if rows[i][4]:
            i += 1
            continue
        j = i
        while j < len(rows) and not rows[j][4]:
            j += 1
        band = rows[i:j]
        n_left = sum(1 for r in band if r[2])
        n_right = sum(1 for r in band if r[3])
        if n_left >= 8 and n_right >= 8 and len(band) > best_len:
            best_len = len(band)
            best_band = (band[0][0], band[-1][1])
        i = j
    if best_band is None:
        # Figures and isolated captions can break a column into several
        # short runs. Look for a persistent, empty central strip below
        # a spanning title, with repeated aligned paragraph starts.
        mid = pw / 2
        margin = max(4, pw * 0.009)
        spans = [
            x for x in words_raw if x["x0"] < mid + margin and x["x1"] > mid - margin
        ]
        start = max([y0] + [x["bottom"] for x in spans if x["top"] < y1 - 0.07 * ph])
        body = [x for x in words_raw if x["top"] >= start]
        starts = [x for x in body if mid + margin <= x["x0"] <= mid + pw * 0.045]
        if len(starts) < 6 or sum(1 for x in body if x["x1"] < mid) < 18:
            return None
        best_x = mid
        best_band = (start + 1, y1 - 1)
    bt, bb = best_band
    left_w = sum(
        1
        for w in words_raw
        if w["top"] >= bt - 1 and w["bottom"] <= bb + 1 and w["x1"] <= best_x + 2.0
    )
    right_w = sum(
        1
        for w in words_raw
        if w["top"] >= bt - 1 and w["bottom"] <= bb + 1 and w["x0"] >= best_x - 2.0
    )
    total_b = left_w + right_w
    if total_b < 50 or min(left_w, right_w) / total_b < 0.20:
        return None
    return (best_x, bt - 1.0, bb + 1.0)


def _crop_text_lines(page: Any, top: float, bottom: float) -> List[Dict[str, Any]]:
    if bottom - top < 1.0:
        return []
    pw = float(page.width)
    gutter = _detect_two_column_gutter(page, top, bottom)
    if gutter is None:
        return _extract_lines_box(page, 0.0, top, pw, bottom)
    sx, bt, bb = gutter
    ordered: List[Dict[str, Any]] = []
    if bt > top + 2.0:
        ordered.extend(_extract_lines_box(page, 0.0, top, pw, bt))
    # Read left column top-to-bottom, then right column top-to-bottom.
    left_lines = _extract_lines_box(page, 0.0, max(top, bt), sx, min(bottom, bb))
    right_lines = _extract_lines_box(page, sx, max(top, bt), pw, min(bottom, bb))
    ordered.extend(left_lines)
    if left_lines and right_lines:
        right_lines[0]["col_break"] = True
    ordered.extend(right_lines)
    if bottom > bb + 2.0:
        tail = _extract_lines_box(page, 0.0, bb, pw, bottom)
        if tail and ordered:
            tail[0]["col_break"] = True
        ordered.extend(tail)
    return ordered


def _pdf_text_blocks(
    lines: Sequence[Dict[str, Any]], page_no: int, section: str
) -> Tuple[List[Block], str]:
    """Group PDF text lines into heading blocks and paragraphs."""
    if not lines:
        return [], section
    sizes = [line["size"] for line in lines if line["size"] > 0]
    median_size = _median(sizes) if sizes else 0.0
    heights = [
        line["bottom"] - line["top"] for line in lines if line["bottom"] > line["top"]
    ]
    median_height = _median(heights) if heights else 10.0
    gap_threshold = max(4.5, median_height * 0.62)

    blocks: List[Block] = []
    paragraph: List[str] = []
    last_line: Optional[Dict[str, Any]] = None

    def flush() -> None:
        nonlocal paragraph
        if paragraph:
            body = _clean(" ".join(paragraph))
            if body:
                blocks.append(
                    Block(text=body, kind="text", page=page_no, section=section)
                )
            paragraph = []

    for line in lines:
        text = line["text"]
        is_heading = bool(
            (
                line["size"] > 0
                and median_size > 0
                and line["size"] >= median_size * 1.10
            )
            or (
                line["bold"] and len(text) <= 110 and not text.endswith((".", ":", ";"))
            )
        )
        # A bold single word inside prose should not become a heading: only
        # trust bold when the line is short relative to the body.
        if is_heading and len(text) > 130:
            is_heading = False
        if is_heading:
            flush()
            section = text
            blocks.append(
                Block(
                    text=text,
                    kind="text",
                    page=page_no,
                    section=section,
                    heading=True,
                )
            )
            last_line = line
            continue
        if last_line is not None and paragraph:
            gap = line["top"] - last_line["bottom"]
            if line.get("col_break") or gap > gap_threshold:
                flush()
        if paragraph and paragraph[-1].endswith("-") and re.match(r"[a-z]", text):
            paragraph[-1] = paragraph[-1][:-1] + text
        elif paragraph and paragraph[-1].endswith("-") and text[:1].isdigit():
            paragraph[-1] += text
        else:
            paragraph.append(text)
        last_line = line
    flush()
    return blocks, section


def _extract_pdf_page(
    page: Any, page_no: int, section: str, notes=None
) -> Tuple[List[Block], str]:
    blocks: List[Block] = []
    _normalize_pdf_chars(page)
    page_height = float(page.height)
    page_width = float(page.width)
    legacy = set()
    for c in page.chars:
        font = c.get("fontname", "")
        if re.search(
            "kruti|chanakya|walkman|aryan|shusha|devlys", font, re.I
        ) and not re.search("[\u0900-\u0dff]", c["text"]):
            legacy.add(font)
        if c["text"] == chr(96) and "rupee" in font.lower():
            c["text"] = "₹"
            if notes is not None:
                notes.append(f"Page {page_no}: legacy currency glyph mapped to ₹")
    if legacy:
        if notes is not None:
            notes.append(
                f"OCR needed on page {page_no}: legacy Indic font omitted ({', '.join(sorted(legacy))})"
            )
        page = page.filter(lambda obj: obj.get("fontname") not in legacy)
    tables = (
        _find_pdf_tables(page, notes) if notes is not None else _find_pdf_tables(page)
    )
    prev_bottom = 0.0

    def handle_text_region(top: float, bottom: float) -> None:
        nonlocal section
        lines = _crop_text_lines(page, top, bottom)
        if not lines:
            return
        region_blocks, section = _pdf_text_blocks(lines, page_no, section)
        blocks.extend(region_blocks)

    for bbox, table in tables:
        _, top, _, bottom = (float(v) for v in bbox)
        if top > prev_bottom + 1.0:
            handle_text_region(prev_bottom, top)
        # A short heading immediately above a table is its caption.
        caption = ""
        if (
            blocks
            and blocks[-1].page == page_no
            and blocks[-1].heading
            and len(blocks[-1].text) <= 110
        ):
            caption = blocks.pop().text
            while (
                blocks
                and blocks[-1].heading
                and (
                    blocks[-1].text.count("(") > blocks[-1].text.count(")")
                    or blocks[-1].text.endswith(("-", "—", "/", ","))
                )
            ):
                caption = blocks.pop().text + " " + caption
            section = caption
        table.caption = caption or section
        if caption:
            section = caption
        else:
            # table.caption falls back to current section
            table.caption = section
        blocks.append(
            Block(
                text=serialize_table(table.headers, table.rows),
                kind="table",
                page=page_no,
                section=section,
                table=table,
            )
        )
        prev_bottom = max(prev_bottom, bottom)

    if prev_bottom < page_height - 1.0:
        handle_text_region(prev_bottom, page_height)
    if not tables:
        for grid in _aligned_grid(page):
            blocks.append(
                Block(
                    serialize_table(grid.headers, grid.rows),
                    kind="table",
                    page=page_no,
                    section=section,
                    table=grid,
                )
            )
    if notes is not None and any(b.table and b.table.inferred for b in blocks):
        notes.append(
            f"Degraded table on page {page_no}: inferred alignment, verify visually"
        )
    return blocks, section


def extract_pdf_blocks(
    path: str | Path,
) -> Tuple[List[Block], Dict[str, Any]]:
    """Extract blocks from a text-based PDF using pdfplumber.

    Returns ``(blocks, info)`` where ``info`` has ``pages`` and ``encrypted``
    style diagnostics.  Scanned/image-only PDFs produce no text and raise a
    clear ``ValueError``.
    """
    file_path = Path(path)
    try:
        import pdfplumber  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError(
            "PDF import needs the 'pdfplumber' package. Install it with "
            "'pip install pdfplumber' (the packaged app already includes it)."
        ) from exc
    try:
        pdf = pdfplumber.open(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not read PDF '{file_path.name}': {exc}") from exc

    blocks: List[Block] = []
    notes = []
    page_count = 0
    with pdf:
        try:
            pages = list(pdf.pages)
        except Exception as exc:
            raise ValueError(f"Could not read PDF '{file_path.name}': {exc}") from exc
        page_count = len(pages)
        section = ""
        for page_no, page in enumerate(pages, 1):
            try:
                page_blocks, section = _extract_pdf_page(page, page_no, section, notes)
            except Exception as exc:
                raise ValueError(
                    f"Could not extract page {page_no} of PDF '{file_path.name}': {exc}"
                ) from exc
            blocks.extend(page_blocks)
            if hasattr(page, "close"):
                page.close()
    if not any(block.text.strip() for block in blocks):
        raise ValueError(
            f"PDF '{file_path.name}' contains no extractable text. Scanned "
            "PDFs need OCR before indexing (not included)."
        )
    return blocks, {"pages": page_count, "extraction_notes": list(dict.fromkeys(notes))}


# ---------------------------------------------------------------------------
# Public extraction entry points
# ---------------------------------------------------------------------------
def extract_blocks(
    path: str | Path,
    *,
    encoding: str = "utf-8-sig",
    errors: str = "replace",
) -> Tuple[List[Block], Dict[str, Any], str]:
    """Read a supported file and return ``(blocks, info, text)``.

    ``text`` is the flattened raw text (used for deterministic title
    derivation and backwards-compatible storage).
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    from .formats import FORMATS, read

    if suffix in FORMATS:
        return read(file_path, encoding, errors)
    if suffix == ".pdf":
        blocks, info = extract_pdf_blocks(file_path)
        flattened = "\n\n".join(block.text for block in blocks)
        return blocks, info, flattened
    text = file_path.read_text(encoding=encoding, errors=errors)
    fmt = "md" if suffix in (".md", ".markdown") else "txt"
    blocks = parse_text_blocks(text, fmt)
    pages = _page_number_if_any(blocks)
    info: Dict[str, Any] = {}
    if pages:
        info["pages"] = pages
    return blocks, info, text


def _page_number_if_any(blocks: Sequence[Block]) -> int:
    pages = [block.page or block.page_end or 0 for block in blocks]
    return max(pages) if pages else 0


# ---------------------------------------------------------------------------
# Chunking blocks into page/table-aware chunks
# ---------------------------------------------------------------------------
def _chunk_table_block(block: Block, max_chars: int) -> List[ChunkData]:
    table = block.table
    if table is None:
        return []
    headers = list(table.headers)
    rows = [list(row) for row in table.rows]
    caption = table.caption or block.section or ""
    page_start = block.page
    page_end = block.page_end or block.page
    section = block.section or caption

    sheet_map = {id(row): n for row, n in zip(rows, table.sheet_rows)}

    def make(subset: List[List[str]]) -> ChunkData:
        text = serialize_table(headers, subset)
        return ChunkData(
            text=text,
            page_start=page_start,
            page_end=page_end,
            section=section,
            kind="table",
            table=TableData(
                headers=list(headers),
                rows=[list(r) for r in subset],
                caption=caption,
                incomplete=table.incomplete,
                inferred=table.inferred,
                sheet_rows=tuple(sheet_map[id(row)] for row in subset)
                if sheet_map
                else (),
                hierarchy=table.hierarchy,
            ),
        )

    if not rows:
        return [make([])]
    full = make(rows)
    if len(full.text) <= max_chars:
        return [full]

    chunks: List[ChunkData] = []
    current: List[List[str]] = []
    for row in rows:
        trial = current + [row]
        if current and len(serialize_table(headers, trial)) > max_chars:
            chunks.append(make(current))
            current = [row]
        else:
            current = trial
    if current:
        chunks.append(make(current))
    return chunks


def chunk_blocks(
    blocks: Sequence[Block],
    max_chars: int = 500,
    overlap_chars: int = 100,
) -> List[ChunkData]:
    """Chunk blocks, keeping tables intact (or repeating their header)."""
    blocks = [block for block in blocks if block.text and block.text.strip()]
    if not blocks:
        return []
    chunks: List[ChunkData] = []
    text_run: List[Block] = []

    def flush_text() -> None:
        nonlocal text_run
        if not text_run:
            return
        first, last = text_run[0], text_run[-1]
        joined = "\n\n".join(b.text.strip() for b in text_run)
        page_start = first.page
        page_end = last.page_end or last.page or page_start
        for text in chunk_text(joined, max_chars, overlap_chars):
            chunks.append(
                ChunkData(
                    text=text,
                    page_start=page_start,
                    page_end=page_end,
                    section=first.section,
                    kind="text",
                )
            )
        text_run = []

    def same_run(block: Block) -> bool:
        if not text_run:
            return True
        last = text_run[-1]
        return (
            block.page == last.page
            and block.page_end == last.page_end
            and block.section == last.section
        )

    for block in blocks:
        if block.kind == "table":
            flush_text()
            chunks.extend(_chunk_table_block(block, max_chars))
        elif block.kind == "properties":
            flush_text()
            batch = []
            size = 0
            for line in block.text.split("\n"):
                if batch and size + len(line) > max_chars:
                    chunks.append(
                        ChunkData(
                            "\n".join(batch), section=block.section, kind=block.kind
                        )
                    )
                    batch, size = [], 0
                if len(line) > max_chars:
                    chunks.extend(
                        ChunkData(t, section=block.section)
                        for t in chunk_text(line, max_chars, overlap_chars)
                    )
                    continue
                batch.append(line)
                size += len(line) + 1
            if batch:
                chunks.append(
                    ChunkData("\n".join(batch), section=block.section, kind=block.kind)
                )
        elif getattr(block, "heading", False):
            # Headings live in chunk section/title metadata (and the embedding
            # title prefix), not as standalone sentences in chunk text.
            flush_text()
        else:
            if not same_run(block):
                flush_text()
            text_run.append(block)
    flush_text()
    return chunks


def chunk_document_blocks(
    blocks: Sequence[Block],
    max_chars: int = 500,
    overlap_chars: int = 100,
) -> List[ChunkData]:
    return chunk_blocks(blocks, max_chars, overlap_chars)


# ---------------------------------------------------------------------------
# Citations and source links
# ---------------------------------------------------------------------------
@lru_cache(1024)
def source_link(
    source: str,
    page: Optional[int] = None,
    *,
    is_pdf: bool = False,
) -> str:
    """Return a clickable ``file://`` URI for a local source path.

    PDF links carry ``#page=N`` so PDF viewers (and browsers) can open the
    cited page directly.  URL-like sources are returned unchanged.
    """
    if not isinstance(source, str) or not source.strip():
        return ""
    text = source.strip()
    if text.lower().startswith(("http://", "https://", "file://")):
        if is_pdf and page and "#page=" not in text:
            return f"{text}#page={int(page)}"
        return text
    try:
        uri = Path(text).expanduser().resolve().as_uri()
    except Exception:
        return ""
    if is_pdf and page:
        uri += f"#page={int(page)}"
    return uri


def format_citation(
    title: str,
    *,
    page_start: Optional[int] = None,
    page_end: Optional[int] = None,
    section: str = "",
    kind: str = "text",
) -> str:
    """Build a compact human citation such as ``Title · p. 2 · table: Rates``."""
    parts: List[str] = []
    clean_title = _clean(title)
    if clean_title:
        parts.append(clean_title)
    if page_start:
        if page_end and page_end != page_start:
            parts.append(f"pp. {page_start}–{page_end}")
        else:
            parts.append(f"p. {page_start}")
    clean_section = _clean(section)
    section_is_new = (
        bool(clean_section) and clean_section.lower() not in clean_title.lower()
    )
    if kind == "table":
        label = "table"
        if section_is_new:
            label += f": {clean_section}"
        parts.append(label)
    elif section_is_new and (page_start or not clean_title):
        parts.append(clean_section)
    elif section_is_new and len(parts) == 1:
        # Text chunk whose section differs from the document title.
        parts.append(clean_section)
    return " · ".join(parts)
