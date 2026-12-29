"""Local table and office readers. No link resolution or formula evaluation."""

from __future__ import annotations
import csv, json, re, zipfile
from html.parser import HTMLParser
from pathlib import Path
from .ingest import Block, TableData, serialize_table

FORMATS = (".csv", ".tsv", ".json", ".xlsx", ".docx", ".html", ".htm")


def table_block(raw, caption: str) -> Block:
    data = [["" if x is None else " ".join(str(x).split()) for x in row] for row in raw]
    data = [r for r in data if any(r)]
    if len(data) < 2:
        raise ValueError("A header and at least one data row are required")
    width = max(map(len, data))
    if width > 4096 or len(data) * width > 4000000:
        raise ValueError("Table exceeds extraction limits")
    head = data.pop(0)
    head += [""] * (width - len(head))
    head = [v or f"Column {i + 1}" for i, v in enumerate(head)]
    seen = set()
    for i, base in enumerate(head):
        n = 1
        while head[i].casefold() in seen:
            n += 1
            head[i] = f"{base} ({n})"
        seen.add(head[i].casefold())
    rows = [r + [""] * (len(head) - len(r)) for r in data if r != head]
    if not rows:
        raise ValueError("No data records")
    return Block(
        serialize_table(head, rows),
        kind="table",
        section=caption,
        table=TableData(head, rows, caption),
    )


def flatten(value, prefix=""):
    if isinstance(value, (dict, list)) and value:
        for key, child in (
            value.items() if isinstance(value, dict) else enumerate(value)
        ):
            name = str(key).replace("\\", "\\\\").replace(".", "\\.")
            yield from flatten(child, prefix + "." + name if prefix else name)
    else:
        yield prefix or "value", value


def records(rows, title):
    rows = [dict(flatten(row)) for row in rows]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    if not rows or len(keys) * len(rows) > 1000000 or len(keys) > 512:
        raise ValueError("Sparse JSON exceeds table limits")
    return table_block([keys] + [[row.get(k) for k in keys] for row in rows], title)


def properties(obj, title):
    # Keep escaped paths and scalar boundaries even when values contain
    # whitespace, colons, URL schemes or strings resembling other keys.
    import json

    lines = []
    for path, value in flatten(obj):
        if value is None or isinstance(value, (dict, list)):
            continue
        lines.append(json.dumps([path, str(value)], ensure_ascii=False))
    if lines:
        yield Block("\n".join(lines), section=title, kind="properties")


def json_blocks(obj, title):
    if obj in ([], {}):
        return
    if isinstance(obj, dict):
        arrays = {k: v for k, v in obj.items() if isinstance(v, list) and v}
        if arrays:
            for k, v in arrays.items():
                yield from json_blocks(v, k)
            rest = {k: v for k, v in obj.items() if k not in arrays}
            if rest:
                yield from properties(rest, title)
            return
        if any(isinstance(x, dict) for x in obj.values()):
            yield from properties(obj, title)
            return
    rows = obj if isinstance(obj, list) else [obj]
    try:
        yield records(rows, title)
    except ValueError:
        for i, row in enumerate(rows):
            yield Block(
                "\n".join(f"{k}: {v}" for k, v in flatten(row)),
                section=f"{title} [{i}]",
            )


class HTML(HTMLParser):
    hidden = {
        "script",
        "style",
        "iframe",
        "template",
        "noscript",
        "svg",
        "nav",
        "footer",
        "aside",
    }
    headings = {"title", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__()
        self.blocks = []
        self.notes = []
        self.buf = []
        self.section = ""
        self.skip = []
        self.active = False
        self.rows = []
        self.row = []
        self.pending = {}

    def flush(self, heading=False):
        text = " ".join("".join(self.buf).split())
        self.buf = []
        if text:
            if heading:
                self.section = text
            self.blocks.append(Block(text, section=self.section, heading=heading))

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.append(tag)
            return
        if (
            tag in self.hidden
            or tag in {"button", "select", "form", "dialog"}
            or (
                tag in {"div", "span", "section", "ol", "ul", "header", "a"}
                and (
                    a.get("role")
                    in {"navigation", "search", "menu", "banner", "contentinfo"}
                    or re.search(
                        r"(?:^|[ _-])(?:navigation|langlinks|languages|toolbar|references|reflist|editsection|sidebar|jump-link|toc|dropdown)(?:$|[ _-])",
                        a.get("class") or "",
                        re.I,
                    )
                )
            )
            or tag == "table"
            and (
                self.active
                or self.skip
                or a.get("role") == "presentation"
                or re.search(
                    "navbox|infobox|layout|sidebar", a.get("class") or "", re.I
                )
            )
        ):
            self.skip.append(tag)
            if tag == "table":
                self.notes.append("Skipped nested or presentation table")
            return
        if self.skip:
            return
        if tag == "table":
            self.flush()
            self.active = True
            self.rows = []
            self.pending = {}
            self.caption = ""
            self.header_count = 0
            self.in_head = False
        elif self.active:
            if tag == "thead":
                self.in_head = True
            if tag == "tr":
                self.row = []
                self.head = True
            if tag in {"td", "th"}:
                self.buf = []
                self.head = tag == "th" and getattr(self, "head", False)

                def span(k):
                    value = a.get(k) or "1"
                    return (
                        min(128, max(1, int(value)))
                        if value.isdecimal() and len(value) <= 5
                        else 1
                    )

                self.span = (span("colspan"), span("rowspan"))
            if tag == "caption":
                self.buf = []
            if tag in {"br", "li", "p"}:
                self.buf.append(" ")
        elif tag in self.headings or tag in {"p", "li", "div"}:
            self.flush()
        elif tag == "br":
            self.buf.append(" ")

    def handle_data(self, data):
        if not self.skip:
            self.buf.append(data)

    def advance(self):
        while len(self.row) in self.pending:
            col = len(self.row)
            left, value = self.pending.pop(col)
            self.row.append(value)
            if left > 1:
                self.pending[col] = (left - 1, value)

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.pop()
            return
        if not self.active:
            if tag in self.headings:
                self.flush(True)
            elif tag in {"div", "li", "p"}:
                self.flush()
            return
        text = " ".join("".join(self.buf).split())
        if tag == "thead":
            self.in_head = False
        if tag == "caption":
            self.caption = text
            self.buf = []
        if tag in {"th", "td"}:
            self.buf = []
            wide, tall = getattr(self, "span", (1, 1))
            for _ in range(wide):
                self.advance()
                if len(self.row) >= 1024:
                    break
                if tall > 1:
                    self.pending[len(self.row)] = (tall - 1, text)
                self.row.append(text)
        if tag == "tr":
            while self.pending and len(self.row) <= max(self.pending):
                if len(self.row) in self.pending:
                    self.advance()
                else:
                    self.row.append("")
            if any(self.row):
                if (
                    self.in_head or getattr(self, "head", False)
                ) and self.header_count == len(self.rows):
                    self.header_count += 1
                self.rows.append(self.row)
            self.row = []
        if tag == "table":
            self.buf = []
            self.active = False
            try:
                if 1 < self.header_count < len(self.rows):
                    from itertools import zip_longest

                    merged = [
                        " / ".join(dict.fromkeys(filter(None, v)))
                        for v in zip_longest(*self.rows[: self.header_count])
                    ]
                    self.rows = [merged] + self.rows[self.header_count :]
                block = table_block(self.rows, self.caption or self.section)
                if len(block.table.headers) < 2:
                    raise ValueError("layout")
                self.blocks.append(block)
            except ValueError:
                self.notes.append("Skipped empty, oversized or layout table")


def _pivot(rows):
    """Recognize repeated child labels below several sparse parent tiers.

    Propagation stops at each parent boundary. Never fill data cells.
    """
    for i in range(1, min(len(rows) - 1, 50)):
        leaf = rows[i]
        if (
            len(leaf) >= 3
            and leaf[0] is None
            and i >= 1
            and rows[i - 1][0]
            and sum(x is not None for x in rows[i - 1]) >= 2
            and sum(isinstance(x, (float, int)) for x in rows[i + 1]) >= len(leaf) / 2
            and all(
                x is None or isinstance(x, int) and 1000 <= x <= 9999 for x in leaf[1:]
            )
            and sum(x is not None for x in leaf) >= 2
        ):
            parent = None
            labels = [str(rows[i - 1][0])]
            for x, child in zip(rows[i - 1][1:], leaf[1:]):
                if x:
                    parent = str(x)
                if not parent or (not x and child is None):
                    break
                labels.append(parent if child is None else f"{parent} / {child}")
            if len(set(labels)) == len(leaf):
                return i, labels
        if (
            len(leaf) < 4
            or leaf[0]
            or not all(isinstance(x, str) and x.strip() for x in leaf[1:])
        ):
            continue
        if len(set(leaf[1:])) == len(leaf) - 1:
            continue
        if sum(isinstance(x, (float, int)) for x in rows[i + 1]) < len(leaf) / 2:
            continue
        start = i
        while start and sum(x is not None for x in rows[start - 1]) > 1:
            start -= 1
        if start == i or not rows[start][0]:
            continue
        parents = [""] * (i - start)
        names = [str(rows[start][0])]
        for j, child in enumerate(leaf[1:], 1):
            for depth, tier in enumerate(rows[start:i]):
                if tier[j] is not None:
                    parents[depth:] = [str(tier[j])] + [""] * (len(parents) - depth - 1)
            names.append(" / ".join(x for x in [*parents, child] if x))
        if len(set(names)) == len(names):
            return i, names
    return None


def read(path: Path, encoding="utf-8-sig", errors="strict"):
    ext = path.suffix.lower()
    title = path.stem
    blocks = []
    notes = []
    if ext in (".xlsx", ".docx"):
        with zipfile.ZipFile(path) as z:
            if (
                len(z.infolist()) > 5000
                or sum(i.file_size for i in z.infolist()) > 128 * 1024**2
            ):
                raise ValueError("Office archive exceeds local extraction limit")
    if ext in (".csv", ".tsv"):
        with path.open(encoding=encoding, errors=errors, newline="") as stream:
            blocks = [
                table_block(
                    csv.reader(
                        stream, delimiter="," if ext == ".csv" else "\t", strict=True
                    ),
                    title,
                )
            ]
    elif ext == ".json":
        obj = json.loads(path.read_text(encoding=encoding, errors=errors))
        blocks = list(json_blocks(obj, title))
    elif ext == ".xlsx":
        from openpyxl import load_workbook
        from openpyxl.styles.numbers import is_datetime

        wb = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        source = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        try:
            for sheet in wb:
                incomplete = set()
                if sheet.max_row and sheet.max_row * (sheet.max_column or 1) > 2000000:
                    raise ValueError("Oversized worksheet")
                rows = []
                line_numbers = []
                for line_no, (row, raw) in enumerate(
                    zip(sheet, source[sheet.title]), 1
                ):
                    vals = []
                    for j, (c, formula) in enumerate(zip(row, raw)):
                        v = c.value
                        if formula.data_type == "f" and v is None:
                            incomplete.add(j)
                            notes.append(
                                f"Uncached formula at {sheet.title}!{formula.coordinate}. Column incomplete."
                            )
                            v = "[uncached formula]"
                        if hasattr(v, "isoformat"):
                            if (
                                hasattr(v, "date")
                                and not any((v.hour, v.minute, v.second, v.microsecond))
                                and is_datetime(c.number_format) == "date"
                            ):
                                v = v.date()
                            v = v.isoformat()
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            fmt = c.number_format or ""
                            sign = re.search("[₹$£€]", fmt.replace("[$-", ""))
                            if "%" in fmt:
                                v = f"{v * 100:g}%"
                            elif sign:
                                v = sign.group() + str(v)
                        vals.append(v)
                    if any(v is not None for v in vals):
                        rows.append(vals)
                        line_numbers.append(line_no)
                if len(rows) > 1:
                    # Formatting applied to unused columns can extend the grid.
                    # Keep leading and interior blanks so cell positions survive.
                    width = max(
                        j + 1
                        for row in rows
                        for j, v in enumerate(row)
                        if v is not None
                    )
                    rows = [row[:width] for row in rows]
                    pivot = _pivot(rows)
                    if pivot:
                        level, head = pivot
                        rows = [head, *rows[level + 1 :]]
                        notes.append(
                            f"Reconstructed grouped headers on {sheet.title}. Confirm the column hierarchy."
                        )
                    # Find a dense, unique textual header after sparse report
                    # titles and blank merged-cell continuations.
                    if (
                        rows
                        and sum(v is not None for v in rows[0]) < len(rows[0]) * 0.55
                    ):
                        for n, row in enumerate(rows[1:50], 1):
                            names = [v for v in row if isinstance(v, str) and v.strip()]
                            if (
                                len(set(names)) >= max(2, len(row) * 0.8)
                                and n + 1 < len(rows)
                                and sum(v is not None for v in rows[n + 1])
                                >= len(names) * 0.75
                            ):
                                notes.append(
                                    f"Skipped {n} preamble rows on {sheet.title}. Check inferred header."
                                )
                                rows = rows[n:]
                                break
                    block = table_block(rows, sheet.title)
                    block.table.incomplete = tuple(sorted(incomplete))
                    block.table.hierarchy = bool(pivot)
                    if len(block.table.rows) == len(rows) - 1:
                        block.table.sheet_rows = tuple(
                            line_numbers[-len(block.table.rows) :]
                        )
                    blocks.append(block)
                else:
                    notes.append(f"Skipped empty or header-only sheet {sheet.title}")
            notes.append(
                "Cached values only. Uncached formulas and merged continuations can be blank."
            )
        finally:
            wb.close()
            source.close()
    elif ext == ".docx":
        from docx import Document
        from docx.table import Table

        section = title
        for item in Document(path).iter_inner_content():
            if isinstance(item, Table):
                blocks.append(
                    table_block([[c.text for c in r.cells] for r in item.rows], section)
                )
            elif item.text.strip():
                heading = item.style.name.startswith(("Heading", "Title"))
                if heading:
                    section = item.text
                blocks.append(Block(item.text, section=section, heading=heading))
        notes.append("Body paragraphs and tables only.")
    else:
        parser = HTML()
        parser.feed(path.read_text(encoding=encoding, errors=errors))
        parser.close()
        parser.flush()
        blocks = parser.blocks
        notes.extend(dict.fromkeys(parser.notes))
    from .quality import problem

    for block in blocks:
        if block.table and (issue := problem(block.table.headers, block.table.rows)):
            notes.append(f"Degraded table in {block.section}: {issue}")
            if ext == ".xlsx" and block.table.sheet_rows:
                # Keep worksheet coordinates for address-only reads. Never
                # bind inferred columns or treat this as a trusted schema.
                block.table.inferred = True
            else:
                block.kind = "text"
                block.table = None
    if not blocks:
        raise ValueError("No readable records or paragraphs")
    return (
        blocks,
        {
            "title": next((b.text for b in blocks if b.heading), title),
            "extraction_notes": notes,
        },
        "\n\n".join(b.text for b in blocks),
    )
