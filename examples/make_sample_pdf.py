"""Generate the bundled sample PDF ``docs/post-office-savings-schemes.pdf``.

Pure standard library (no reportlab/fpdf): a tiny PDF 1.4 writer with
Helvetica text and ruled tables, so the repository needs no binary tooling to
regenerate the two-page fixture::

    python examples/make_sample_pdf.py
"""

from __future__ import annotations

import zlib
from pathlib import Path

PAGE_W, PAGE_H = 612, 792
LEFT, RIGHT = 50, 562


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap(text: str, max_chars: int):
    words = str(text).split()
    lines, cur = [], ""
    for word in words:
        cand = (cur + " " + word).strip()
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


class Page:
    def __init__(self):
        self.parts = []
        self.y = PAGE_H - 55

    def heading(self, text, size=16):
        self.parts.append(
            f"BT /F2 {size} Tf 1 0 0 1 {LEFT} {self.y:.1f} Tm ({_esc(text)}) Tj ET"
        )
        self.y -= size * 1.65

    def para(self, text, size=11, width=512, leading=None, gap=8):
        leading = leading or size * 1.45
        max_chars = int(width / (size * 0.49))
        for line in _wrap(text, max_chars):
            self.parts.append(
                f"BT /F1 {size} Tf 1 0 0 1 {LEFT} {self.y:.1f} Tm ({_esc(line)}) Tj ET"
            )
            self.y -= leading
        self.y -= gap

    def table(self, headers, rows, widths, size=10, pad=5):
        xs = [LEFT]
        for w in widths:
            xs.append(xs[-1] + w)

        def wrap_cell(text, width):
            max_chars = max(4, int((width - 2 * pad) / (size * 0.49)))
            return _wrap(text, max_chars)

        wrapped_headers = [wrap_cell(h, widths[i]) for i, h in enumerate(headers)]
        wrapped_rows = [
            [wrap_cell(row[i], widths[i]) for i in range(len(headers))] for row in rows
        ]

        def row_height(cells):
            return max(len(c) for c in cells) * (size * 1.28) + 2 * pad

        total_h = row_height(wrapped_headers) + sum(row_height(r) for r in wrapped_rows)
        top = self.y
        bottom = top - total_h
        if bottom < 40:
            raise ValueError(f"table does not fit: needs {total_h:.1f}, y={self.y:.1f}")

        y_positions = [top]
        y = top
        for cells in [wrapped_headers] + wrapped_rows:
            y -= row_height(cells)
            y_positions.append(y)

        self.parts.append("0.8 w")
        for yy in y_positions:
            self.parts.append(f"{LEFT} {yy:.2f} m {xs[-1]} {yy:.2f} l S")
        for xx in xs:
            self.parts.append(f"{xx} {top:.2f} m {xx} {bottom:.2f} l S")

        self.parts.append(f"0.5 g {LEFT} {y_positions[1]:.2f} {widths[0] + widths[1] + widths[2] + widths[3]} {y_positions[0] - y_positions[1]:.2f} re f 0 g")
        for r, cells in enumerate([wrapped_headers] + wrapped_rows):
            row_top = y_positions[r]
            font = "F2" if r == 0 else "F1"
            for c, lines in enumerate(cells):
                tx = xs[c] + pad
                ty = row_top - pad - size * 0.92
                for line in lines:
                    self.parts.append(
                        f"BT /{font} {size} Tf 1 0 0 1 {tx:.1f} {ty:.1f} Tm ({_esc(line)}) Tj ET"
                    )
                    ty -= size * 1.28
        self.y = bottom - 16
        return total_h

    def content(self) -> bytes:
        return ("\n".join(self.parts) + "\n").encode("latin-1")


def build_pdf(pages) -> bytes:
    objects: list[bytes] = [b"", b""]  # catalog, pages

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    page_nums = []
    for pg in pages:
        comp = zlib.compress(pg.content())
        cnum = add(
            b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(comp)
            + comp
            + b"\nendstream"
        )
        page = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
            f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> >> /Contents {cnum} 0 R >>"
        ).encode("ascii")
        page_nums.append(add(page))
    kids = " ".join(f"{n} 0 R" for n in page_nums)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_nums)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def sample_pages():
    page1 = Page()
    page1.heading("Sukanya Samriddhi Yojana, Kisan Vikas Patra and MIS: Rates and Maturity", size=15)
    page1.para(
        "The Department of Posts small savings schemes include the Sukanya Samriddhi Yojana "
        "(SSY), the Kisan Vikas Patra (KVP) and the Post Office Monthly Income Scheme (MIS). "
        "The table below lists the interest rate, tenure or maturity period, and minimum deposit "
        "for each scheme for the quarter ending 31 December 2026.",
        size=10.5,
    )
    page1.table(
        ["Scheme", "Interest rate", "Tenure / maturity", "Minimum deposit"],
        [
            ["Sukanya Samriddhi Yojana (SSY)", "8.2% per year", "21 years from opening", "Rs 250"],
            ["Kisan Vikas Patra (KVP)", "7.5% per year", "115 months (9 years 7 months)", "Rs 1,000"],
            ["Post Office Monthly Income Scheme (MIS)", "7.4% per year", "5 years", "Rs 1,000"],
            ["15-Year Public Provident Fund (PPF, post office)", "7.1% per year", "15 years", "Rs 500"],
        ],
        [190, 92, 140, 90],
    )
    page1.para(
        "A Sukanya Samriddhi account can be opened by a parent or guardian for a girl child below "
        "the age of 10. A minimum deposit of Rs 250 must be made every financial year, up to a "
        "maximum of Rs 1.5 lakh per year. Kisan Vikas Patra doubles the invested amount on maturity "
        "after 115 months. The Monthly Income Scheme pays interest every month and matures after five years.",
        size=10.5,
    )

    page2 = Page()
    page2.heading("Premature Closure, Deposits and Tax Rules", size=14)
    page2.para(
        "Premature closure of a Sukanya Samriddhi account is allowed only after the girl turns 18 "
        "for higher education or for her marriage. If the account is not closed, it matures 21 years "
        "after opening. A Kisan Vikas Patra can be closed prematurely after two years and six months "
        "from the date of deposit. The Post Office Monthly Income Scheme can be closed after one year, "
        "with interest deducted if closed before maturity.",
        size=10.5,
    )
    page2.para(
        "Deposits in the Sukanya Samriddhi Yojana and the 15-Year Public Provident Fund qualify for "
        "deduction under Section 80C of the Income Tax Act within the overall limit of Rs 1.5 lakh per "
        "year. Interest on Kisan Vikas Patra is taxable. Interest credited to a Sukanya Samriddhi "
        "account is exempt from income tax, and the maturity amount is also tax-free.",
        size=10.5,
    )
    page2.para(
        "Accounts can be opened at any post office or authorised bank branch. Customers need to submit "
        "the account opening form, proof of identity such as an Aadhaar card, proof of address, a "
        "passport-size photograph of the account holder or guardian and, for SSY, the birth certificate "
        "of the girl child. Nominations are allowed at the time of opening or later.",
        size=10.5,
    )
    return [page1, page2]


def main() -> None:
    out = Path(__file__).resolve().parent / "docs" / "post-office-savings-schemes.pdf"
    data = build_pdf(sample_pages())
    out.write_bytes(data)
    print(f"wrote {out} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
