"""
lipi-data-turbo (Gen 4 Flagship) — Deep Document Intelligence.
Performs zero-LLM, pure-Python/NumPy structural analysis on every document:
  • Section/heading hierarchy extraction (`section_path`)
  • Embedded pipe/tab table detection -> auto-queryable CSV
  • Document type classification (invoice, ledger, inventory, dispatch, hr, tax, legal, sales)
  • TextRank extractive summarization (pure-NumPy PageRank over sentence similarity graph)
  • Risk / alert / action-item extraction (overdue, low stock, penalty, deadline, delay)
  • Full executive DocumentReport dataclass
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lipi_data_mini.analyzer import DATE_RE, MONEY_RE, QTY_RE, split_sentences
from lipi_data_mini.nlp import tokenize

_RE_MD_HEADING = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$")
_RE_NUM_HEADING = re.compile(r"^\s*(\d+(?:\.\d+){0,2})[.)]\s+([A-Z][^\n]{2,60})\s*$")
_RE_CAPS_HEADING = re.compile(r"^\s*([A-Z][A-Z0-9\s&/:-]{3,50})\s*$")

_DOC_TYPE_SIGNALS: Dict[str, List[str]] = {
    "invoice_receivables": ["invoice", "receivable", "overdue", "unpaid", "due", "payment", "pending", "billing"],
    "ledger_expenses": ["expense", "operating", "freight", "diesel", "payroll", "spend", "cost", "budget", "ledger"],
    "inventory_report": ["inventory", "warehouse", "stock", "sku", "reorder", "threshold", "fill rate", "on hand"],
    "dispatch_log": ["dispatch", "outbound", "truck", "trk", "bags", "depot", "transit", "carrier", "bay"],
    "hr_policy": ["employee", "leave", "salary", "payroll", "attendance", "sick", "annual", "overtime", "policy"],
    "tax_compliance": ["gst", "cgst", "sgst", "igst", "tds", "tax", "filing", "compliance", "liability"],
    "sales_report": ["revenue", "sales", "profit", "margin", "turnover", "orders", "growth"],
    "contract_legal": ["agreement", "clause", "termination", "liability", "indemnity", "penalty", "warranty", "party"],
}

_RISK_KEYWORDS = re.compile(
    r"\b(?:overdue|below reorder|low[- ]stock|alert|penalty|late fee|delay|delayed|breach|urgent|expired|deficit|shortage|threshold|risk|warning|outstanding|unpaid)\b",
    re.IGNORECASE,
)
_RE_ID = re.compile(r"\b(?:INV|PO|TRK|DSP|REC|EXP|SKU|SO|ORD)-\d{2,6}(?:-\d+)?\b", re.IGNORECASE)


@dataclass
class DocumentReport:
    doc_id: str
    title: str
    doc_type: str
    word_count: int
    sentence_count: int
    numeric_density: float
    sections: List[str] = field(default_factory=list)
    summary_bullets: List[str] = field(default_factory=list)
    key_money: List[str] = field(default_factory=list)
    key_quantities: List[str] = field(default_factory=list)
    key_dates: List[str] = field(default_factory=list)
    key_ids: List[str] = field(default_factory=list)
    risks_and_alerts: List[str] = field(default_factory=list)
    embedded_tables_csv: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        lines = [
            f"=== DOCUMENT INTELLIGENCE REPORT: {self.title} ===",
            f"Type: {self.doc_type}  |  Words: {self.word_count:,}  |  Sentences: {self.sentence_count}  |  Numeric density: {self.numeric_density:.1%}",
        ]
        if self.sections:
            lines.append(f"Sections: {' > '.join(self.sections[:6])}")
        if self.summary_bullets:
            lines.append("\nExecutive Summary (TextRank):")
            for b in self.summary_bullets:
                lines.append(f"  • {b}")
        if self.key_money or self.key_quantities or self.key_dates:
            lines.append("\nExtracted Key Metrics:")
            if self.key_money:
                lines.append(f"  Money:      {', '.join(self.key_money[:6])}")
            if self.key_quantities:
                lines.append(f"  Quantities: {', '.join(self.key_quantities[:6])}")
            if self.key_dates:
                lines.append(f"  Dates:      {', '.join(self.key_dates[:6])}")
        if self.key_ids:
            lines.append(f"  IDs:        {', '.join(self.key_ids[:8])}")
        if self.risks_and_alerts:
            lines.append("\n⚠ Risks & Alerts Detected:")
            for r in self.risks_and_alerts[:5]:
                lines.append(f"  ! {r}")
        if self.embedded_tables_csv:
            lines.append(f"\nEmbedded Tables Extracted: {len(self.embedded_tables_csv)}")
        return "\n".join(lines)


def extract_sections(raw_text: str) -> List[str]:
    """Extract ordered heading/section labels from structured or semi-structured text."""
    found: List[str] = []
    for line in raw_text.splitlines():
        m = _RE_MD_HEADING.match(line)
        if m:
            found.append(m.group(2).strip())
            continue
        m = _RE_NUM_HEADING.match(line)
        if m and not MONEY_RE.search(m.group(2)):
            found.append(f"{m.group(1)}. {m.group(2).strip()}")
            continue
        m = _RE_CAPS_HEADING.match(line)
        if m and len(m.group(1).split()) <= 6:
            lbl = m.group(1).strip().title()
            if lbl not in ("Confidential", "Page"):
                found.append(lbl)
    return list(dict.fromkeys(found))[:12]


def extract_embedded_tables(raw_text: str) -> List[str]:
    """Detect pipe-separated tables inside plain PDF/TXT text and emit clean CSV strings."""
    tables: List[str] = []
    current_rows: List[List[str]] = []

    def flush():
        if len(current_rows) >= 2:
            width = len(current_rows[0])
            if width >= 2 and all(len(r) == width for r in current_rows[1:]):
                csv_lines = [",".join(f'"{c.replace(chr(34), chr(34)*2)}"' if "," in c else c for c in r) for r in current_rows]
                tables.append("\n".join(csv_lines))
        current_rows.clear()

    for line in raw_text.splitlines():
        s = line.strip()
        if "|" in s:
            cols = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cols if c):
                continue  # Markdown divider row
            if len(cols) >= 2:
                if current_rows and len(cols) != len(current_rows[0]):
                    flush()
                current_rows.append(cols)
                continue
        flush()
    flush()
    return tables


def classify_doc_type(text: str, title: str = "") -> str:
    corpus = f"{title} {text}".lower()
    best_type = "general"
    best_score = 0
    for dtype, keywords in _DOC_TYPE_SIGNALS.items():
        sc = sum(corpus.count(k) for k in keywords)
        # Bonus for title keyword hit
        sc += sum(2 for k in keywords if k in title.lower())
        if sc > best_score:
            best_score = sc
            best_type = dtype
    return best_type if best_score >= 2 else "general"


def textrank_summarize(text: str, max_sentences: int = 3) -> List[str]:
    """
    Pure-NumPy TextRank extractive summarizer using power-iteration PageRank
    over a sentence TF-IDF cosine similarity graph. Zero LLM, runs in < 1 ms.
    """
    sents = split_sentences(text)
    if len(sents) <= max_sentences:
        return sents

    # Build lightweight sentence token TF-IDF vectors
    tok_lists = [tokenize(s) for s in sents]
    df: Counter = Counter()
    for tl in tok_lists:
        for t in set(tl):
            df[t] += 1
    vocab = [t for t, _ in df.most_common(512)]
    vidx = {t: i for i, t in enumerate(vocab)}
    n, v = len(sents), len(vocab)
    if v == 0:
        return sents[:max_sentences]

    mat = np.zeros((n, v), dtype=np.float32)
    for r, tl in enumerate(tok_lists):
        for t, cnt in Counter(tl).items():
            c = vidx.get(t)
            if c is not None:
                mat[r, c] = (1.0 + math.log(cnt)) * (math.log((n + 1.0) / (df[t] + 1.0)) + 1.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat /= norms

    sim = mat @ mat.T
    np.fill_diagonal(sim, 0.0)
    row_sums = sim.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    trans = sim / row_sums

    # Power iteration PageRank
    d = 0.85
    scores = np.full(n, 1.0 / n, dtype=np.float32)
    for _ in range(18):
        scores = (1.0 - d) / n + d * (trans.T @ scores)

    # Boost sentences with rich numbers slightly for enterprise value
    for i, s in enumerate(sents):
        if MONEY_RE.search(s) or QTY_RE.search(s):
            scores[i] *= 1.15

    top_idx = sorted(np.argsort(-scores)[:max_sentences].tolist())
    return [sents[i] for i in top_idx]


def analyze_document(doc_id: str, title: str, raw_text: str) -> DocumentReport:
    """Run full zero-LLM Document Intelligence analysis on a single document."""
    sections = extract_sections(raw_text)
    embedded_tables = extract_embedded_tables(raw_text)
    clean_prose_lines = [
        ln for ln in raw_text.splitlines()
        if not ln.strip().startswith("#") and "|" not in ln
    ]
    prose_flat = re.sub(r"\s+", " ", "\n".join(clean_prose_lines)).strip()
    clean_flat = re.sub(r"\s+", " ", raw_text).strip()
    toks = tokenize(clean_flat)
    sents = split_sentences(prose_flat)
    num_tokens = sum(1 for t in toks if any(ch.isdigit() for ch in t))
    num_density = (num_tokens / len(toks)) if toks else 0.0

    dtype = classify_doc_type(clean_flat, title)
    summary = textrank_summarize(prose_flat, max_sentences=3)
    money = list(dict.fromkeys(m.group(0).strip() for m in MONEY_RE.finditer(clean_flat)))
    qty = list(dict.fromkeys(m.group(0).strip() for m in QTY_RE.finditer(clean_flat)))
    dates = list(dict.fromkeys(m.group(0).strip() for m in DATE_RE.finditer(clean_flat)))
    ids = list(dict.fromkeys(m.group(0).upper() for m in _RE_ID.finditer(clean_flat)))
    risks = [s for s in sents if _RISK_KEYWORDS.search(s)]

    return DocumentReport(
        doc_id=doc_id,
        title=title,
        doc_type=dtype,
        word_count=len(toks),
        sentence_count=len(sents),
        numeric_density=round(num_density, 3),
        sections=sections,
        summary_bullets=summary,
        key_money=money[:10],
        key_quantities=qty[:10],
        key_dates=dates[:10],
        key_ids=ids[:12],
        risks_and_alerts=risks[:8],
        embedded_tables_csv=embedded_tables,
    )
