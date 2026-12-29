<div align="center">

<img src="assets/banner.svg" alt="Lipi Data Gen 4.5 — Offline Multilingual Document Intelligence" width="100%" />

<br />

[![PyPI](https://img.shields.io/pypi/v/lipi-data?color=f59e0b&label=PyPI&style=for-the-badge)](https://pypi.org/project/lipi-data/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-22d3ee?style=for-the-badge&logo=python&logoColor=white)](https://pypi.org/project/lipi-data/)
[![License](https://img.shields.io/badge/License-Apache_2.0-34d399?style=for-the-badge)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/A35-777/lipi-data/ci.yml?style=for-the-badge&label=CI)](https://github.com/A35-777/lipi-data/actions)
[![Live Demo](https://img.shields.io/badge/Live_Demo-lipi--data.pages.dev-f97316?style=for-the-badge)](https://lipi-data.pages.dev/)

<p>
  <strong>One unified engine.</strong> Former <code>lipi-data-mini</code> and <code>lipi-data-turbo</code> tiers are retired into <strong>Lipi Data Gen 4.5</strong> —<br />
  offline hybrid retrieval, <strong>deterministic verified table math</strong>, conflict detection, and extractive QA over real messy files.
</p>

<a href="#-quick-start">Quick Start</a> •
<a href="#-how-gen-45-thinks">Architecture</a> •
<a href="#-independent-benchmarks">Benchmarks</a> •
<a href="#-honest-limitations">Limitations</a> •
<a href="https://lipi-data.pages.dev/">Website</a>

</div>

---

## Why Gen 4.5?

Most local RAG tools either **hallucinate numbers** through a quantized LLM or **collapse** when a PDF has two columns, an Excel sheet has uncached formulas, or a user asks in Hinglish, Hindi, Tamil, Bengali, Telugu, Marathi, Gujarati, Kannada, or Malayalam.

**Lipi Data Gen 4.5 takes a different path — zero generative LLM, zero cloud calls:**

- **Deterministic math that actually verifies:** sums, averages, min/max, counts, and row lookups return `verified=True` **with exact source coordinates** (sheet, row, column, page). Mixed currencies, uncached formulas, and contradictory documents are **refused or flagged**, never guessed.
- **Cross-script without translation APIs:** powered by [`lipi-lid`](https://github.com/A35-777/lipi) + `intfloat/multilingual-e5-small` + transliteration bridges so native scripts, romanized queries, and code-mixing land in one shared vector space.
- **Grounded extractive reader:** uses `deepset/xlm-roberta-base-squad2` strictly offline (`local_files_only=True`, `trust_remote_code=False`) returning verbatim spans with character offsets — never free-generating tokens.
- **100% air-gapped at runtime:** every query and index operation runs with **0 network attempts** on CPU.

---

## ⚡ Quick Start

```bash
pip install lipi-data
```

### Offline Model Setup (one-time)

Core package weights are **not** bundled in the wheel to keep installs fast and lightweight. For full offline operation:

```bash
# 1. Fetch the E5 embedding model once
lipi-data download-model

# 2. Point to local model directories (zero network calls afterward)
export LIPI_DATA_MODEL=/path/to/multilingual-e5-small
export LIPI_DATA_READER=/path/to/xlm-roberta-base-squad2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### Python API

```python
from lipi_data import Retriever

r = Retriever()
r.add_file("quarterly_ledger.xlsx")
r.add_file("policy_rev2.pdf")
r.add_file("dispatch_notes.docx")

# Deterministic table calculation -> verified=True with cell coordinates
res = r.search("Total net payout where Branch = Jaipur")
print(res.answer.direct_answer, "| verified:", res.answer.verified)

# Cross-language query over English documents -> zero translation API
hi = r.search("UPI किस वर्ष लॉन्च हुआ था?")
print(hi.answer.direct_answer, "| status:", hi.answer.status)

r.close()
```

### CLI

```bash
# Index a folder (PDF, DOCX, XLSX, CSV, TSV, JSON, HTML, TXT, MD)
lipi-data index ./docs -i library --json

# Ask a question with verified answer + citations
lipi-data ask "Count rows where Continent = Europe" -i library --json
```

<details>
<summary><b>Supported file formats & safety checks</b></summary>

| Format | What Gen 4.5 Extracts | Built-in Safeguards |
| :--- | :--- | :--- |
| **PDF** | Text, geometric 2-column splitting, embedded tables | Page citations, gutter-width guard against slicing titles |
| **XLSX** | Sheets, headers, rows, original cell coordinates | Refuses uncached formulas; warns on import |
| **CSV / TSV** | Clean + messy ledgers, summary-row exclusion | Refuses mixed currencies; separates reversals & `N/A` |
| **JSON** | Root object fields, escaped nested paths, array tables | Exact extractive object lookups (no schema flattening loss) |
| **HTML** | Wikipedia-style tables, headings, prose sections | Ignores unrelated measure columns during `COUNT(*)` |
| **DOCX / TXT / MD** | Prose sections, tables, corrigenda/notices | Detects multi-document conflicts & agreeing duplicates |

</details>

---

## 🧠 How Gen 4.5 Thinks

```mermaid
flowchart LR
    Q["Query<br/>(22 Indic langs · Hinglish · EN)"] --> LID["lipi-lid + Transliteration<br/>Script & code-mix analysis"]
    LID --> RET["Hybrid Retrieval<br/>E5-small Dense + BM25 + RRF"]
    RET --> PLAN["Query Planner<br/>Intent · Filters · Units · Negation"]
    PLAN -->|"Math / Lookup / Filter"| TBL["Deterministic Table Engine<br/>Exact coordinates & conflict check"]
    PLAN -->|"Nested Object / Key"| OBJ["Object Path Binder<br/>Escaped JSON scalar lookup"]
    PLAN -->|"Prose / PDF / HTML"| QA["Extractive Reader<br/>XLM-R SQuAD2 (offline CPU)"]
    TBL --> OUT{"Safety Gate"}
    OBJ --> OUT
    QA --> OUT
    OUT -->|"Exact cell/calc"| V["verified = True<br/>Answer + cell trace"]
    OUT -->|"Grounded span"| E["extractive<br/>Verbatim span + offsets"]
    OUT -->|"Conflict / Uncached / Ambiguous"| A["Abstain / Flag<br/>Never hallucinate"]
```

---

## 📊 Independent Benchmarks

Evaluated **strictly offline** (socket/DNS blocked, zero network calls) on Intel Core i5-1135G7 CPU (4C/8T) using exact direct-answer matching — *information buried in summaries is never counted as a hit*.

### Independent Evolution Across Versions

| Benchmark Suite | Legacy Audit (`0.4.0`) | Prior RC (`0.5.0`) | `0.5.2` | **Gen 4.5 (`4.5.0`)* ** |
| :--- | :---: | :---: | :---: | :---: |
| **`blind100`** (fresh unseen docs, 9 langs) | — | — | 78/100 (78.0%) | **78/100 (79/100 adj.†)** |
| ↳ Real `verified=True` errors | — | — | 1/33† | **0/32†** |
| ↳ Conflicts / Agreements / Negatives | — | — | 6/6 · 4/4 · 20/20 | **6/6 · 4/4 · 20/20** |
| ↳ Hit@1 / Hit@5 / MRR@5 | — | — | 88/88 · 88/88 · 1.00 | **88/88 · 88/88 · 1.00** |
| **`holdout234`** (unseen multilingual) | — | 126/234 (53.9%) | 145/234 (62.0%) | **145/234 (62.0%)** |
| ↳ Runtime `TypeError` crashes | — | — | 7 | **0** |
| ↳ Hit@5 / MRR@5 / `verified=True` errors | — | 181/192 · 0.921 · 0/54 | 184/192 · 0.938 · 0/54 | **191/192 · 0.949 · 0/54** |
| **`audit360`** (regression, 15 lang groups) | 70/360 (19.4%) | 291/360 (80.8%) | 282/360 (78.3%‡) | **282/360 (78.3%‡)** |
| ↳ `verified=True` errors / Runtime errors | 12/46 / — | 0/124 / — | 0/124 / 0 | **0/124 / 0** |
| **Offline `pytest` suite** | 271 | — | 348 | **352/352** |

<details>
<summary><b>Notes on scoring transparency (click to read)</b></summary>

- *Gen 4.5 (`4.5.0`) is the rebranded, Apache-2.0 release of our audited `0.5.3` engine with unified `lipi_data` namespace, `LIPI_DATA_*` env vars, and local-cache reader fallback.
- †On `blind100`, the single remaining raw flag is case `[37]` (`Count rows where Continent = Europe`): `gapminder_2007_subset.csv` genuinely contains **4** Europe rows (France, Germany, Italy, United Kingdom), so `"4"` is correct (test-label typo). Raw counts remain unmodified.
- ‡Compared to `0.5.0`'s `291/360`, 10 of the 11 strict diffs are verbatim word-form numerals returned to preserve original source offsets (e.g., `"six"` vs `"6"`, `"eight times a year"` vs `"8"`).
- Median CPU latency: **67–83 ms** (`audit360` / `blind100`); p95 ~0.7–1.4 s; peak working set ~3.0 GB RAM with E5 + XLM-R loaded.

</details>

### `blind100` Category Highlights

| Category | Strict Score | Notes |
| :--- | :---: | :--- |
| Nested JSON (`sklearn_repo.json`) | **10/10 (100%)** | Root fields + escaped nested paths |
| Excel XLSX (`hub_logistics.xlsx`) | **8/8 (100%)** | Coordinates preserved, formulas guarded |
| Cross-Doc Conflicts & Agreements | **10/10 (100%)** | `6/6` conflicts flagged · `4/4` agreements passed |
| Negative / Ambiguous / Missing | **12/12 (100%)** | Zero hallucinations |
| Technical Prose TXT | **9/10 (90%)** | `-18 °C`, `42 ms`, `61 dB`, discontinued modes |
| Indic Multilingual (8 langs + Hinglish) | **8/10 (80%)** | `bn`/`gu`/`kn`/`mr`/`ta`/`te` `1/1`, `hi` `3/4` |
| Messy Ledger CSV | **6/10 (60%)** | Safely refused mixed USD/INR totals |
| Academic 2-Col PDF (`RoBERTa`) | **2/10 (20%)** | `10/10` Hit@1 — known XLM-R-base ceiling |

---

## ⚠️ Honest Limitations

- **Free-form prose ceiling:** `deepset/xlm-roberta-base-squad2` (~278M params, English SQuAD2 fine-tuned) limits extractive accuracy on complex native-script Indic questions and dense academic PDFs (such as `RoBERTa`). It does **not** translate or synthesize essays.
- **No OCR:** Scanned image-only PDFs and legacy non-Unicode fonts (e.g., Kruti Dev) need external OCR first.
- **No uncached Excel formula evaluation:** Formula cells without cached values are refused rather than guessed.
- **No generative chat:** Every answer is either a deterministic table result, a JSON scalar lookup, a verbatim extractive span, or an explicit abstention.
- **Memory footprint:** Peak RAM is ~3 GB when both E5 and XLM-R are loaded on CPU.

---

## 🔄 Migrating from `lipi-data` 4.1 / `mini` / `turbo`

`lipi-data-mini` and `lipi-data-turbo` are **retired** and consolidated into the single **`lipi-data`** package (`4.5.0`).

```python
# Before (Gen 4.1)
from lipi_data import LipiData

# Now (Gen 4.5)
from lipi_data import Retriever
r = Retriever()
r.add_file("docs/report.pdf")
print(r.search("Total payout?").answer.direct_answer)
```

---

## 📜 Licenses & Attribution

- **Source code:** [Apache License 2.0](LICENSE) — © Arin Goel
- **Reader weights (`deepset/xlm-roberta-base-squad2`):** [Creative Commons Attribution 4.0 (CC-BY-4.0)](READER_LICENSE.md) — weights unmodified
- **Embedding weights (`intfloat/multilingual-e5-small`):** MIT License
- **Third-party notices:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

<div align="center">
  <br />
  <sub>Built in India by <a href="https://github.com/A35-777">Arin Goel</a> • Powered by <a href="https://github.com/A35-777/lipi">lipi-lid</a> • <a href="https://lipi-data.pages.dev/">lipi-data.pages.dev</a></sub>
</div>
