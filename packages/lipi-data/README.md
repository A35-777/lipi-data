# lipi-data (Gen 4 — v4.0.0)

Advanced, 100% offline, zero-LLM cross-language retrieval, variable-script NLP, SQL-like CSV analytics, PDF/folder ingestion with SHA-256 caching, and structured answer composition — powered by `lipi-lid` and `lipi-data-mini`.

## Install

```bash
pip install lipi-data
```

## Optional Translation Dependencies (`y/n` Prompt)

Run the interactive installer anytime to choose `y` or `n` for optional `indic-transliteration` + `argostranslate` (and an optional Hindi→English offline Argos pack):

```bash
lipi-data setup
```

*(On first interactive CLI run, `lipi-data` also prompts once with `[y/N]` and saves your preference.)*

## Quick Start

```python
import lipi_data

# 1. Cross-language & variable-script search
res = lipi_data.search("Kal kitne bags nikle?", script="auto")
print(res.answer.headline)     # -> 420 bags
print(res.answer.explanation)  # -> Total 420 bags dispatched across 3 trucks...

# 2. Ingest your own PDF / CSV / TXT / folder
engine = lipi_data.LipiData()
engine.add_file("invoices.csv")
print(engine.search("Total amount where days_overdue > 0").answer.headline)
print(engine.search("amount by customer").answer.format_table())
```
