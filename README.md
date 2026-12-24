# Lipi Data — Gen 4 Family (`lipi-data-mini` · `lipi-data` · `lipi-data-turbo`)

**Offline-first, on-device cross-language retrieval, document intelligence, and tabular analytics for Indian languages + English enterprise documents — powered by [`lipi-lid`](https://github.com/A35-777/lipi).**

Ask questions in **Hindi, Hinglish, Tamil, Telugu, Kannada, Malayalam, Bengali, Gujarati, Punjabi, or English** (including messy WhatsApp/SMS typos and OCR-noisy PDFs) over English business documents, CSVs, and ledgers — with **no API keys, no cloud calls, and no LLM-generated answers in the core retrieval workflow**.

---

## Gen 4 Model Family

> **Benchmark context:** the retrieval figures below come from the repository's small, 15-query normalized test set. They are useful for comparing these tiers on that test set, not a claim of general or independently verified accuracy.

| Package | Version | PyPI Install | Wheel Size | Index RAM | Messy OCR (15q, norm.) | Avg Latency (CPU) | Best For |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`lipi-data-mini`** | `4.0.2` | `pip install lipi-data-mini` | **23.47 KB** | **342.3 KB** | **13/15 (86.7%)** | **0.80 ms** | Edge devices, tiny footprint, fast keyword/SMS QA |
| **`lipi-data`** | `4.0.1` | `pip install lipi-data` | **26.96 KB** | **711.2 KB** | **15/15 (100.0%)** | **0.83 ms** | Phonetic/consonant recovery, SQL-like CSV analytics, rich composer |
| **`lipi-data-turbo`** | `4.0.1` | `pip install lipi-data-turbo` | **36.40 KB** | **1,107.3 KB** | **15/15 (100.0%)** | **1.08 ms** | Flagship hybrid BM25 + NumPy LSA/SVD + RRF, Knowledge Graph, Auto-JOIN, Verifier & Document Intelligence |

*(Core wheels exclude shared dependencies `lipi-lid` v2.0.2 ~9.66 MB int8 weights and `numpy` ~31 MB. Optional `argostranslate` extras stay out of default installs and can be toggled via `lipi-data setup` / `lipi-data-turbo setup`.)*

> **Note on OCR:** None of the `lipi-data` tiers perform visual *image-to-text* OCR (like Tesseract or Vision LLMs). They specialize in **post-OCR noisy text cleanup, cross-language retrieval, and grounded extractive QA**.

---

## Repository Structure

```text
lipi-data/
├── packages/
│   ├── lipi-data-mini/    # Gen 4 Mini (v4.0.2)
│   ├── lipi-data/         # Gen 4 Base (v4.0.1)
│   └── lipi-data-turbo/   # Gen 4 Flagship Turbo (v4.0.1)
├── tests/
│   └── test_gen4_suite.py # 19-test offline regression suite (zero network)
├── studio/
│   ├── gen4_studio.py     # Native Windows x64 Desktop Studio (all 3 tiers side-by-side)
│   └── LipiGen4Studio.spec
├── benchmarks/
│   ├── benchmark_family.py
│   └── benchmark_gen4_report.json
├── web/
│   └── index.html         # Client-side browser demo (PDF/TXT upload)
├── LICENSE                # Apache License 2.0
└── README.md
```

---

## Quick Start

### Python API

```python
# 1. Mini (fastest & lightest)
from lipi_data_mini import LipiDataMini
mini = LipiDataMini()
print(mini.search("Kal kitne bags nikle?").answer.headline)  # -> 420 bags

# 2. Base (phonetic + SQL-like CSV analytics + rich composer)
from lipi_data import LipiData
base = LipiData()
print(base.search("pichla mnth ka khrch??").answer.headline)  # -> ₹4,86,200

# 3. Turbo (flagship hybrid RRF + verifier + Document Intelligence)
from lipi_data_turbo import LipiDataTurbo
turbo = LipiDataTurbo()
res = turbo.search("shree tradrs ka inv 882 kitna pendng h")
print(res.answer.headline, "|", res.verification.label)
```

### Run the Offline Regression Test Suite

```bash
python tests/test_gen4_suite.py
```

### Run the 3-Tier Benchmark

```bash
python benchmarks/benchmark_family.py
```

### Run the Desktop Studio (`LipiGen4Studio`)

```bash
python studio/gen4_studio.py
```

Compare **`MINI 4.0.2`**, **`BASE 4.0.1`**, and **`TURBO 4.0.1`** side-by-side on your own PDF, TXT, or CSV files — plus inspect Turbo's **Document Intelligence Report** (TextRank summary, embedded table extraction, risks & alerts) and run the **48-query Benchmark Suite**.

---

## Related Links

- **Live Web Demo:** https://lipi-data.pages.dev
- **`lipi` / `lipi-lid` (language & code-mix detector):** https://github.com/A35-777/lipi
- **Hugging Face Weights:** https://huggingface.co/A35-777/Lipi_AI
- **PyPI:** `lipi-data-mini` · `lipi-data` · `lipi-data-turbo`

---

## License

Apache License 2.0 — Copyright 2026 Arin Goel (`A35-777`). See [LICENSE](LICENSE) for full terms.
