# Release Notes — Lipi Data Gen 4.5 (`4.5.0`)

**Release Date:** 2026-12-29

## Highlights

- **Single unified package:** `lipi-data-mini` and `lipi-data-turbo` are retired and consolidated into `lipi-data` (`4.5.0`).
- **Offline multilingual engine:** Hybrid E5-small + BM25 + RRF retrieval, deterministic table engine with cell coordinates, nested JSON object path binding, multi-document conflict & agreement detection, and offline XLM-R extractive QA (`local_files_only=True`).
- **Reliability fixes carried in Gen 4.5:**
  - Fixed NumPy 2.x `TypeError` on 1-D `(1,)` similarity scalar conversion in the non-ASCII year-table fallback (`holdout234` runtime errors: `7 → 0`, Hit@5: `184/192 → 191/192`).
  - Added structural measure-column guard preventing year-only `"how many <record>"` queries from executing `COUNT(*)` against numeric measure/volume columns (eliminated the final verified-wrong case on `blind100`: `"1"` → `"over 250 billion"`).
  - Full `lipi_data` / `LIPI_DATA_*` / `lipi-data` namespace unification under **Apache-2.0**.
  - Added local cache fallback (`~/.cache/lipi-data/reader`) and `deepset/xlm-roberta-base-squad2` default reference in `reader.py`.
  - Added PyPI Trusted Publishing (OIDC) GitHub Actions workflow.

## Verification

- Offline `pytest`: **352/352 passed**
- `blind100` (unseen docs, 9 languages): **78/100 raw** (79/100 adjusted for 1 test-label typo), **0/32 real `verified=True` errors**, **6/6 conflicts**, **4/4 agreements**, **20/20 negatives**, **88/88 Hit@1 & Hit@5**, **0 network calls**, **0 crashes**
- `holdout234`: **145/234 (61.97%)**, **0/54 `verified=True` errors**, **191/192 Hit@5**, **0 runtime errors**, **0 network calls**
- `audit360`: **282/360 (78.33%)**, **0/124 `verified=True` errors**, **78/78 negatives**, **12/12 conflicts**, **0 runtime errors**, **0 network calls**
