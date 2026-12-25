# Lipi Data Gen 4 — v4.1.0 Release Notes

**Release Date:** 2026-12-25  
**Packages:** `lipi-data-mini==4.1.0`, `lipi-data==4.1.0`, `lipi-data-turbo==4.1.0`

## Highlights

- **Custom Document Schema Normalization (`normalize_document`):** Passing `docs=` in the `sample_docs.json` schema (`summary`, `details`, `metrics` without `text`) now works cleanly across all three tiers (`Mini`, `Base`, `Turbo`) with automatic category and time-bucket inference.
- **Hard Constraint Validation & Honest Abstention:** Added `QueryConstraints` extraction (`required_ids`, `required_entities`, `required_years`, `required_months`, `has_negation`, `answer_type`) and strict attribute/entity grounding. Out-of-scope, unknown-company, missing-ID, wrong-period, and ambiguous single-token queries abstain cleanly (`0` false positives across 32 held-out adversarial queries).
- **Typed Answer Extraction (`who` / `where` / `why` / `money` / `quantity` / `date`):** Removed the raw-passage-as-headline fallback for typed queries; when a typed value cannot be extracted, the engine abstains and surfaces `closest_passage`.
- **Metadata-Free Conflict Detection:** Base and Turbo now detect conflicting financial figures across untagged documents even when `category` or `time_bucket` metadata is missing, surfacing `CONFLICT` instead of `VERIFIED`.
- **CSV & One-to-Many JOIN Fixes:** Fixed `"last year"` misinterpretation as `MIN` (abstains when table has no date column), added exclusion filters (`not from` / `excluding`), reported skipped invalid/empty rows, included entity names in `MAX`/`MIN` headlines, and aggregated one-to-many right-side numeric columns in `MultiTableEngine` without silent key drops or double-counting.
- **Security & Privacy Hardening:** Plaintext disk caching is now opt-in (`use_cache=False` default) with `clear_cache()` / `--clear-cache`, 50 MB ingestion size caps, and `pdf.js 4.8.69` (`isEvalSupported: false`) in the web demo.
- **CI & Verification:** Added GitHub Actions CI (`ubuntu-latest` & `windows-latest`, Python 3.9–3.12) and `tests/test_heldout_and_adversarial.py`.
