# Lipi Data Gen 4 Reliability Release Notes

**Packages:**
- `lipi-data-mini` **`4.0.2`** (patch over PyPI `4.0.1`)
- `lipi-data` **`4.0.1`** (patch over PyPI `4.0.0`)
- `lipi-data-turbo` **`4.0.1`** (patch over PyPI `4.0.0`)

**License:** Apache License 2.0  
**Live Demo:** https://lipi-data.pages.dev

## Key Reliability & Correctness Fixes (Zero New Dependencies, Zero Model Bloat)

### `lipi-data-mini` (`4.0.2`)
- **Tokenizer & Stemmer:** Split underscores cleanly (`revenue_usd`, `days_overdue`); stopped Romanized Dravidian 2-char suffixes (`-ge`, `-il`, `-la`, `-ki`, `-ku`, `-lu`) from corrupting English words (`detail`, `email`, `april`, `damage`, `change`, `formula`, `package`, `average`, `charge`).
- **Script Detection & IDs:** Added IAST diacritic detection (`āīūṛṣṇṭḍśṁḥ`); tightened `_ID_RE` to avoid treating hyphenated prose (`non-profit`, `follow-up`) as entity IDs.
- **Retrieval & Abstention:** Short-circuited empty queries before invoking `lipi-lid`; prevented zero-overlap documents from receiving false category/time/negation boosts.
- **Extraction & Tables:** Added `EUR`/`€`/`GBP`/`£` parsing, protected common abbreviations (`Dr.`, `Mr.`, `Mrs.`, `Rs.`, `Ltd.`, `Pvt.`) in sentence splitting, stripped UTF-8 BOM from CSV headers, added `COUNT` support, and added `--version` CLI flag.

### `lipi-data` (`4.0.1`)
- **Ingestion & Cleanup:** Fixed `\bINR\s*` corrupting `"inroad"` → `"₹oad"`; added `utf-8-sig` BOM handling for Excel CSVs; added explicit `ValueError` handling on corrupted PDF/JSON files; added `IndexCache.invalidate()`; replaced prior chunks on duplicate `add_file()`.
- **Analytics & Phonetics:** Fixed numeric `WHERE` filters for commas/currency (`amount >= ₹1,50,000`) and multiple clauses; switched entity filters to word-boundary regex (`"inv"` no longer matches `"inventory"`); added Indian-English `X-wise` / `X wise` `GROUP BY`; preserved decimal dots (`3.5%`) and underscores (`days_overdue`) in `normalize_messy_query`; stopped deleting `"fast"` and `"urgent"`.
- **Composer & Script Bridge:** Preserved currency symbols (`$`, `€`, `£`, `₹`) and same-category preference in `compare` queries; separated `TRANSLITERATION_SCRIPTS` honestly from detection-only scripts (Perso-Arabic, Shahmukhi, Ol Chiki).
- **Packaging:** Stripped accidental UTF-8 BOMs from all `pyproject.toml` files; aligned dependency to `lipi-data-mini>=4.0.2`; added `--version` CLI flag.

### `lipi-data-turbo` (`4.0.1`)
- **Multi-Table Auto-JOIN:** Fixed duplicate right-table join-key financial double-counting guard with explicit explanation note; fixed colliding non-key column rename (`{right}_{col}`); skipped blank join keys.
- **Verifier & Multi-Hop:** Currency/comma-normalized exact-span grounding (`₹1,40,000` matches raw `INR 140000`); `net_cash` now abstains with `CONFLICT` on ambiguous conflicting current-month expense records; honest `compound` query verification status.
- **Performance & Memory:** Replaced deep `asdict()` copy on LRU cache hits with `dataclasses.replace()`; empty-query short-circuit; duplicate `add_file()` replacement; aligned dependencies to `lipi-data>=4.0.1` and `lipi-data-mini>=4.0.2`; added `--version` CLI flag.

## Verification & Hardware Footprint
- **Automated Offline Suite:** `19/19` tests passing in `0.99s` (`python tests/test_gen4_suite.py`).
- **Package Validation:** `6/6` wheels & sdists passed `twine check`.
- **Shared Dependencies (Unchanged):** `lipi-lid==2.0.2` (9.77 MB), `numpy==2.5.5`, `pypdf==7.4.2`.
- **Core Wheel Sizes:** `mini` `23.47 KB` < `base` `26.96 KB` < `turbo` `36.40 KB`.
- **Index RAM:** `mini` `342.3 KB` < `base` `711.2 KB` < `turbo` `1,107.3 KB`.
- **Messy OCR (15q, normalized):** `mini` `13/15 (86.7%)`, `base` `15/15 (100.0%)`, `turbo` `15/15 (100.0%)`.
