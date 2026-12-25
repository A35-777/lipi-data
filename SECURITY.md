# Security Policy

## Supported Versions

| Package | Version | Supported |
| --- | --- | --- |
| `lipi-data-mini` | `4.1.0` | Yes |
| `lipi-data` | `4.1.0` | Yes |
| `lipi-data-turbo` | `4.1.0` | Yes |

## Local-First & Privacy Guarantees

- **No LLM / No Cloud Telemetry:** All three Python packages run 100% locally and never upload user documents to external services.
- **Opt-In Disk Caching:** Plaintext document chunk caching (`~/.lipi_data_index_cache.json`) is **disabled by default** (`use_cache=False`). Pass `use_cache=True` or `--use-cache` to opt in, and call `engine.clear_cache()` or `--clear-cache` to delete cached chunks from disk.
- **File Ingestion Limits:** `load_file` enforces an explicit allowlist (`.pdf`, `.txt`, `.md`, `.csv`, `.json`) and a 50 MB per-file size limit, rejecting empty or malformed inputs safely.
- **Web Demo PDF Parsing:** The browser demo at `https://lipi-data.pages.dev` uses `pdf.js 4.8.69` (`>= 4.2.67`, patched against CVE-2024-4367) with `isEvalSupported: false` and processes all uploaded files solely in browser memory.

## Reporting a Vulnerability

Please report security issues privately by opening a security advisory on `https://github.com/A35-777/lipi-data/security/advisories/new` or emailing `toaringoel@gmail.com`.
