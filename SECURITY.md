# Security Policy

## Reporting a Vulnerability

Please open a private security advisory on GitHub at:
https://github.com/A35-777/lipi-data/security/advisories/new

## Security Design

- **Offline-first:** Runtime indexing, retrieval, table execution, and extractive QA run with `local_files_only=True` and `trust_remote_code=False`.
- **Safe XML parsing:** Uses `defusedxml` for DOCX/XLSX archives.
- **No generative code execution:** Table calculations execute through deterministic, typed operations — never `eval()`.
