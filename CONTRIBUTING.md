# Contributing to Lipi Data

Thank you for helping improve offline multilingual document intelligence!

## Development Setup

```bash
git clone https://github.com/A35-777/lipi-data.git
cd lipi-data
python -m pip install -e ".[dev]"
```

## Guidelines

1. **Zero network at runtime:** Any retrieval, ingestion, table, or QA code must pass with socket/DNS disabled (`local_files_only=True`).
2. **Never trade honesty for accuracy:** Prefer explicit abstention (`insufficient_evidence`, `ambiguous_question`, `conflicting_evidence`, `unsupported_operation`) over guessing.
3. **No benchmark hardcoding:** Fix structural classes of bugs, not specific query strings or document names.
4. **Run checks before opening a PR:**
   ```bash
   pytest -q
   python -m build
   twine check dist/*
   ```
