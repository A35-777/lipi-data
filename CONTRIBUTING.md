# Contributing to Lipi Data

Thank you for contributing to Lipi Data!

## Development Setup

```bash
git clone https://github.com/A35-777/lipi-data.git
cd lipi-data
pip install -e ./packages/lipi-data-mini -e ./packages/lipi-data -e ./packages/lipi-data-turbo
```

## Running Tests

All tests run 100% offline with zero LLM or network dependencies:

```bash
python tests/test_gen4_suite.py
python tests/test_heldout_and_adversarial.py
```

## Architectural Rules

1. **Zero LLM / Offline Core:** Do not introduce generative LLM calls or mandatory cloud APIs.
2. **Evidence-Grounded Answers:** Every answer must trace directly to retrieved source documents or verified deterministic table calculations, and unanswerable queries must abstain cleanly.
3. **Preserve Compatibility:** Keep public APIs (`LipiDataMini`, `LipiData`, `LipiDataTurbo`) and import paths intact across releases.
