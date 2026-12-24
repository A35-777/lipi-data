# lipi-data-mini (Gen 4)

Ultra-light, fast, variable-script offline cross-language retrieval and deterministic extractive QA — powered by `lipi-lid` and `numpy` only (zero LLMs, zero cloud APIs, zero heavy translation packages).

## Install

```bash
pip install lipi-data-mini
```

## Quick Start

```python
import lipi_data_mini as ldm

res = ldm.search("Kal kitne bags nikle?", script="auto")
print(res.answer.headline)      # -> 420 bags
print(res.answer.explanation)   # -> Total 420 bags dispatched across 3 trucks...
print(res.total_latency_ms)     # -> ~2 ms
```
