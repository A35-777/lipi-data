# lipi-data-turbo (Gen 4 Flagship — v4.0.0)

Flagship 100% offline, zero-LLM cross-language retrieval, reasoning & analytics engine:
- **3-Signal Hybrid Retrieval:** Inverted BM25 + Pure-NumPy Subword **LSA/SVD Dense Vectors** + optional `intfloat/multilingual-e5-small`, fused via **Reciprocal Rank Fusion (RRF)**
- **Cross-Document Entity Knowledge Graph:** 360° Entity Dossiers (`--dossier "Resin-B"`) & Chronological Timeline (`--timeline`)
- **Multi-Table Relational CSV Auto-JOIN:** Automatically detects shared keys (`customer`, `sku`, `invoice_id`) and executes `LEFT JOIN` + `SUM`/`MAX`/`MIN`/`AVG`/`COUNT`/`WHERE`/`GROUP BY`
- **Multi-Hop Query Planner:** Compound multi-part queries (`and`/`aur`), comparisons (`% delta`), and cross-doc formulas (`net cashflow`)
- **Exact-Span Fact Verifier & Conflict Detector:** Flags conflicting numbers across document versions instead of silently guessing
- **LRU Query Cache** + **Batch Search API** + interactive **`[y/N]` setup** (`lipi-data-turbo setup`)

## Install

```bash
pip install lipi-data-turbo
```
