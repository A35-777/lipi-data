# Lipi Data Gen 4.1 — v4.1.1 Release Notes

**Release Date:** 2026-12-25  
**Identity:** Lipi Data **Gen 4.1** (evolution of Gen 4, not Gen 5)  
**Packages:** `lipi-data-mini==4.1.1`, `lipi-data==4.1.1`, `lipi-data-turbo==4.1.1`

## Architectural Evolution (Zero LLM, 100% Offline)

1. **Shared Knowledge Fabric (`lipi_data_mini.fabric`):**
   - `schema.py`: Typed shared representations (`DocumentRecord`, `StructuredFact`, `EntityNode`, `RelationEdge`, `TemporalEvent`, `EvidenceRef`, `Claim`, `Contradiction`, `QueryIR`, `InvestigationStep`, `InvestigationTrace`, `FabricAnswer`).
   - `perception.py`: Structural reconstruction extracting headings, embedded pipe tables, currency-normalized monetary facts, quantities, statuses, driver/owner attributions, dates, identifiers, entities, and character-offset provenance spans.
   - `knowledge_fabric.py`: Unified fact store, entity registry & alias resolver (with strict numeric ID isolation so `INV-999` never fuzzy-matches `INV-882`), graph index (`neighbors()`), temporal event ordering, and missing-field gap auditing (`corpus_gaps()`).
   - `query_compiler.py`: Compiles English, Hindi, Hinglish, and regional-script queries into typed `QueryIR` (`goal`, `answer_type`, `required_ids`, `required_entities`, `time_period`, `numeric_predicate`, `aggregation`, `group_by_hint`).
   - `verifier.py`: Independent evidence-first verification (`VERIFIED | SUPPORTED_INCOMPLETE | CONFLICT | FOUND_IN_SOURCE | ABSTAIN`) and tagged + metadata-free contradiction detection (`detect_fabric_contradictions`).
2. **Base Specialized Reasoners (`lipi_data.reasoners`):**
   - Added `LipiData.fabric` and `LipiData.investigate(query)` routing to `reason_contradictions`, `reason_gaps`, `reason_timeline`, `reason_summary`, `reason_entity_facts`, and `reason_math_over_facts`.
3. **Turbo Adaptive Bounded Investigator (`lipi_data_turbo.investigator`):**
   - Added `LipiDataTurbo.fabric` and `LipiDataTurbo.investigate(query)` executing a bounded, reproducible investigation loop: `compile_ir` → plan → `hybrid_search_and_qa` → `check_contradictions` → optional single-pass `revise_plan` → independent `verify_claim`, returning a `FabricAnswer` with full `InvestigationTrace`.
4. **Backward Compatibility & Performance:**
   - All existing public APIs (`search()`, `MiniResponse`, `LipiDataResponse`, `TurboResponse`, CLI commands) remain unchanged.
   - `KnowledgeFabric` builds lazily so baseline index RAM is unchanged (`388.5 KB` / `782.7 KB` / `1,177.5 KB`).
   - **35/35 offline tests passing** (`19` regression + `9` held-out/adversarial with `0/32` FP + `7` Gen 4.1 Cognitive Fabric tests).
