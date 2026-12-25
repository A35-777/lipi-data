"""
Comprehensive Test Suite for Lipi Data Gen 4.1 Cognitive Execution Architecture (v4.1.1):
  - Document Perception & Structural Reconstruction (tables, headings, facts, provenance)
  - Unified Knowledge Fabric (entity resolution, ID isolation, graph traversal, temporal events)
  - Query IR Compiler (goals, numeric predicates, aggregations, multilingual scripts)
  - Base Reasoners (contradiction, gap audit, timeline, summary, entity facts, fact math)
  - Turbo Adaptive Investigation Loop (trace reproducibility, counterexample check, abstention)
100% offline — zero LLMs, zero network calls.
"""

from __future__ import annotations

import unittest

from lipi_data import LipiData, __version__ as BASE_VERSION
from lipi_data_mini import (
    KnowledgeFabric,
    LipiDataMini,
    __version__ as MINI_VERSION,
    compile_query_ir,
    perceive_document,
)
from lipi_data_turbo import LipiDataTurbo, __version__ as TURBO_VERSION


CORPUS = [
    {
        "id": "INV-901",
        "title": "Invoice 901 — Deccan Polymers (Jan 2025)",
        "date": "2025-01-10",
        "category": "receivables",
        "time_bucket": "previous_month",
        "text": (
            "# Billing Details\n"
            "Issued invoice INV-901 to Deccan Polymers on 10 Jan 2025 for 200 drums of Resin.\n"
            "Total billed amount is ₹8,40,000. Payment status is overdue by 18 days.\n"
            "Driver: Vikram Rao delivered to Hyderabad Depot.\n"
            "Item | Qty\n"
            "Resin | 200"
        ),
    },
    {
        "id": "INV-902",
        "title": "Invoice 902 — Coastal Cement (Feb 2025)",
        "date": "2025-02-05",
        "category": "sales_billing",
        "time_bucket": "current_month",
        "text": (
            "Issued invoice INV-902 to Coastal Cement on 05 Feb 2025 for 500 bags of OPC Cement. "
            "Total billed amount is ₹2,15,000. Payment received via RTGS."
        ),
    },
    {
        "id": "EXP-901",
        "title": "Monthly Expenses — Jan 2025",
        "category": "purchases_expenses",
        "time_bucket": "previous_month",
        "text": "Total operating expenses for January 2025 were ₹3,50,000.",
    },
    {
        "id": "UNTAGGED-A",
        "title": "Audit Draft Report Q1",
        "text": "Total Q1 revenue reported was ₹4,00,000.",
    },
    {
        "id": "UNTAGGED-B",
        "title": "Audit Final Report Q1",
        "text": "Total Q1 revenue reported was ₹9,50,000.",
    },
]


class TestGen41CognitiveFabric(unittest.TestCase):
    def test_versions_are_411(self) -> None:
        self.assertEqual(MINI_VERSION, "4.1.1")
        self.assertEqual(BASE_VERSION, "4.1.1")
        self.assertEqual(TURBO_VERSION, "4.1.1")

    def test_perception_reconstructs_structure_and_provenance(self) -> None:
        rec = perceive_document(CORPUS[0])
        self.assertEqual(rec.doc_id, "INV-901")
        self.assertIn("INV-901", rec.identifiers)
        self.assertTrue(rec.embedded_tables_csv)
        self.assertTrue(any(f.fact_type == "money" and f.value_num == 840000.0 for f in rec.facts))
        self.assertTrue(any(f.fact_type == "attribution" and f.predicate == "driver" and "Vikram Rao" in f.value_raw for f in rec.facts))
        self.assertTrue(all(f.evidence is not None and f.evidence.doc_id == "INV-901" for f in rec.facts))

    def test_knowledge_fabric_entity_resolution_and_id_isolation(self) -> None:
        kf = KnowledgeFabric()
        kf.build(CORPUS)
        stat = kf.summary()
        self.assertEqual(stat["documents"], len(CORPUS))
        self.assertGreater(stat["facts"], 0)
        self.assertGreater(stat["edges"], 0)

        # Fuzzy entity match works for names
        node = kf.resolve_entity("Deccan Polymer")
        self.assertIsNotNone(node)
        self.assertEqual(node.canonical_name, "Deccan Polymers")

        # Numeric IDs MUST NOT fuzzy-match different IDs
        self.assertIsNone(kf.resolve_entity("INV-999"))
        self.assertIsNotNone(kf.resolve_entity("inv 901"))

        # Graph traversal returns linked document node
        nb = kf.neighbors(node.entity_id, hops=1)
        self.assertIn("INV-901", nb)

    def test_query_ir_compiler_goals_and_predicates(self) -> None:
        ir_conf = compile_query_ir("Find contradictions or inconsistencies in these reports")
        self.assertEqual(ir_conf.goal, "contradiction")

        ir_gap = compile_query_ir("What missing info or gaps exist in these files?")
        self.assertEqual(ir_gap.goal, "missing_info")

        ir_pred = compile_query_ir("Show invoices above ₹50,000 group by customer")
        self.assertEqual(ir_pred.numeric_predicate, {"op": ">", "value": 50000.0})
        self.assertEqual(ir_pred.aggregation, "group_by")
        self.assertEqual(ir_pred.group_by_hint, "customer")

        ir_hi = compile_query_ir("Pichle mahine ka kharcha kitna tha?")
        self.assertEqual(ir_hi.answer_type, "money")
        self.assertEqual(ir_hi.time_period, "previous_month")

    def test_mini_exposes_fabric(self) -> None:
        mini = LipiDataMini(docs=CORPUS, use_lid=False)
        self.assertEqual(mini.fabric.summary()["documents"], len(CORPUS))
        self.assertTrue(mini.search("What is the billed amount for INV-901?").answer.found)

    def test_base_investigate_contradictions_gaps_timeline_summary(self) -> None:
        base = LipiData(docs=CORPUS, use_lid=False)

        c_ans = base.investigate("Find contradictions in these reports")
        self.assertEqual(c_ans.verification_label, "CONFLICT")
        self.assertTrue(c_ans.contradictions)

        g_ans = base.investigate("What missing info exists in these records?")
        self.assertTrue(g_ans.found)
        self.assertTrue(g_ans.missing_information)

        t_ans = base.investigate("Show chronological timeline of events")
        self.assertTrue(t_ans.found)
        self.assertTrue(t_ans.rows)

        s_ans = base.investigate("Summarize the financial position")
        self.assertTrue(s_ans.found)
        self.assertEqual(s_ans.verification_label, "CONFLICT")

    def test_turbo_adaptive_investigator_trace_and_abstention(self) -> None:
        turbo = LipiDataTurbo(docs=CORPUS, use_lid=False)

        # Answerable query produces verified answer + reproducible trace
        ans_ok = turbo.investigate("What is the billed amount for INV-901?")
        self.assertTrue(ans_ok.found)
        self.assertIn("8,40,000", ans_ok.headline)
        self.assertIsNotNone(ans_ok.trace)
        self.assertTrue(ans_ok.trace.counterexamples_checked)
        self.assertIn("compile_ir", ans_ok.trace.operations_executed)
        self.assertIn("check_contradictions", ans_ok.trace.operations_executed)

        # Unanswerable query abstains with trace
        ans_abs = turbo.investigate("What is the billed amount for INV-999?")
        self.assertFalse(ans_abs.found)
        self.assertEqual(ans_abs.verification_label, "ABSTAIN")
        self.assertEqual(ans_abs.confidence, 0.0)
        self.assertIsNotNone(ans_abs.trace)

        # Untagged contradiction query flags CONFLICT
        ans_conf = turbo.investigate("What was total Q1 revenue?")
        self.assertEqual(ans_conf.verification_label, "CONFLICT")
        self.assertTrue(ans_conf.contradictions)


if __name__ == "__main__":
    unittest.main(verbosity=2)
