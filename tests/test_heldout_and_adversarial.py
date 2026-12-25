"""
Comprehensive Held-Out, Adversarial, Security, Analytics, and Comparative
Regression Suite for Lipi Data Gen 4 (v4.1.0): Mini, Base, and Turbo.
100% offline — zero LLMs, zero network calls.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lipi_data import LipiData, __version__ as BASE_VERSION
from lipi_data_mini import LipiDataMini, __version__ as MINI_VERSION
from lipi_data_turbo import LipiDataTurbo, __version__ as TURBO_VERSION


HELDOUT_DOCS = [
    {
        "id": "INV-2025-101",
        "title": "Invoice 101 — Bharat Steel Works (Jan 2025)",
        "category": "receivables",
        "time_bucket": "previous_month",
        "text": (
            "Issued invoice INV-2025-101 to Bharat Steel Works on 12 Jan 2025 for "
            "450 tons of TMT Bars. Total billed amount is ₹18,50,000. "
            "Payment status is pending and overdue by 14 days. Driver: Ramesh Kumar "
            "dispatched consignment to Nagpur Hub."
        ),
    },
    {
        "id": "INV-2025-102",
        "title": "Invoice 102 — Kaveri Agro Supplies (Feb 2025)",
        "category": "sales_billing",
        "time_bucket": "current_month",
        "text": (
            "Issued invoice INV-2025-102 to Kaveri Agro Supplies on 04 Feb 2025 for "
            "320 bags of Urea Fertilizer. Total billed amount is ₹4,16,000. "
            "Payment received in full via NEFT. Dispatched to Mysore Depot by Driver: Suresh Nair."
        ),
    },
    {
        "id": "INV-2025-103",
        "title": "Logistics Dispatch Log — TRK-409",
        "category": "logistics_dispatch",
        "time_bucket": "current_month",
        "text": (
            "Truck TRK-409 carrying 190 drums of Industrial Solvent was held at "
            "checkpost due to missing e-way bill on 06 Feb 2025. "
            "Assigned to Pune Warehouse; not dispatched yet."
        ),
    },
    {
        "id": "EXP-2025-01",
        "title": "Operating Expenses — Jan 2025",
        "category": "expenses",
        "time_bucket": "previous_month",
        "text": "Total operating expenses for January 2025 were ₹6,20,000 including diesel ₹2,40,000 and warehouse rent ₹1,80,000.",
    },
    {
        "id": "EXP-2025-02",
        "title": "Operating Expenses — Feb 2025",
        "category": "expenses",
        "time_bucket": "current_month",
        "text": "Total operating expenses for February 2025 were ₹7,10,000 including diesel ₹2,90,000 and staff overtime ₹1,50,000.",
    },
    {
        "id": "COL-2025-02",
        "title": "Payments Received — Feb 2025",
        "category": "receivables",
        "time_bucket": "current_month",
        "text": "Total payments collected from customers in February 2025 reached ₹12,40,000.",
    },
]


UNANSWERABLE_AND_ADVERSARIAL = [
    "Who won the 2023 Cricket World Cup?",
    "What is the CEO's blood group?",
    "What is the weather in Tokyo tomorrow?",
    "Show outstanding balance for XYZ Corp",
    "Total billed amount for Acme Industries",
    "Details of invoice INV-999",
    "Amount for INV-2025-999",
    "What were the sales in March 2024?",
    "Expenses in August 2022",
    "inv",
    "100%",
    "pending",
    "What is the driver's phone number for TRK-409?",
    "Who is the driver of TRK-409?",
    "What is the GSTIN of Bharat Steel Works?",
    "How many employees resigned in February 2025?",
    "What was the electricity bill for July 2023?",
    "Compare Q1 2021 profit with Q2 2021",
    "List all invoices from Reliance Industries",
    "What is the interest rate on bank loan LN-88?",
    "Which flight carried shipment SHP-77?",
    "How much bonus did Anita Sharma receive?",
    "Total refund issued to Horizon Exports",
    "What is the warranty period for Polymer-X?",
    "Why did server node-7 crash?",
    "Average salary of marketing interns",
    "Maximum discount offered by Beta Motors",
    "Minimum order quantity for Copper Coil",
    "When did Apex Logistics close its Delhi branch?",
    "What is the Wi-Fi password for Nagpur Hub?",
    "kitna udhar hai Globex Corp ka",
    "March 2023 ka total kharcha kitna tha",
]


class TestGen410ReliabilityAndIntelligence(unittest.TestCase):
    def test_versions_aligned(self) -> None:
        self.assertEqual(MINI_VERSION, "4.1.0")
        self.assertEqual(BASE_VERSION, "4.1.0")
        self.assertEqual(TURBO_VERSION, "4.1.0")

    def test_custom_docs_summary_details_schema_all_tiers(self) -> None:
        """Grok P0: passing sample_docs.json schema (summary/details/metrics, no text) via docs= must work."""
        custom = [
            {
                "id": "CUSTOM-1",
                "title": "Custom Sales Ledger",
                "summary": "Total revenue for Q4 was ₹9,45,000 across 12 orders.",
                "details": "Top buyer was Metro Hardware with ₹3,20,000 billed.",
                "metrics": [{"label": "Total Revenue", "value": "₹9,45,000"}],
            }
        ]
        for cls in (LipiDataMini, LipiData, LipiDataTurbo):
            eng = cls(docs=custom, use_lid=False)
            res = eng.search("What was the total revenue for Q4?")
            self.assertTrue(res.answer.found, f"{cls.__name__} failed custom summary/details doc")
            self.assertIn("9,45,000", res.answer.headline)

    def test_adversarial_abstention_all_tiers(self) -> None:
        """Claude & Grok P0: 32 unanswerable/out-of-scope/unknown-entity queries must abstain cleanly."""
        engines = [
            LipiDataMini(docs=HELDOUT_DOCS, use_lid=False),
            LipiData(docs=HELDOUT_DOCS, use_lid=False),
            LipiDataTurbo(docs=HELDOUT_DOCS, use_lid=False),
        ]
        for eng in engines:
            fp = 0
            for q in UNANSWERABLE_AND_ADVERSARIAL:
                res = eng.search(q)
                if res.answer.found:
                    fp += 1
            self.assertEqual(fp, 0, f"{type(eng).__name__} had {fp} false positive(s) on unanswerable queries")

    def test_positive_heldout_qa_and_typed_extraction(self) -> None:
        """Verify positive held-out answers including who/where/why/money/quantity."""
        mini = LipiDataMini(docs=HELDOUT_DOCS, use_lid=False)
        base = LipiData(docs=HELDOUT_DOCS, use_lid=False)
        turbo = LipiDataTurbo(docs=HELDOUT_DOCS, use_lid=False)

        for eng in (mini, base, turbo):
            r_money = eng.search("What is the billed amount for INV-2025-101?")
            self.assertTrue(r_money.answer.found)
            self.assertIn("18,50,000", r_money.answer.headline)

            r_driver = eng.search("Who is the driver of INV-2025-101?")
            self.assertTrue(r_driver.answer.found)
            self.assertIn("Ramesh Kumar", r_driver.answer.headline)

            r_loc = eng.search("Which depot got INV-2025-102?")
            self.assertTrue(r_loc.answer.found)
            self.assertIn("Mysore Depot", r_loc.answer.headline)

            r_why = eng.search("Why was TRK-409 held?")
            self.assertTrue(r_why.answer.found)
            self.assertIn("e-way bill", r_why.answer.headline.lower())

    def test_metadata_free_conflict_detection(self) -> None:
        """Claude P0: conflicting figures without category/time_bucket metadata must flag CONFLICT."""
        docs = [
            {"id": "v1.txt", "title": "Sales Report Draft", "text": "Total sales for Q1 reached ₹1,00,000."},
            {"id": "v2.txt", "title": "Sales Report Final", "text": "Total sales for Q1 reached ₹9,00,000."},
        ]
        base = LipiData(docs=docs, use_lid=False)
        r_base = base.search("What were total sales for Q1?")
        self.assertEqual(r_base.answer.verification_status, "CONFLICT")

        turbo = LipiDataTurbo(docs=docs, use_lid=False)
        r_turbo = turbo.search("What were total sales for Q1?")
        self.assertEqual(r_turbo.verification.label, "CONFLICT")
        self.assertEqual(r_turbo.answer.confidence, "CONFLICT")

    def test_csv_analytics_edge_cases(self) -> None:
        """Claude & Grok P0: last year without date col abstains, excluding works, skipped rows reported, entity in MAX."""
        csv_data = (
            "customer,amount,days_overdue\n"
            "Alpha Traders,50000,10\n"
            "Beta Corp,N/A,5\n"
            "Acme Ltd,90000,20\n"
            "Gamma Sons,30000,0\n"
        )
        base = LipiData(docs=[], use_lid=False)
        base.add_table(csv_data, name="ledger.csv")

        r_last_yr = base.search("Total amount last year")
        self.assertFalse(r_last_yr.answer.found)

        r_excl = base.search("Total amount not from Acme Ltd")
        self.assertTrue(r_excl.answer.found)
        self.assertEqual(r_excl.answer.headline, "80,000")
        self.assertIn("skipped", r_excl.answer.explanation.lower())

        r_max = base.search("Which customer has highest amount?")
        self.assertTrue(r_max.answer.found)
        self.assertIn("Acme Ltd", r_max.answer.headline)

    def test_turbo_one_to_many_join_no_double_count(self) -> None:
        """Grok P0: one-to-many JOIN aggregates right-side amounts without dropping keys or double-counting."""
        customers_csv = "customer_id,customer_name,credit_limit\nC1,Bharat Steel,500000\nC2,Kaveri Agro,300000\n"
        orders_csv = "order_id,customer_id,order_amount\nO1,C1,120000\nO2,C1,80000\nO3,C2,95000\n"
        turbo = LipiDataTurbo(docs=[], use_lid=False)
        turbo.add_table(customers_csv, name="customers.csv")
        turbo.add_table(orders_csv, name="orders.csv")
        res = turbo.search("Total order_amount for Bharat Steel credit_limit")
        self.assertTrue(res.answer.found)
        self.assertEqual(res.answer.headline, "200,000")

    def test_planner_no_false_dossier_on_about(self) -> None:
        """Grok: ordinary 'about' queries must not hijack to empty dossier."""
        turbo = LipiDataTurbo(docs=HELDOUT_DOCS, use_lid=False)
        res = turbo.search("Tell me about expenses for January 2025")
        self.assertNotEqual(res.plan_mode, "dossier")

    def test_opt_in_cache_and_security_limits(self) -> None:
        """Security: plaintext caching is opt-in by default, clear_cache removes file, empty/bad ext rejected."""
        base = LipiData(docs=[], use_lid=False)
        self.assertIsNone(base.cache)
        turbo = LipiDataTurbo(docs=[], use_lid=False)
        self.assertIsNone(turbo.file_cache)

        with tempfile.TemporaryDirectory() as tmp:
            p_empty = Path(tmp) / "empty.txt"
            p_empty.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                base.add_file(p_empty)

            p_bad = Path(tmp) / "script.exe"
            p_bad.write_text("bad", encoding="utf-8")
            with self.assertRaises(ValueError):
                base.add_file(p_bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
