"""
Comprehensive Offline Regression Test Suite for Lipi Data Gen 4 Family:
  - lipi-data-mini  4.0.2
  - lipi-data       4.0.1
  - lipi-data-turbo 4.0.1

Zero internet required. Validates exact expected values across every subsystem.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lipi_data import (
    AdvancedTableAnalyzer,
    IndexCache,
    LipiData,
    ScriptBridge,
    clean_messy_text,
    normalize_messy_query,
)
from lipi_data import __version__ as BASE_VERSION
from lipi_data.script_bridge import TRANSLITERATION_SCRIPTS
from lipi_data_mini import LipiDataMini, __version__ as MINI_VERSION
from lipi_data_mini.analyzer import _parse_number, split_sentences
from lipi_data_mini.nlp import detect_scripts, strip_agglutinative_suffix, tokenize
from lipi_data_turbo import LipiDataTurbo, __version__ as TURBO_VERSION
from lipi_data_turbo.doc_intelligence import analyze_document
from lipi_data_turbo.flagship_nlp import extract_semantic_signals
from lipi_data_turbo.joins import MultiTableEngine
from lipi_data_turbo.verifier import verify_answer


class TestVersioningAndNLP(unittest.TestCase):
    def test_versions_aligned(self) -> None:
        self.assertEqual(MINI_VERSION, "4.0.2")
        self.assertEqual(BASE_VERSION, "4.0.1")
        self.assertEqual(TURBO_VERSION, "4.0.1")

    def test_tokenize_splits_underscores(self) -> None:
        self.assertEqual(tokenize("revenue_usd unit_price"), ["revenue", "usd", "unit", "price"])
        self.assertIn("खर्च", tokenize("पिछले महीने का खर्च"))

    def test_ascii_stemming_never_corrupts_english(self) -> None:
        for word in ["detail", "email", "april", "damage", "change", "formula", "package", "average", "charge", "retail"]:
            self.assertEqual(strip_agglutinative_suffix(word), word, f"Corrupted '{word}'")
        self.assertEqual(strip_agglutinative_suffix("units"), "unit")
        self.assertEqual(strip_agglutinative_suffix("trucks"), "truck")
        self.assertEqual(strip_agglutinative_suffix("parties"), "party")

    def test_script_detection_all_advertised(self) -> None:
        cases = [
            ("पिछले महीने", "devanagari"),
            ("গত মাসের", "bengali"),
            ("ਪਿਛਲੇ ਮਹੀਨੇ", "gurmukhi"),
            ("ગયા મહિને", "gujarati"),
            ("ଗତ ମାସ", "odia"),
            ("கடந்த மாதம்", "tamil"),
            ("గత నెల", "telugu"),
            ("ಕಳೆದ ತಿಂಗಳು", "kannada"),
            ("കഴിഞ്ഞ മാസം", "malayalam"),
            ("پچھلے مہینے", "perso_arabic"),
            ("ᱥᱟᱱᱛᱟᱲᱤ", "ol_chiki"),
            ("śrī nāmaḥ", "iast"),
            ("kal kitne bags", "latin"),
        ]
        for text, expected in cases:
            self.assertIn(expected, detect_scripts(text), f"Failed detecting {expected} for {text!r}")

    def test_script_bridge_honesty(self) -> None:
        self.assertNotIn("perso_arabic", TRANSLITERATION_SCRIPTS)
        self.assertNotIn("shahmukhi", TRANSLITERATION_SCRIPTS)
        self.assertNotIn("ol_chiki", TRANSLITERATION_SCRIPTS)
        sb = ScriptBridge()
        # Unsupported conversion gracefully returns input unchanged
        self.assertEqual(sb.convert("hello", target_script="ol_chiki"), "hello")

    def test_phonetic_normalizer_preserves_decimals_underscores_and_keywords(self) -> None:
        self.assertIn("3.5", normalize_messy_query("growth 3.5%"))
        self.assertIn("days_overdue", normalize_messy_query("days_overdue > 30"))
        self.assertIn("fast", normalize_messy_query("Fast Logistics invoice").lower())
        self.assertIn("urgent", normalize_messy_query("urgent alert").lower())
        self.assertIn("inv-882", normalize_messy_query("inv 882 pending"))


class TestIngestionAndCleanup(unittest.TestCase):
    def test_inr_does_not_corrupt_inroad(self) -> None:
        cleaned = clean_messy_text("The inroad repair cost INR 140000 and Rs . 4 , 86 , 200.")
        self.assertIn("inroad", cleaned.lower())
        self.assertNotIn("₹oad", cleaned)
        self.assertIn("₹1,40,000", cleaned)
        self.assertIn("₹4,86,200", cleaned)

    def test_hyphen_wrap_and_abbreviations(self) -> None:
        sents = split_sentences("Dr. Sharma confirmed dis-\npatched 420 bags. Rs. 2,45,000 is due.")
        self.assertTrue(any("dispatched" in s for s in sents))
        self.assertFalse(any(s.strip() in ("Dr.", "Rs.") for s in sents))

    def test_parse_number_all_currencies(self) -> None:
        self.assertEqual(_parse_number("₹1,40,000"), 140000.0)
        self.assertEqual(_parse_number("€2,500.50"), 2500.5)
        self.assertEqual(_parse_number("£999"), 999.0)
        self.assertEqual(_parse_number("USD 1,200"), 1200.0)

    def test_corrupted_files_and_cache_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            bad_json = p / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            bad_pdf = p / "bad.pdf"
            bad_pdf.write_bytes(b"NOT_A_REAL_PDF")
            txt = p / "memo.txt"
            txt.write_text("Total dispatched 512 bags from Jaipur.", encoding="utf-8")

            cache = IndexCache(cache_path=p / "cache.json")
            eng = LipiData(docs=[], use_lid=False, use_cache=False)
            eng.cache = cache

            with self.assertRaises(ValueError):
                eng.add_file(bad_json)
            with self.assertRaises(ValueError):
                eng.add_file(bad_pdf)

            # First load -> cache miss
            r1 = eng.add_file(txt)
            self.assertFalse(r1["cached"])
            self.assertEqual(len(eng.docs), 1)

            # Duplicate load -> cache hit & NO duplicate doc
            r2 = eng.add_file(txt)
            self.assertTrue(r2["cached"])
            self.assertEqual(len(eng.docs), 1)

            # Modified file -> cache invalidated
            txt.write_text("Total dispatched 777 bags from Jaipur.", encoding="utf-8")
            r3 = eng.add_file(txt)
            self.assertFalse(r3["cached"])
            self.assertEqual(len(eng.docs), 1)
            self.assertIn("777 bags", eng.docs[0]["text"])


class TestAllThreeRetrievalAndAbstention(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mini = LipiDataMini()
        cls.base = LipiData()
        cls.turbo = LipiDataTurbo()

    def test_empty_and_unrelated_queries_abstain(self) -> None:
        for eng in (self.mini, self.base, self.turbo):
            r_empty = eng.search("   ")
            self.assertFalse(r_empty.answer.found)
            r_mars = eng.search("What is the weather on Mars?")
            self.assertFalse(r_mars.answer.found)

    def test_generic_stopword_does_not_boost_random_doc(self) -> None:
        # "nahi" alone with no topic must not return a fake hit from +4.0 outstanding boost
        r = self.mini.search("nahi")
        self.assertFalse(r.answer.found)

    def test_multilingual_core_queries(self) -> None:
        checks = [
            ("Kal kitne bags nikle?", "420 bags"),
            ("Kitna maal bacha hai?", "1,845 units"),
            ("Payment abhi tak nahi aaya", "₹6,42,500"),
            ("Pichle mahine ka kharcha", "₹4,86,200"),
            ("Shree Traders ka kitna payment baaki hai?", "₹2,45,000"),
            ("Polymer Resin-B stock kitna bacha hai?", "65 bags"),
            ("poona maasam selavugal evlo?", "₹4,86,200"),
            ("ಕಳೆದ ತಿಂಗಳು ಖರ್ಚು ಎಷ್ಟು?", "₹4,86,200"),
            ("గత నెల ఖర్చులు ఎంత?", "₹4,86,200"),
        ]
        for eng in (self.mini, self.base, self.turbo):
            for q, expected in checks:
                res = eng.search(q)
                self.assertTrue(res.answer.found, f"{eng.__class__.__name__} failed found for {q!r}")
                self.assertIn(expected.lower(), res.answer.headline.lower(), f"{eng.__class__.__name__} got {res.answer.headline!r} for {q!r}")


class TestCSVAndAutoJoin(unittest.TestCase):
    def test_bom_csv_filters_and_indian_wise_groupby(self) -> None:
        csv_data = (
            "\ufeffinvoice_id,customer,city,amount,days_overdue\n"
            "INV-1,Shree Traders,Delhi,245000,42\n"
            "INV-2,Apex Infra,Delhi,120000,0\n"
            "INV-3,Bharat Builders,Mumbai,140000,33\n"
        )
        ta = AdvancedTableAnalyzer(csv_data, name="invoices.csv")
        self.assertEqual(ta.columns[0], "invoice_id")

        nlp = LipiDataMini(docs=[], use_lid=False).nlp
        # Word-boundary check: "inventory" must NOT match "INV"
        rows_inv, _ = ta._apply_filters("inventory status")
        self.assertEqual(len(rows_inv), 3)

        # Numeric filter with ₹ and commas
        rows_big, _ = ta._apply_filters("amount >= ₹1,50,000")
        self.assertEqual(len(rows_big), 1)
        self.assertEqual(rows_big[0]["customer"], "Shree Traders")

        # City-wise GROUP BY
        res = ta.answer(nlp.parse("total amount city wise"))
        self.assertIsNotNone(res)
        self.assertEqual(res.operation, "GROUP BY city")
        self.assertEqual(res.headline, "Delhi: 365,000")

    def test_auto_join_collision_and_double_counting_guard(self) -> None:
        mte = MultiTableEngine()
        mte.add_table(
            "invoice_id,customer,status,amount\n"
            "INV-1,Shree,open,200000\n"
            "INV-2,Bharat,open,100000\n",
            name="invoices.csv",
        )
        # Right table intentionally has duplicate 'Shree' key + colliding 'status' column + blank key
        mte.add_table(
            "customer,city,status\n"
            "Shree,Delhi,vip\n"
            "Shree,Noida,duplicate\n"
            ",Nowhere,blank\n"
            "Bharat,Mumbai,regular\n",
            name="customers.csv",
        )
        nlp = LipiDataMini(docs=[], use_lid=False).nlp
        res = mte.answer(nlp.parse("total amount by city"))
        self.assertIsNotNone(res)
        # Must NOT double-count Shree's 200,000!
        self.assertEqual(res.rows[0]["city"], "Delhi")
        self.assertEqual(res.rows[0]["amount"], 200000.0)
        self.assertIn("double-counting", res.explanation)


class TestTurboFlagshipSubsystems(unittest.TestCase):
    def test_verifier_normalizes_currency_grounding(self) -> None:
        hits = [(18.0, ["bharat"], {"id": "D1", "title": "Invoices", "text": "Bharat Builders INR 140000 overdue."})]
        rep = verify_answer("₹1,40,000", True, 18.0, hits, "money")
        self.assertTrue(rep.grounded)
        self.assertEqual(rep.label, "VERIFIED")

    def test_net_cash_conflict_abstains(self) -> None:
        conflict_docs = [
            {"id": "REC-1", "title": "Recent Payments Received", "category": "receivables", "time_bucket": "recent", "text": "₹4,15,000 collected."},
            {"id": "EXP-V1", "title": "Current Month Expenses", "category": "expenses", "time_bucket": "current_month", "text": "Spend ₹3,72,800."},
            {"id": "EXP-V2", "title": "Current Month Expenses", "category": "expenses", "time_bucket": "current_month", "text": "Spend ₹3,99,000."},
        ]
        eng = LipiDataTurbo(docs=conflict_docs, use_lid=False)
        res = eng.search("What is our net cash position?")
        self.assertFalse(res.answer.found)
        self.assertEqual(res.verification.label, "CONFLICT")

    def test_lru_cache_conversation_and_doc_intel(self) -> None:
        eng = LipiDataTurbo(use_lid=False)
        r1 = eng.search("Kal kitne bags nikle?")
        self.assertFalse(r1.cache_hit)
        r2 = eng.search("Kal kitne bags nikle?")
        self.assertTrue(r2.cache_hit)
        self.assertEqual(r1.answer.headline, r2.answer.headline)

        # Multi-turn follow-up
        eng.reset_conversation()
        t1 = eng.ask("Shree Traders ka kitna payment baaki hai?")
        self.assertIn("2,45,000", t1.answer.headline)
        t2 = eng.ask("kitne din overdue hai?")
        self.assertIn("42 days", t2.answer.headline.lower())
        t3 = eng.ask("aur Bharat Builders ka?")
        self.assertIn("1,40,000", t3.answer.headline)

        # Document intelligence
        rep = analyze_document(
            "D1",
            "Q4 Report",
            "# Summary\nTotal revenue was ₹10,00,000.\nInvoice INV-99 is 45 days overdue.\nItem | Qty\nCement | 100\n",
        )
        self.assertEqual(rep.doc_type, "invoice_receivables")
        self.assertEqual(len(rep.embedded_tables_csv), 1)
        self.assertTrue(rep.risks_and_alerts)

        # Semantic signals
        sig = extract_semantic_signals("expenses above ₹50,000 not paid")
        self.assertTrue(sig.has_negation)
        self.assertEqual(sig.numeric_filter, {"op": ">", "value": 50000.0})

    def test_cli_version_smoke(self) -> None:
        for mod, expected in [
            ("lipi_data_mini.cli", "4.0.2"),
            ("lipi_data.cli", "4.0.1"),
            ("lipi_data_turbo.cli", "4.0.1"),
        ]:
            proc = subprocess.run(
                [sys.executable, "-c", f"import sys; sys.argv=['cli','--version']; from {mod} import main; main()"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(expected, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
