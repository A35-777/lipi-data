"""
Lipi Gen-4 Full-Family Studio — Native Windows x64 Desktop App
Supports all three Gen 4 models side-by-side:
  - lipi-data-mini  (v4.0.2) — Lightest & fastest (~22.9 KB wheel, ~0.7 ms)
  - lipi-data       (v4.0.1) — Balanced phonetic + rich composer + SQL-like CSV
  - lipi-data-turbo (v4.0.1) — Flagship hybrid BM25+LSA/RRF + verifier + Document Intelligence

100% Offline, On-Device, Zero LLM, Zero Cloud APIs.
"""

from __future__ import annotations

import ctypes
import gc
import json
import re
import statistics
import sys
import threading
import time
import tracemalloc
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Dict, List, Optional, Tuple

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

from lipi_data import LipiData
from lipi_data_mini import LipiDataMini
from lipi_data_mini.nlp import tokenize
from lipi_data_turbo import LipiDataTurbo

# Palette
BG = "#070C17"
SIDEBAR = "#0B1222"
SURFACE = "#0F172A"
CARD = "#152036"
CARD_HOVER = "#1C2B47"
BORDER = "#24344F"
TEXT = "#F8FAFC"
TEXT_SOFT = "#CBD5E1"
MUTED = "#8B9BB4"
SKY = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
INDIGO = "#818CF8"
ROSE = "#FB7185"
VIOLET = "#A78BFA"

TIER_COLORS = {
    "mini": EMERALD,
    "base": SKY,
    "turbo": VIOLET,
}

PRESETS = [
    ("Hinglish", "Kal kitne bags nikle?"),
    ("Tamil", "poona maasam selavugal evlo?"),
    ("Telugu", "గత నెల ఖర్చులు ఎంత?"),
    ("Kannada", "ಕಳೆದ ತಿಂಗಳು ಖರ್ಚು ಎಷ್ಟು?"),
    ("Entity", "Shree Traders ka kitna payment baaki hai?"),
    ("SMS/Messy", "pichla mnth ka khrch??"),
    ("Compound", "kal kitne bags nikle aur total stock kitna hai?"),
]

CLEAN_BENCH: List[Tuple[str, str, Optional[str], Optional[str], str]] = [
    ("Kal kitne bags nikle?", "hinglish", "DSP-2026-1222", "420 bags", "auto"),
    ("Kitna maal bacha hai?", "hinglish", "INV-2026-1223", "1,845 units", "auto"),
    ("Payment abhi tak nahi aaya", "hinglish", "REC-2026-1223", "₹6,42,500", "auto"),
    ("Pichle mahine ka kharcha", "hinglish", "EXP-2026-1130", "₹4,86,200", "auto"),
    ("kll ktne bages nikle?", "typo", "DSP-2026-1222", "420 bags", "auto"),
    ("kitna mal bachha hai?", "typo", "INV-2026-1223", "1,845 units", "auto"),
    ("paymnt abhi tak nhi aaya", "typo", "REC-2026-1223", "₹6,42,500", "auto"),
    ("pichle mhine ka kharchaa", "typo", "EXP-2026-1130", "₹4,86,200", "auto"),
    ("कल कितने बैग निकले?", "north_east", "DSP-2026-1222", "420 bags", "devanagari"),
    ("पिछले महीने का खर्चा", "north_east", "EXP-2026-1130", "₹4,86,200", "devanagari"),
    ("গত মাসের খরচ", "north_east", "EXP-2026-1130", "₹4,86,200", "bengali"),
    ("ગયા મહિને ખર્ચ", "north_east", "EXP-2026-1130", "₹4,86,200", "gujarati"),
    ("ਪਿਛਲੇ ਮਹੀਨੇ ਖਰਚਾ", "north_east", "EXP-2026-1130", "₹4,86,200", "gurmukhi"),
    ("நேற்று எத்தனை மூட்டைகள் அனுப்பப்பட்டது?", "south_native", "DSP-2026-1222", "420 bags", "tamil"),
    ("கடந்த மாதம் செலவு எவ்வளவு?", "south_native", "EXP-2026-1130", "₹4,86,200", "tamil"),
    ("నిన్న ఎన్ని బస్తాలు పంపారు?", "south_native", "DSP-2026-1222", "420 bags", "telugu"),
    ("గత నెల ఖర్చులు ఎంత?", "south_native", "EXP-2026-1130", "₹4,86,200", "telugu"),
    ("ನಿನ್ನೆ ಎಷ್ಟು ಚೀಲಗಳು ಕಳುಹಿಸಲಾಗಿದೆ?", "south_native", "DSP-2026-1222", "420 bags", "kannada"),
    ("ಕಳೆದ ತಿಂಗಳು ಖರ್ಚು ಎಷ್ಟು?", "south_native", "EXP-2026-1130", "₹4,86,200", "kannada"),
    ("കഴിഞ്ഞ മാസം ചെലവുകൾ എത്ര?", "south_native", "EXP-2026-1130", "₹4,86,200", "malayalam"),
    ("ഇന്നലെ എത്ര ചാക്കുകൾ അയച്ചു?", "south_native", "DSP-2026-1222", "420 bags", "malayalam"),
    ("nethu evlo bags anuppinom?", "south_rom", "DSP-2026-1222", "420 bags", "auto"),
    ("poona maasam selavugal evlo?", "south_rom", "EXP-2026-1130", "₹4,86,200", "auto"),
    ("gata nela kharchulu entha?", "south_rom", "EXP-2026-1130", "₹4,86,200", "auto"),
    ("kaleda tingalu kharchu eshtu?", "south_rom", "EXP-2026-1130", "₹4,86,200", "auto"),
    ("kazhinja maasam chelavukal ethra?", "south_rom", "EXP-2026-1130", "₹4,86,200", "auto"),
    ("कल kitne bags nikle?", "mixed", "DSP-2026-1222", "420 bags", "auto"),
    ("is mahine ka खर्च", "mixed", "EXP-2026-1223", "₹3,72,800", "auto"),
    ("Shree Traders ka kitna payment baaki hai?", "entity", "REC-2026-1223", "₹2,45,000", "auto"),
    ("Polymer Resin-B stock kitna bacha hai?", "entity", "INV-2026-1223", "65 bags", "auto"),
    ("Freight Diesel kharcha kitna hai?", "entity", "EXP-2026-1130", "₹2,14,000", "auto"),
    ("When is the next restock?", "english", "INV-2026-1219", "Dec 26", "auto"),
    ("What is the weather on Mars?", "negative", None, None, "auto"),
]

MESSY_OCR_DOCS = [
    {
        "id": "OCR-DSP",
        "title": "Dispatch  Log  (Page 1 of 4)",
        "category": "dispatch",
        "time_bucket": "yesterday",
        "text": "CONFIDENTIAL\n----\nYesterday dis-\npatched total 420 bags across 3 trucks from Gurgaon\u00a0Warehouse #2.\nPage 1 of 4\nTRK-104 | 180 bags | Noida Depot",
    },
    {
        "id": "OCR-DSP2",
        "title": "Today Dispatch Schedule",
        "category": "dispatch",
        "time_bucket": "today",
        "text": "Scheduled for today: 285 bags outbound from Bay 3.",
    },
    {
        "id": "OCR-INV",
        "title": "Current Inventory & Warehouse Stock",
        "category": "inventory",
        "time_bucket": "today",
        "text": "1,845 units available on hand across 4 SKUs.\nPolymer Resin-B | 65 bags | below reorder threshold of 100",
    },
    {
        "id": "OCR-REC",
        "title": "Pending  Invoices",
        "category": "receivables",
        "time_bucket": "current",
        "text": "Outstanding\u200b receivables: Rs . 6 , 42 , 500 across 4 invoices.\nShree Traders (INV-882) | Rs. 2,45,000 | 42 days overdue\nBharat Builders (INV-894) | INR 140000 | 33 days overdue",
    },
    {
        "id": "OCR-EXP",
        "title": "Previous Month Expenses (November 2026)",
        "category": "expenses",
        "time_bucket": "previous_month",
        "text": "Total operating ex-\npenses were Rs . 4 , 86 , 200 in Nov.\nFreight & Diesel | Rs. 2,14,000 | (44%)\nWarehouse Staff | INR 1,68,500 | (35%)",
    },
    {
        "id": "OCR-EXP2",
        "title": "Current Month Expenses (December 2026 MTD)",
        "category": "expenses",
        "time_bucket": "current_month",
        "text": "Current month MTD spend is Rs . 3 , 72 , 800 through Dec 23.",
    },
]

MESSY_OCR_QUERIES: List[Tuple[str, str, str]] = [
    ("kal ktne bgs nkle??", "420 bags", "auto"),
    ("2day kitna dispach schdle h", "285 bags", "auto"),
    ("ktn maal bcha h??", "1,845 units", "auto"),
    ("polymer rsn-b kitna bcha", "65 bags", "auto"),
    ("kitna pyse baki h bhai??", "₹6,42,500", "auto"),
    ("shree tradrs ka inv 882 kitna pendng h", "₹2,45,000", "auto"),
    ("bharat buildrs inv 894 kitna baki", "₹1,40,000", "auto"),
    ("pichla mnth ka khrch??", "₹4,86,200", "auto"),
    ("freight diesl khrch kitna h?", "₹2,14,000", "auto"),
    ("is mhne ka khrcha mtd", "₹3,72,800", "auto"),
    ("poona maasam selavugal evlo?", "₹4,86,200", "auto"),
    ("కಳೆದ ತಿಂಗಳು ಖರ್ಚು ಎಷ್ಟು?", "₹4,86,200", "auto"),
    ("What is the weather on Mars?", "no reliable", "auto"),
    ("trk-104 me kitne bgs gye", "180 bags", "auto"),
    ("warehse stff khrcha kitna", "₹1,68,500", "auto"),
]
# Fix Kannada query typo above (use exact Kannada script)
MESSY_OCR_QUERIES[11] = ("ಕಳೆದ ತಿಂಗಳು ಖರ್ಚು ಎಷ್ಟು?", "₹4,86,200", "auto")


def resource_path(relative: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / relative


def _norm_money(s: str) -> str:
    return re.sub(r"\s+", "", s.lower().replace("rs.", "₹").replace("inr", "₹").replace(",", ""))


def _ans_matches(expected: str, got: str) -> bool:
    gl = got.lower()
    el = expected.lower()
    if el == "no reliable":
        return "no reliable" in gl or "not found" in gl or "abstain" in gl or gl.strip() in ("—", "")
    if el in gl:
        return True
    if "₹" in el:
        return _norm_money(el) in _norm_money(gl)
    return False


def _chunk_text(text: str, target_words: int = 90, overlap: int = 20) -> List[str]:
    clean = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not clean:
        return []
    words = clean.split()
    if len(words) <= target_words + 15:
        return [clean]
    out = []
    i = 0
    while i < len(words):
        out.append(" ".join(words[i : i + target_words]))
        if i + target_words >= len(words):
            break
        i += target_words - overlap
    return out


def _find_sample_docs() -> Path:
    for rel in [
        "lipi_data_turbo/data/sample_docs.json",
        "lipi_data/data/sample_docs.json",
        "lipi_data_mini/data/sample_docs.json",
        "data/sample_docs.json",
    ]:
        p = resource_path(rel)
        if p.exists():
            return p
    import lipi_data_mini as _m
    return Path(_m.__file__).resolve().parent / "data" / "sample_docs.json"


def _find_concepts_path() -> Optional[Path]:
    p = resource_path("lipi_data_mini/data/concepts.json")
    if p.exists():
        return p
    import lipi_data_mini as _m
    p2 = Path(_m.__file__).resolve().parent / "data" / "concepts.json"
    return p2 if p2.exists() else None


class Gen4FullFamilyStudio:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Lipi Gen-4 Studio — mini 4.0.2 · base 4.0.1 · turbo 4.0.1 (Windows x64)")
        self.root.geometry("1340x860")
        self.root.minsize(1080, 700)
        self.root.configure(bg=BG)

        self.concepts_path = _find_concepts_path()
        self.samples_path = _find_sample_docs()

        self.engines = {
            "mini": LipiDataMini(docs=[], concepts_path=self.concepts_path),
            "base": LipiData(docs=[]),
            "turbo": LipiDataTurbo(docs=[]),
        }
        self.active_mode = tk.StringVar(value="compare")  # mini | base | turbo | compare
        self.loaded_files: List[Dict[str, Any]] = []
        self._load_samples(reindex=True)

        self._build_ui()
        self._refresh_sidebar()
        self._refresh_doc_report_selector()
        self._warm_load()

    def _load_samples(self, reindex: bool = True) -> int:
        raw = json.loads(self.samples_path.read_text(encoding="utf-8"))
        existing = {x["id"] for x in self.loaded_files}
        added = 0
        for d in raw:
            did = d["id"]
            if did in existing:
                continue
            text = f"{d['summary']}\n{d['details']}"
            self.loaded_files.append(
                {
                    "id": did,
                    "name": f"{did}.txt",
                    "type": "sample",
                    "pages": 1,
                    "words": len(tokenize(text)),
                    "raw_text": text,
                    "chunks": [
                        {
                            "id": did,
                            "title": d["title"],
                            "category": d.get("category", ""),
                            "date": d.get("date", ""),
                            "time_bucket": d.get("time_bucket", ""),
                            "text": text,
                            "file": f"{did}.txt",
                            "page": 1,
                        }
                    ],
                }
            )
            added += 1
        if reindex:
            self._rebuild_index()
        return added

    def _rebuild_index(self) -> None:
        all_chunks: List[Dict[str, Any]] = []
        for f in self.loaded_files:
            all_chunks.extend(f["chunks"])
        for eng in self.engines.values():
            eng.index_documents(all_chunks)

    def _build_ui(self) -> None:
        # Top Header
        hdr = tk.Frame(self.root, bg=SIDEBAR, padx=20, pady=10, highlightbackground=BORDER, highlightthickness=1)
        hdr.pack(fill="x")

        left_h = tk.Frame(hdr, bg=SIDEBAR)
        left_h.pack(side="left")
        tk.Label(left_h, text=" लि ", font=("Segoe UI", 12, "bold"), fg=SKY, bg="#0F2540", padx=4, pady=2).pack(side="left", padx=(0, 10))
        tk.Label(left_h, text="Lipi Gen-4 Studio", font=("Segoe UI", 15, "bold"), fg=TEXT, bg=SIDEBAR).pack(side="left")
        tk.Label(left_h, text=" MINI 4.0.2 ", font=("Consolas", 8, "bold"), fg=EMERALD, bg="#064E3B", pady=3).pack(side="left", padx=(10, 4))
        tk.Label(left_h, text=" BASE 4.0.1 ", font=("Consolas", 8, "bold"), fg=SKY, bg="#0C4A6E", pady=3).pack(side="left", padx=4)
        tk.Label(left_h, text=" TURBO 4.0.1 ", font=("Consolas", 8, "bold"), fg=VIOLET, bg="#312E81", pady=3).pack(side="left", padx=4)

        right_h = tk.Frame(hdr, bg=SIDEBAR)
        right_h.pack(side="right")
        self.status_lbl = tk.Label(right_h, text="● Loading lipi-lid…", font=("Segoe UI", 9, "bold"), fg=AMBER, bg=SIDEBAR)
        self.status_lbl.pack(side="right", padx=(12, 0))
        tk.Button(
            right_h, text="+ Alias / Concept", font=("Segoe UI", 9, "bold"),
            bg=CARD, fg=TEXT, activebackground=CARD_HOVER, relief="flat", padx=11, pady=5, cursor="hand2",
            command=self._open_alias_dialog,
        ).pack(side="right")

        # Notebook style
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.TNotebook", background=BG, borderwidth=0)
        style.configure("Dark.TNotebook.Tab", background=CARD, foreground=MUTED, padding=[16, 8], font=("Segoe UI", 9, "bold"), borderwidth=0)
        style.map("Dark.TNotebook.Tab", background=[("selected", SURFACE)], foreground=[("selected", SKY)])

        self.nb = ttk.Notebook(self.root, style="Dark.TNotebook")
        self.nb.pack(fill="both", expand=True, padx=14, pady=12)

        self.tab_live = tk.Frame(self.nb, bg=BG)
        self.tab_doc = tk.Frame(self.nb, bg=BG)
        self.tab_bench = tk.Frame(self.nb, bg=BG)
        self.nb.add(self.tab_live, text="  Live Lab & 3-Tier Compare  ")
        self.nb.add(self.tab_doc, text="  Document Intelligence (Turbo)  ")
        self.nb.add(self.tab_bench, text="  3-Tier Benchmark (48 Queries)  ")

        self._build_live_tab()
        self._build_doc_tab()
        self._build_bench_tab()

    def _build_live_tab(self) -> None:
        # Left sidebar
        sb = tk.Frame(self.tab_live, bg=SIDEBAR, width=300, padx=14, pady=14, highlightbackground=BORDER, highlightthickness=1)
        sb.pack(side="left", fill="y", padx=(0, 14), pady=4)
        sb.pack_propagate(False)

        top = tk.Frame(sb, bg=SIDEBAR)
        top.pack(fill="x", pady=(0, 10))
        tk.Label(top, text="DATA & DOCUMENTS", font=("Segoe UI", 9, "bold"), fg=MUTED, bg=SIDEBAR).pack(side="left")
        self.file_badge = tk.Label(top, text="0 files", font=("Consolas", 8, "bold"), fg=SKY, bg="#0F2540", padx=7, pady=2)
        self.file_badge.pack(side="right")

        tk.Button(
            sb, text="  +  Upload PDF / TXT / CSV", font=("Segoe UI", 10, "bold"),
            bg=SKY, fg="#05101E", activebackground="#7DD3FC", relief="flat", pady=10, cursor="hand2",
            command=self._on_upload,
        ).pack(fill="x", pady=(0, 8))

        row = tk.Frame(sb, bg=SIDEBAR)
        row.pack(fill="x", pady=(0, 10))
        tk.Button(row, text="Load Samples", font=("Segoe UI", 8, "bold"), bg=CARD, fg=TEXT_SOFT, relief="flat", pady=5, cursor="hand2", command=self._on_load_samples).pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(row, text="Clear All", font=("Segoe UI", 8, "bold"), bg="#2A121C", fg=ROSE, relief="flat", pady=5, cursor="hand2", command=self._on_clear_all).pack(side="right", fill="x", expand=True, padx=(4, 0))

        self.upload_lbl = tk.Label(sb, text="", font=("Segoe UI", 8), fg=SKY, bg=SIDEBAR, anchor="w", justify="left", wraplength=266)
        self.upload_lbl.pack(fill="x", pady=(0, 6))

        wrap = tk.Frame(sb, bg=SIDEBAR)
        wrap.pack(fill="both", expand=True)
        self.doc_canvas = tk.Canvas(wrap, bg=SIDEBAR, highlightthickness=0)
        scroll = tk.Scrollbar(wrap, orient="vertical", command=self.doc_canvas.yview)
        self.doc_inner = tk.Frame(self.doc_canvas, bg=SIDEBAR)
        self.doc_inner.bind("<Configure>", lambda _e: self.doc_canvas.configure(scrollregion=self.doc_canvas.bbox("all")))
        self.doc_canvas.create_window((0, 0), window=self.doc_inner, anchor="nw", width=252)
        self.doc_canvas.configure(yscrollcommand=scroll.set)
        self.doc_canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        stats = tk.Frame(sb, bg=BG, pady=9, padx=10, highlightbackground=BORDER, highlightthickness=1)
        stats.pack(fill="x", pady=(10, 0))
        self.stats_lbl = tk.Label(stats, text="0 chunks · 0 CSV tables", font=("Consolas", 8, "bold"), fg=TEXT_SOFT, bg=BG)
        self.stats_lbl.pack()

        # Right main pane
        main = tk.Frame(self.tab_live, bg=BG)
        main.pack(side="right", fill="both", expand=True, pady=4)

        # Tier selector strip
        tier_bar = tk.Frame(main, bg=SIDEBAR, padx=12, pady=8, highlightbackground=BORDER, highlightthickness=1)
        tier_bar.pack(fill="x", pady=(0, 8))
        tk.Label(tier_bar, text="ACTIVE TIER:", font=("Consolas", 8, "bold"), fg=MUTED, bg=SIDEBAR).pack(side="left", padx=(0, 10))
        self.tier_btns: Dict[str, tk.Button] = {}
        for key, label, col in [
            ("compare", "⚡ Compare All 3", AMBER),
            ("mini", "MINI 4.0.2", EMERALD),
            ("base", "BASE 4.0.1", SKY),
            ("turbo", "TURBO 4.0.1", VIOLET),
        ]:
            b = tk.Button(
                tier_bar, text=label, font=("Segoe UI", 9, "bold"),
                relief="flat", padx=12, pady=5, cursor="hand2",
                command=lambda k=key: self._set_tier(k),
            )
            b.pack(side="left", padx=4)
            self.tier_btns[key] = b
        self._style_tier_buttons()

        # Query + Script bar
        ctrl = tk.Frame(main, bg=SURFACE, padx=14, pady=12, highlightbackground=BORDER, highlightthickness=1)
        ctrl.pack(fill="x", pady=(0, 8))

        self.query_var = tk.StringVar(value=PRESETS[0][1])
        self.entry = tk.Entry(
            ctrl, textvariable=self.query_var, font=("Segoe UI", 12),
            bg=BG, fg=TEXT, insertbackground=SKY, relief="flat",
            highlightbackground=BORDER, highlightthickness=1,
        )
        self.entry.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 10))
        self.entry.bind("<Return>", lambda _e: self.on_search())

        tk.Label(ctrl, text="script:", font=("Consolas", 9), fg=MUTED, bg=SURFACE).pack(side="left", padx=(0, 4))
        self.script_var = tk.StringVar(value="auto")
        script_choices = ["auto", "romanized", "devanagari", "tamil", "telugu", "kannada", "malayalam", "bengali", "gujarati", "gurmukhi", "mixed"]
        self.script_menu = ttk.Combobox(ctrl, textvariable=self.script_var, values=script_choices, width=12, state="readonly")
        self.script_menu.pack(side="left", padx=(0, 10), ipady=4)
        self.script_menu.bind("<<ComboboxSelected>>", lambda _e: self.on_search())

        tk.Button(
            ctrl, text="Run Query", font=("Segoe UI", 10, "bold"),
            bg=SKY, fg="#05101E", activebackground="#7DD3FC", relief="flat", padx=18, pady=8, cursor="hand2",
            command=self.on_search,
        ).pack(side="right")

        # Presets
        chips = tk.Frame(main, bg=BG)
        chips.pack(fill="x", pady=(0, 8))
        tk.Label(chips, text="Try:", font=("Segoe UI", 8, "bold"), fg=MUTED, bg=BG).pack(side="left", padx=(0, 6))
        for tag, q in PRESETS:
            tk.Button(
                chips, text=f"{tag}: {q[:18]}{'…' if len(q)>18 else ''}",
                font=("Segoe UI", 8), bg=CARD, fg=TEXT_SOFT, activebackground=CARD_HOVER, relief="flat",
                padx=8, pady=4, cursor="hand2",
                command=lambda val=q: self._use_preset(val),
            ).pack(side="left", padx=2)

        # SIDE-BY-SIDE COMPARE CONTAINER
        self.compare_frame = tk.Frame(main, bg=BG)
        self.compare_frame.columnconfigure(0, weight=1)
        self.compare_frame.columnconfigure(1, weight=1)
        self.compare_frame.columnconfigure(2, weight=1)
        self.compare_cards: Dict[str, Dict[str, tk.Label]] = {}
        for col, (k, title, col_hex, sub) in enumerate([
            ("mini", "MINI  4.0.2  ·  LIGHTEST", EMERALD, "22.8 KB wheel · BM25 + SMS/OCR"),
            ("base", "BASE  4.0.1  ·  BALANCED", SKY, "Phonetic + SQL CSV + Rich Composer"),
            ("turbo", "TURBO  4.0.1  ·  FLAGSHIP", VIOLET, "Hybrid RRF + Verifier + Doc Intelligence"),
        ]):
            card = tk.Frame(self.compare_frame, bg=CARD, padx=14, pady=12, highlightbackground=col_hex, highlightthickness=2)
            card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 5, 0 if col == 2 else 5))
            top_c = tk.Frame(card, bg=CARD)
            top_c.pack(fill="x")
            tk.Label(top_c, text=title, font=("Consolas", 8, "bold"), fg=col_hex, bg=CARD).pack(side="left")
            lat_l = tk.Label(top_c, text="— ms", font=("Consolas", 8, "bold"), fg=AMBER, bg=BG, padx=6, pady=2)
            lat_l.pack(side="right")
            head_l = tk.Label(card, text="—", font=("Segoe UI", 16, "bold"), fg=TEXT, bg=CARD, anchor="w", justify="left", wraplength=270)
            head_l.pack(fill="x", pady=(8, 2))
            conf_l = tk.Label(card, text="", font=("Consolas", 8, "bold"), fg=EMERALD, bg=CARD, anchor="w")
            conf_l.pack(fill="x")
            exp_l = tk.Label(card, text="", font=("Segoe UI", 9), fg=TEXT_SOFT, bg=CARD, anchor="w", justify="left", wraplength=270)
            exp_l.pack(fill="x", pady=(4, 4))
            src_l = tk.Label(card, text=sub, font=("Consolas", 7), fg=MUTED, bg=CARD, anchor="w", justify="left", wraplength=270)
            src_l.pack(fill="x", pady=(2, 0))
            self.compare_cards[k] = {"lat": lat_l, "head": head_l, "conf": conf_l, "exp": exp_l, "src": src_l}

        # SINGLE-TIER HERO CARD (shown when mini/base/turbo chosen)
        self.hero_card = tk.Frame(main, bg="#082421", padx=16, pady=12, highlightbackground="#10B981", highlightthickness=2)
        atop = tk.Frame(self.hero_card, bg="#082421")
        atop.pack(fill="x")
        self.ans_title_lbl = tk.Label(atop, text="DIRECT EXTRACTIVE ANSWER (ZERO LLM)", font=("Consolas", 8, "bold"), fg=EMERALD, bg="#082421")
        self.ans_title_lbl.pack(side="left")
        self.ans_badge = tk.Label(atop, text="", font=("Consolas", 8, "bold"), fg="#A7F3D0", bg="#064E3B", padx=8, pady=2)
        self.ans_badge.pack(side="right")
        self.ans_head = tk.Label(self.hero_card, text="—", font=("Segoe UI", 18, "bold"), fg=TEXT, bg="#082421", anchor="w", justify="left", wraplength=880)
        self.ans_head.pack(fill="x", pady=(5, 2))
        self.ans_exp = tk.Label(self.hero_card, text="", font=("Segoe UI", 10), fg="#D1FAE5", bg="#082421", anchor="w", justify="left", wraplength=880)
        self.ans_exp.pack(fill="x")
        self.ans_src = tk.Label(self.hero_card, text="", font=("Consolas", 8), fg="#6EE7B7", bg="#082421", anchor="w", justify="left", wraplength=880)
        self.ans_src.pack(fill="x", pady=(5, 0))

        # 3-Stage Inspector
        self.stages = tk.Frame(main, bg=BG)
        self.stages.pack(fill="x", pady=(8, 8))
        self.stages.columnconfigure(0, weight=1)
        self.stages.columnconfigure(1, weight=1)
        self.stages.columnconfigure(2, weight=1)
        self.s1_val, self.s1_meta = self._stage_card(self.stages, 0, "01 · LIPI-LID + SCRIPT", SKY)
        self.s2_val, self.s2_meta = self._stage_card(self.stages, 1, "02 · RETRIEVER & SIGNALS", AMBER)
        self.s3_val, self.s3_meta = self._stage_card(self.stages, 2, "03 · VERIFIER / TIMINGS", INDIGO)

        # Evidence feed
        ehdr = tk.Frame(main, bg=BG)
        ehdr.pack(fill="x", pady=(2, 4))
        self.ev_title = tk.Label(ehdr, text="RANKED EVIDENCE CHUNKS (TURBO HYBRID VIEW)", font=("Consolas", 8, "bold"), fg=MUTED, bg=BG)
        self.ev_title.pack(side="left")
        self.total_lbl = tk.Label(ehdr, text="", font=("Consolas", 8, "bold"), fg=EMERALD, bg=BG)
        self.total_lbl.pack(side="right")

        self.results = scrolledtext.ScrolledText(
            main, wrap="word", font=("Segoe UI", 10), bg=SURFACE, fg=TEXT,
            relief="flat", padx=15, pady=12, highlightbackground=BORDER, highlightthickness=1, state="disabled",
        )
        self.results.pack(fill="both", expand=True)
        self.results.tag_configure("src", font=("Consolas", 8, "bold"), foreground=SKY)
        self.results.tag_configure("score", font=("Consolas", 8, "bold"), foreground=EMERALD)
        self.results.tag_configure("title", font=("Segoe UI", 11, "bold"), foreground=TEXT)
        self.results.tag_configure("body", font=("Segoe UI", 10), foreground=TEXT_SOFT, spacing3=8)
        self.results.tag_configure("warn", font=("Segoe UI", 9, "bold"), foreground=AMBER)

        self._update_mode_layout()

    def _build_doc_tab(self) -> None:
        top = tk.Frame(self.tab_doc, bg=SURFACE, padx=16, pady=12, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill="x", pady=(4, 10))
        tk.Label(top, text="Select Document:", font=("Segoe UI", 10, "bold"), fg=TEXT, bg=SURFACE).pack(side="left", padx=(0, 8))
        self.doc_pick_var = tk.StringVar()
        self.doc_pick_menu = ttk.Combobox(top, textvariable=self.doc_pick_var, state="readonly", width=48)
        self.doc_pick_menu.pack(side="left", padx=(0, 10), ipady=3)
        self.doc_pick_menu.bind("<<ComboboxSelected>>", lambda _e: self._render_doc_report())

        tk.Button(
            top, text="Analyze Selected Doc", font=("Segoe UI", 9, "bold"),
            bg=VIOLET, fg="#05101E", relief="flat", padx=14, pady=6, cursor="hand2",
            command=self._render_doc_report,
        ).pack(side="left", padx=4)
        tk.Button(
            top, text="Scan ALL Risks & Alerts", font=("Segoe UI", 9, "bold"),
            bg=ROSE, fg="#05101E", relief="flat", padx=14, pady=6, cursor="hand2",
            command=self._render_all_risks,
        ).pack(side="right")

        self.doc_report_out = scrolledtext.ScrolledText(
            self.tab_doc, wrap="word", font=("Consolas", 10), bg=SURFACE, fg=TEXT_SOFT,
            relief="flat", padx=16, pady=14, highlightbackground=BORDER, highlightthickness=1, state="disabled",
        )
        self.doc_report_out.pack(fill="both", expand=True)
        self.doc_report_out.tag_configure("head", font=("Consolas", 11, "bold"), foreground=VIOLET)
        self.doc_report_out.tag_configure("risk", font=("Consolas", 10, "bold"), foreground=ROSE)
        self.doc_report_out.tag_configure("ok", font=("Consolas", 10, "bold"), foreground=EMERALD)

    def _build_bench_tab(self) -> None:
        top = tk.Frame(self.tab_bench, bg=SURFACE, padx=16, pady=14, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill="x", pady=(4, 10))
        tk.Label(
            top,
            text="Warmed Head-to-Head Benchmark: MINI 4.0.2 vs BASE 4.0.1 vs TURBO 4.0.1 (33 Clean Multi-Script + 15 Messy OCR/SMS)",
            font=("Segoe UI", 10, "bold"), fg=TEXT, bg=SURFACE, anchor="w",
        ).pack(side="left", fill="x", expand=True)
        self.run_bench_btn = tk.Button(
            top, text="▶ Run 3-Tier Benchmark", font=("Segoe UI", 10, "bold"),
            bg=EMERALD, fg="#05101E", relief="flat", padx=16, pady=8, cursor="hand2",
            command=self._run_benchmark,
        )
        self.run_bench_btn.pack(side="right")

        self.bench_out = scrolledtext.ScrolledText(
            self.tab_bench, wrap="word", font=("Consolas", 10), bg=SURFACE, fg=TEXT_SOFT,
            relief="flat", padx=16, pady=14, highlightbackground=BORDER, highlightthickness=1, state="disabled",
        )
        self.bench_out.pack(fill="both", expand=True)
        self.bench_out.tag_configure("head", font=("Consolas", 11, "bold"), foreground=SKY)
        self.bench_out.tag_configure("ok", font=("Consolas", 10, "bold"), foreground=EMERALD)
        self.bench_out.tag_configure("warn", font=("Consolas", 10, "bold"), foreground=AMBER)
        self.bench_out.tag_configure("fail", font=("Consolas", 10, "bold"), foreground=ROSE)

    def _stage_card(self, parent: tk.Frame, col: int, title: str, color: str):
        frame = tk.Frame(parent, bg=CARD, padx=12, pady=10, highlightbackground=BORDER, highlightthickness=1)
        frame.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 5, 0 if col == 2 else 5))
        tk.Label(frame, text=title, font=("Consolas", 8, "bold"), fg=color, bg=CARD, anchor="w").pack(fill="x")
        val = tk.Label(frame, text="—", font=("Segoe UI", 10, "bold"), fg=TEXT, bg=CARD, anchor="w", justify="left", wraplength=275)
        val.pack(fill="x", pady=(4, 2))
        meta = tk.Label(frame, text="", font=("Segoe UI", 8), fg=MUTED, bg=CARD, anchor="w", justify="left", wraplength=275)
        meta.pack(fill="x")
        return val, meta

    def _style_tier_buttons(self) -> None:
        cur = self.active_mode.get()
        palette = {"compare": AMBER, "mini": EMERALD, "base": SKY, "turbo": VIOLET}
        for k, b in self.tier_btns.items():
            if k == cur:
                b.config(bg=palette[k], fg="#05101E", activebackground=palette[k])
            else:
                b.config(bg=CARD, fg=TEXT_SOFT, activebackground=CARD_HOVER)

    def _update_mode_layout(self) -> None:
        if self.active_mode.get() == "compare":
            self.hero_card.pack_forget()
            self.compare_frame.pack(fill="x", before=self.stages)
        else:
            self.compare_frame.pack_forget()
            self.hero_card.pack(fill="x", before=self.stages)

    def _set_tier(self, tier: str) -> None:
        self.active_mode.set(tier)
        self._style_tier_buttons()
        self._update_mode_layout()
        self.on_search()

    def _warm_load(self) -> None:
        def worker():
            for eng in self.engines.values():
                eng.load_detector()
            self.root.after(0, lambda: self.status_lbl.config(text="● All 3 Gen-4 tiers + lipi-lid ready", fg=EMERALD))
            self.root.after(0, self.on_search)
            self.root.after(0, self._render_doc_report)

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_sidebar(self) -> None:
        for w in self.doc_inner.winfo_children():
            w.destroy()
        self.file_badge.config(text=f"{len(self.loaded_files)} file{'s' if len(self.loaded_files) != 1 else ''}")
        n_tbl = len(self.engines["turbo"].tables.tables) if hasattr(self.engines["turbo"].tables, "tables") else len(self.engines["mini"].tables)
        self.stats_lbl.config(text=f"{len(self.engines['turbo'].docs)} chunks · {n_tbl} table(s)")

        if not self.loaded_files:
            tk.Label(self.doc_inner, text="No files loaded.\nUpload PDF/TXT/CSV or Load Samples.", font=("Segoe UI", 9), fg=MUTED, bg=SIDEBAR, pady=24).pack(fill="x")
            return

        for f in self.loaded_files:
            row = tk.Frame(self.doc_inner, bg=CARD, padx=8, pady=7, highlightbackground=BORDER, highlightthickness=1)
            row.pack(fill="x", pady=3)
            t = f["type"]
            fg = ROSE if t == "pdf" else (AMBER if t == "csv" else (EMERALD if t == "txt" else INDIGO))
            tk.Label(row, text=f" {t.upper() if t!='sample' else 'DOC'} ", font=("Consolas", 7, "bold"), fg=fg, bg=BG).pack(side="left", padx=(0, 7))
            info = tk.Frame(row, bg=CARD)
            info.pack(side="left", fill="x", expand=True)
            nm = f["name"] if len(f["name"]) <= 20 else f["name"][:17] + "…"
            tk.Label(info, text=nm, font=("Segoe UI", 8, "bold"), fg=TEXT, bg=CARD, anchor="w").pack(fill="x")
            tk.Label(info, text=f"{f['pages']} pg · {f['words']} words", font=("Consolas", 7), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
            tk.Button(row, text="✕", font=("Segoe UI", 8, "bold"), fg=MUTED, bg=CARD, relief="flat", cursor="hand2", command=lambda fid=f["id"]: self._remove_file(fid)).pack(side="right")

    def _refresh_doc_report_selector(self) -> None:
        ids = list(self.engines["turbo"].doc_reports.keys())
        self.doc_pick_menu["values"] = ids
        if ids and self.doc_pick_var.get() not in ids:
            self.doc_pick_var.set(ids[0])

    def _remove_file(self, fid: str) -> None:
        self.loaded_files = [f for f in self.loaded_files if f["id"] != fid]
        self.engines["mini"].tables = [t for t in self.engines["mini"].tables if t.name != fid]
        self.engines["base"].tables = [t for t in self.engines["base"].tables if t.name != fid]
        if hasattr(self.engines["turbo"].tables, "tables"):
            self.engines["turbo"].tables.tables = {
                k: v for k, v in self.engines["turbo"].tables.tables.items() if k != fid
            }
        self._rebuild_index()
        self._refresh_sidebar()
        self._refresh_doc_report_selector()
        self.on_search()

    def _on_load_samples(self) -> None:
        added = self._load_samples(reindex=True)
        self._refresh_sidebar()
        self._refresh_doc_report_selector()
        self.upload_lbl.config(text=f"Loaded {added} sample doc(s).", fg=EMERALD)
        self.on_search()

    def _on_clear_all(self) -> None:
        self.loaded_files.clear()
        self.engines["mini"].tables.clear()
        self.engines["base"].tables.clear()
        if hasattr(self.engines["turbo"].tables, "tables"):
            self.engines["turbo"].tables.tables.clear()
        self._rebuild_index()
        self._refresh_sidebar()
        self._refresh_doc_report_selector()
        self.upload_lbl.config(text="Cleared all documents.", fg=MUTED)
        self.on_search()

    def _on_upload(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select PDF, TXT, or CSV Files",
            filetypes=[
                ("Supported (PDF, TXT, CSV, MD, JSON)", "*.pdf *.txt *.csv *.md *.json"),
                ("PDF Files", "*.pdf"),
                ("CSV Tables", "*.csv"),
                ("Text Files", "*.txt *.md *.json"),
            ],
        )
        if not paths:
            return

        def worker():
            errs = []
            ok = 0
            for path in paths:
                p = Path(path)
                ext = p.suffix.lower()
                try:
                    if ext == ".csv":
                        raw = p.read_text(encoding="utf-8", errors="ignore")
                        ta = self.engines["mini"].add_table(raw, name=p.name)
                        self.engines["base"].add_table(raw, name=p.name)
                        self.engines["turbo"].add_table(raw, name=p.name)
                        self.loaded_files.insert(0, {
                            "id": p.name, "name": p.name, "type": "csv",
                            "pages": 1, "words": len(ta.rows) * max(1, len(ta.columns)),
                            "raw_text": raw,
                            "chunks": [{
                                "id": p.name, "title": f"{p.name} ({len(ta.rows)} rows)",
                                "category": "", "time_bucket": "", "text": raw[:1500],
                                "file": p.name, "page": 1,
                            }],
                        })
                    elif ext == ".pdf":
                        from pypdf import PdfReader
                        reader = PdfReader(str(p))
                        file_chunks = []
                        wc = 0
                        for idx, pg in enumerate(reader.pages, 1):
                            self.root.after(0, lambda m=f"Reading {p.name} p.{idx}/{len(reader.pages)}…": self.upload_lbl.config(text=m, fg=SKY))
                            txt = (pg.extract_text() or "").strip()
                            if not txt:
                                continue
                            wc += len(tokenize(txt))
                            for c_idx, part in enumerate(_chunk_text(txt)):
                                file_chunks.append({
                                    "id": f"{p.name}-p{idx}-{c_idx}",
                                    "title": f"{p.name} — Page {idx}",
                                    "category": "", "time_bucket": "",
                                    "text": part, "file": p.name, "page": idx,
                                })
                        if not file_chunks:
                            raise ValueError(f"No extractable text in {p.name}")
                        self.loaded_files.insert(0, {
                            "id": f"pdf-{time.time_ns()}", "name": p.name, "type": "pdf",
                            "pages": len(reader.pages), "words": wc, "chunks": file_chunks,
                        })
                    else:
                        raw = p.read_text(encoding="utf-8", errors="ignore").strip()
                        if not raw:
                            raise ValueError(f"{p.name} is empty.")
                        parts = _chunk_text(raw)
                        file_chunks = [
                            {"id": f"{p.name}-{i}", "title": f"{p.name} (part {i+1})", "category": "", "time_bucket": "", "text": part, "file": p.name, "page": 1}
                            for i, part in enumerate(parts)
                        ]
                        self.loaded_files.insert(0, {
                            "id": f"txt-{time.time_ns()}", "name": p.name, "type": "txt",
                            "pages": 1, "words": len(tokenize(raw)), "raw_text": raw, "chunks": file_chunks,
                        })
                    ok += 1
                except Exception as exc:
                    errs.append(str(exc))

            def finish():
                self._rebuild_index()
                self._refresh_sidebar()
                self._refresh_doc_report_selector()
                if ok:
                    self.upload_lbl.config(text=f"✓ Indexed {ok} file(s) across all 3 tiers!", fg=EMERALD)
                    self.on_search()
                    self._render_doc_report()
                if errs:
                    self.upload_lbl.config(text=errs[0], fg=ROSE)
                    messagebox.showwarning("Import Notice", "\n".join(errs))

            self.root.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def _open_alias_dialog(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Add Multi-Script Alias / Concept (All 3 Tiers)")
        win.geometry("430x255")
        win.configure(bg=SURFACE)
        win.transient(self.root)
        win.grab_set()
        frm = tk.Frame(win, bg=SURFACE, padx=18, pady=14)
        frm.pack(fill="both", expand=True)

        tk.Label(frm, text="Concept ID (e.g. inventory, expenses, custom_hr):", font=("Segoe UI", 9), fg=MUTED, bg=SURFACE).pack(anchor="w")
        c_e = tk.Entry(frm, font=("Segoe UI", 10), bg=BG, fg=TEXT, insertbackground=SKY, relief="flat")
        c_e.pack(fill="x", ipady=5, pady=(2, 8))

        tk.Label(frm, text="Alias in any script (e.g. saraku, సరుకు, maal):", font=("Segoe UI", 9), fg=MUTED, bg=SURFACE).pack(anchor="w")
        a_e = tk.Entry(frm, font=("Segoe UI", 10), bg=BG, fg=TEXT, insertbackground=SKY, relief="flat")
        a_e.pack(fill="x", ipady=5, pady=(2, 8))

        tk.Label(frm, text="English words (optional, comma-separated):", font=("Segoe UI", 9), fg=MUTED, bg=SURFACE).pack(anchor="w")
        e_e = tk.Entry(frm, font=("Segoe UI", 10), bg=BG, fg=TEXT, insertbackground=SKY, relief="flat")
        e_e.pack(fill="x", ipady=5, pady=(2, 12))

        def save():
            cid = c_e.get().strip()
            al = a_e.get().strip()
            eng = [x.strip() for x in e_e.get().split(",") if x.strip()] or None
            if not cid or not al:
                return
            for eng_obj in self.engines.values():
                eng_obj.nlp.add_alias(cid, al, english=eng)
            win.destroy()
            self.query_var.set(al)
            self.on_search()

        tk.Button(frm, text="Add to All 3 Tiers & Test", font=("Segoe UI", 9, "bold"), bg=SKY, fg="#05101E", relief="flat", pady=7, cursor="hand2", command=save).pack(fill="x")

    def _use_preset(self, q: str) -> None:
        self.query_var.set(q)
        self.on_search()

    def on_search(self) -> None:
        q = self.query_var.get().strip()
        if not q:
            return
        sc = self.script_var.get()
        mode = self.active_mode.get()

        if mode == "compare":
            results = {}
            for k in ("mini", "base", "turbo"):
                t0 = time.perf_counter()
                r = self.engines[k].search(q, script=sc)
                ms = (time.perf_counter() - t0) * 1000.0
                results[k] = (r, ms)
                c = self.compare_cards[k]
                ans = r.answer
                c["lat"].config(text=f"{ms:.2f} ms")
                c["head"].config(text=ans.headline)
                if k == "turbo":
                    v = r.verification
                    vcol = EMERALD if v.label == "VERIFIED" else (ROSE if v.label == "ABSTAIN" else AMBER)
                    c["conf"].config(text=f"{v.label} ({v.calibrated_confidence*100:.0f}%) · mode={r.plan_mode}", fg=vcol)
                    extra = f" | ⚠ {len(v.conflicts)} conflict(s)" if v.conflicts else ""
                    c["src"].config(text=f"{ans.source_id} — {ans.source_title}{extra}" if ans.found else "Honest abstain (no reliable match)")
                else:
                    ccol = EMERALD if ans.confidence == "HIGH" else (AMBER if ans.confidence == "MEDIUM" else ROSE)
                    c["conf"].config(text=f"{ans.confidence} · intent={ans.intent}", fg=ccol)
                    c["src"].config(text=f"{ans.source_id} — {ans.source_title}" if ans.found else "No direct match")
                exp_s = ans.explanation or ""
                if len(exp_s) > 130:
                    exp_s = exp_s[:127] + "…"
                c["exp"].config(text=exp_s)

            rt, _ = results["turbo"]
            self.s1_val.config(text=f"{rt.language_name} ({rt.language}) · {rt.language_conf*100:.1f}%")
            self.s1_meta.config(text=f"scripts={','.join(rt.detected_scripts)} → {rt.resolved_script}")
            self.s2_val.config(text=", ".join(rt.active_retrievers))
            self.s2_meta.config(text=f"plan={rt.plan_mode} · cache={'HIT' if rt.cache_hit else 'MISS'}")
            self.s3_val.config(text=f"{rt.verification.label} ({rt.verification.calibrated_confidence*100:.0f}%)")
            self.s3_meta.config(text=f"conflicts={len(rt.verification.conflicts)} · sub_ans={len(rt.sub_answers)}")
            self.ev_title.config(text="RANKED EVIDENCE CHUNKS (TURBO HYBRID BM25+LSA+RRF VIEW)")
            self._fill_evidence(rt.hits, rt.total_latency_ms, rt.verification.conflicts)
        else:
            t0 = time.perf_counter()
            r = self.engines[mode].search(q, script=sc)
            ms = (time.perf_counter() - t0) * 1000.0
            ans = r.answer
            tier_col = TIER_COLORS[mode]
            self.hero_card.config(highlightbackground=tier_col)
            self.ans_title_lbl.config(text=f"DIRECT EXTRACTIVE ANSWER — {mode.upper()} (ZERO LLM)", fg=tier_col)

            if mode == "turbo":
                v = r.verification
                self.ans_badge.config(text=f"{v.label} {v.calibrated_confidence*100:.0f}%  ·  {r.plan_mode}  ·  {ms:.2f} ms")
                self.s1_val.config(text=f"{r.language_name} ({r.language}) · {r.language_conf*100:.1f}%")
                self.s1_meta.config(text=f"detected={','.join(r.detected_scripts)} → script={r.resolved_script}")
                self.s2_val.config(text=", ".join(r.active_retrievers))
                self.s2_meta.config(text=f"plan={r.plan_mode} · cache={'HIT' if r.cache_hit else 'MISS'}")
                self.s3_val.config(text=f"{v.label} ({v.calibrated_confidence*100:.0f}%)")
                self.s3_meta.config(text=f"conflicts={len(v.conflicts)} · {ms:.2f} ms total")
                conflicts = v.conflicts
            else:
                self.ans_badge.config(text=f"{ans.confidence}  ·  intent={ans.intent}  ·  {ms:.2f} ms")
                self.s1_val.config(text=f"{r.language_name} ({r.language}) · {r.language_conf*100:.1f}%")
                self.s1_meta.config(text=f"detected={','.join(r.detected_scripts)} → script={r.resolved_script}")
                self.s2_val.config(text=", ".join(r.concepts) if r.concepts else "raw keywords")
                self.s2_meta.config(text=r.expanded_query[:60] if r.expanded_query else "—")
                self.s3_val.config(text=f"{ms:.2f} ms total")
                self.s3_meta.config(text=" · ".join(f"{k}={v:.2f}ms" for k, v in r.timings_ms.items()))
                conflicts = []

            self.ans_head.config(text=ans.headline)
            exp_txt = ans.explanation
            if ans.related_facts:
                exp_txt += "\n• " + "\n• ".join(ans.related_facts[:4])
            self.ans_exp.config(text=exp_txt)
            figs = f"  ·  Figures: {', '.join(ans.key_figures)}" if ans.key_figures else ""
            self.ans_src.config(text=f"Source: {ans.source_id} — {ans.source_title}{figs}" if ans.found else "No direct match in indexed documents.")
            self.ev_title.config(text=f"RANKED EVIDENCE CHUNKS ({mode.upper()} VIEW)")
            self._fill_evidence(r.hits, ms, conflicts)

    def _fill_evidence(self, hits: List[Dict[str, Any]], ms: float, conflicts: List[Any]) -> None:
        self.total_lbl.config(text=f"{len(hits)} hit(s) · {ms:.2f} ms")
        self.results.config(state="normal")
        self.results.delete("1.0", "end")
        for cf in conflicts:
            self.results.insert("end", f"⚠ CONFLICT: {cf.message}\n\n", "warn")
        for h in hits:
            self.results.insert("end", f"{h.get('id','')}   ", "src")
            self.results.insert("end", f"[score {h.get('score','')}]\n", "score")
            self.results.insert("end", f"{h.get('title','')}\n", "title")
            self.results.insert("end", f"{h.get('text','')}\n\n", "body")
        self.results.config(state="disabled")

    def _render_doc_report(self) -> None:
        did = self.doc_pick_var.get()
        rep = self.engines["turbo"].analyze_document(did)
        self.doc_report_out.config(state="normal")
        self.doc_report_out.delete("1.0", "end")
        if rep is None:
            self.doc_report_out.insert("end", "No document selected or loaded yet.\n")
        else:
            txt = rep.render()
            for line in txt.splitlines():
                if line.startswith("==="):
                    self.doc_report_out.insert("end", line + "\n", "head")
                elif "risk" in line.lower() or "overdue" in line.lower() or "below reorder" in line.lower():
                    self.doc_report_out.insert("end", line + "\n", "risk")
                else:
                    self.doc_report_out.insert("end", line + "\n")
            if rep.embedded_tables_csv:
                self.doc_report_out.insert("end", f"\n[Auto-Extracted Embedded Tables: {len(rep.embedded_tables_csv)}]\n", "ok")
                for i, csv_s in enumerate(rep.embedded_tables_csv, 1):
                    self.doc_report_out.insert("end", f"\n--- Table #{i} ---\n{csv_s}\n")
        self.doc_report_out.config(state="disabled")

    def _render_all_risks(self) -> None:
        risks = self.engines["turbo"].risk_report()
        self.doc_report_out.config(state="normal")
        self.doc_report_out.delete("1.0", "end")
        self.doc_report_out.insert("end", f"=== CROSS-DOCUMENT RISK & ALERT SCAN ({len(risks)} found) ===\n\n", "head")
        if not risks:
            self.doc_report_out.insert("end", "No overdue, low-stock, delay, or penalty alerts detected.\n", "ok")
        for r in risks:
            self.doc_report_out.insert("end", f"[{r['doc_id']} · {r['type']}] ", "risk")
            self.doc_report_out.insert("end", f"{r['alert']}\n")
        self.doc_report_out.config(state="disabled")

    def _run_benchmark(self) -> None:
        self.run_bench_btn.config(state="disabled", text="Running…")

        def worker():
            raw = json.loads(self.samples_path.read_text(encoding="utf-8"))
            clean_docs = [
                {
                    "id": d["id"],
                    "title": d["title"],
                    "category": d.get("category", ""),
                    "date": d.get("date", ""),
                    "time_bucket": d.get("time_bucket", ""),
                    "text": f"{d['summary']} {d['details']}",
                }
                for d in raw
            ]

            def eval_tier(name: str, factory):
                gc.collect()
                warm_eng = factory([])
                warm_eng.load_detector()
                del warm_eng
                gc.collect()

                tracemalloc.start()
                eng = factory(clean_docs)
                _, idx_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                eng.load_detector()
                # Warm up
                eng.search("kal kitne bags nikle?")

                # Clean 33q
                c_doc, c_ans, c_tot, c_lat = 0, 0, 0, []
                for q, _cat, exp_id, exp_ans, sc in CLEAN_BENCH:
                    if hasattr(eng, "_lru"):
                        eng._lru.clear()
                    t0 = time.perf_counter()
                    r = eng.search(q, script=sc)
                    c_lat.append((time.perf_counter() - t0) * 1000.0)
                    got_id = r.hits[0]["id"] if r.hits else None
                    if (got_id == exp_id) if exp_id is not None else (not r.answer.found):
                        c_doc += 1
                    if exp_ans is not None:
                        c_tot += 1
                        if r.answer.found and _ans_matches(exp_ans, r.answer.headline):
                            c_ans += 1

                # Messy OCR 15q
                eng_m = factory(MESSY_OCR_DOCS)
                eng_m.load_detector()
                eng_m.search("kal ktne bgs nkle??")
                m_ans, m_lat = 0, []
                details = []
                for q, exp, sc in MESSY_OCR_QUERIES:
                    if hasattr(eng_m, "_lru"):
                        eng_m._lru.clear()
                    t0 = time.perf_counter()
                    r = eng_m.search(q, script=sc)
                    m_lat.append((time.perf_counter() - t0) * 1000.0)
                    ok = _ans_matches(exp, r.answer.headline)
                    if ok:
                        m_ans += 1
                    details.append((ok, q, exp, r.answer.headline))
                all_lat = sorted(c_lat + m_lat)
                p95 = all_lat[int(0.95 * (len(all_lat) - 1))]
                return {
                    "name": name,
                    "ram_kb": idx_peak / 1024.0,
                    "clean_doc": c_doc,
                    "clean_ans": c_ans,
                    "clean_tot": c_tot,
                    "messy_ans": m_ans,
                    "avg_ms": statistics.mean(all_lat),
                    "p95_ms": p95,
                    "messy_details": details,
                }

            rows = [
                eval_tier("MINI  4.0.2", lambda ds: LipiDataMini(docs=ds, concepts_path=self.concepts_path)),
                eval_tier("BASE  4.0.1", lambda ds: LipiData(docs=ds)),
                eval_tier("TURBO 4.0.1", lambda ds: LipiDataTurbo(docs=ds)),
            ]

            def show():
                self.bench_out.config(state="normal")
                self.bench_out.delete("1.0", "end")
                self.bench_out.insert("end", "=== LIPI GEN-4 FULL-FAMILY BENCHMARK (48 QUERIES · ZERO LLM · CPU) ===\n\n", "head")
                hdr = f"{'MODEL':<13} | {'IDX RAM':>9} | {'CLEAN TOP-1':>11} | {'CLEAN ANS':>9} | {'MESSY OCR':>9} | {'AVG MS':>7} | {'P95 MS':>7}\n"
                self.bench_out.insert("end", hdr, "head")
                self.bench_out.insert("end", "-" * len(hdr) + "\n")
                for row in rows:
                    line = (
                        f"{row['name']:<13} | {row['ram_kb']:>7.1f}KB | "
                        f"{row['clean_doc']:>2}/33 ({row['clean_doc']/33*100:4.0f}%) | "
                        f"{row['clean_ans']:>2}/{row['clean_tot']:<2}      | "
                        f"{row['messy_ans']:>2}/15 ({row['messy_ans']/15*100:4.0f}%) | "
                        f"{row['avg_ms']:>6.2f}  | {row['p95_ms']:>6.2f}\n"
                    )
                    self.bench_out.insert("end", line, "ok")

                self.bench_out.insert("end", "\n=== MESSY OCR / SMS 15-QUERY BREAKDOWN (TURBO vs MINI) ===\n", "head")
                for i, (_ok, q, exp, _got) in enumerate(rows[0]["messy_details"]):
                    m_ok, _, _, m_got = rows[0]["messy_details"][i]
                    t_ok, _, _, t_got = rows[2]["messy_details"][i]
                    tag = "ok" if (m_ok and t_ok) else ("warn" if t_ok else "fail")
                    self.bench_out.insert(
                        "end",
                        f"[M:{'✓' if m_ok else '✗'} T:{'✓' if t_ok else '✗'}] {q:<38} | exp={exp:<11} | mini={m_got:<13} | turbo={t_got}\n",
                        tag,
                    )
                self.bench_out.config(state="disabled")
                self.run_bench_btn.config(state="normal", text="▶ Run 3-Tier Benchmark")

            self.root.after(0, show)

        threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    root = tk.Tk()
    Gen4FullFamilyStudio(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
