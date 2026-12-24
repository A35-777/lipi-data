"""
Reproducible 3-tier benchmark for the lipi-data Gen 4 family:
  - lipi-data-mini  4.0.2
  - lipi-data       4.0.0
  - lipi-data-turbo 4.0.0

Runs warmed 5-round timing + index RAM + 15-query Messy OCR/SMS accuracy.
"""

from __future__ import annotations

import gc
import re
import statistics
import time
import tracemalloc

from lipi_data import LipiData
from lipi_data_mini import LipiDataMini
from lipi_data_turbo import LipiDataTurbo

OCR_DOCS = [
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

QUERIES = [
    ("kal ktne bgs nkle??", "420 bags"),
    ("2day kitna dispach schdle h", "285 bags"),
    ("ktn maal bcha h??", "1,845 units"),
    ("polymer rsn-b kitna bcha", "65 bags"),
    ("kitna pyse baki h bhai??", "₹6,42,500"),
    ("shree tradrs ka inv 882 kitna pendng h", "₹2,45,000"),
    ("bharat buildrs inv 894 kitna baki", "₹1,40,000"),
    ("pichla mnth ka khrch??", "₹4,86,200"),
    ("freight diesl khrch kitna h?", "₹2,14,000"),
    ("is mhne ka khrcha mtd", "₹3,72,800"),
    ("poona maasam selavugal evlo?", "₹4,86,200"),
    ("ಕಳೆದ ತಿಂಗಳು ಖರ್ಚು ಎಷ್ಟು?", "₹4,86,200"),
    ("What is the weather on Mars?", "no reliable"),
    ("trk-104 me kitne bgs gye", "180 bags"),
    ("warehse stff khrcha kitna", "₹1,68,500"),
]


def _matches(expected: str, got: str) -> bool:
    gl = got.lower()
    el = expected.lower()
    if el == "no reliable":
        return "no reliable" in gl or "not found" in gl or "abstain" in gl
    if el in gl:
        return True
    norm = lambda s: re.sub(r"\s+", "", s.replace("rs.", "₹").replace("inr", "₹").replace(",", ""))
    return "₹" in el and norm(el) in norm(gl)


def bench(name: str, factory, rounds: int = 5) -> None:
    gc.collect()
    # Preload shared lipi-lid weights outside Index RAM measurement
    warm_eng = factory([])
    warm_eng.load_detector()
    del warm_eng
    gc.collect()

    tracemalloc.start()
    eng = factory(OCR_DOCS)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    eng.load_detector()
    eng.search("warm up query")
    lats = []
    exact = 0
    for r in range(rounds):
        ok_r = 0
        for q, exp in QUERIES:
            if hasattr(eng, "_lru"):
                eng._lru.clear()
            t0 = time.perf_counter()
            res = eng.search(q)
            lats.append((time.perf_counter() - t0) * 1000.0)
            if _matches(exp, res.answer.headline):
                ok_r += 1
        if r == 0:
            exact = ok_r
    lats.sort()
    p95 = lats[int(0.95 * (len(lats) - 1))]
    print(f"{name:<12} | IdxRAM={peak/1024:6.1f}KB | Exact={exact:2d}/15 ({exact/15*100:5.1f}%) | Avg={statistics.mean(lats):.2f}ms | P95={p95:.2f}ms")


if __name__ == "__main__":
    from lipi_data_mini import __version__ as v_mini
    from lipi_data import __version__ as v_base
    from lipi_data_turbo import __version__ as v_turbo
    bench(f"MINI {v_mini}", lambda d: LipiDataMini(docs=d))
    bench(f"BASE {v_base}", lambda d: LipiData(docs=d))
    bench(f"TURBO {v_turbo}", lambda d: LipiDataTurbo(docs=d))
