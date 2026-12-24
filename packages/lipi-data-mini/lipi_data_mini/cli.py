"""CLI entrypoint for lipi-data-mini (Gen 4)."""

import argparse
import json
from . import LipiDataMini, __version__


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"lipi-data-mini v{__version__} (Gen 4) — Fast Offline Cross-Language Retrieval & Extractive QA"
    )
    parser.add_argument("--version", action="version", version=f"lipi-data-mini {__version__}")
    parser.add_argument("query", help="Query in Hindi, Hinglish, South Indian, regional script, or English")
    parser.add_argument("--script", default="auto", help="Variable script mode (auto, romanized, devanagari, tamil, telugu, kannada, malayalam, bengali, ...)")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    res = LipiDataMini().search(args.query, script=args.script)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(f"[{res.language_name} ({res.language}) | script={res.resolved_script} | {res.total_latency_ms:.2f} ms]")
    print(f"Answer ({res.answer.confidence}): {res.answer.headline}")
    print(f"Detail: {res.answer.explanation}")
    if res.answer.source_id:
        print(f"Source: {res.answer.source_id} — {res.answer.source_title}")
    return 0
