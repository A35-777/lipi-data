"""CLI entrypoint for lipi-data (Gen 4, v4.0.1) with interactive [y/N] setup."""

import argparse
import json
import sys

from . import __version__
from .engine import LipiData
from .setup_helper import prompt_optional_dependencies


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"lipi-data v{__version__} (Gen 4) — Advanced Offline Cross-Language Retrieval & Analytics"
    )
    parser.add_argument("--version", action="version", version=f"lipi-data {__version__}")
    parser.add_argument(
        "query",
        nargs="?",
        help="Query text (or 'setup' to run the interactive [y/N] optional dependency installer)",
    )
    parser.add_argument("--setup", action="store_true", help="Run interactive [y/N] optional dependency setup")
    parser.add_argument("--file", action="append", default=[], help="Ingest a PDF, CSV, TXT, MD, or JSON file")
    parser.add_argument("--folder", type=str, help="Ingest all supported documents in a folder")
    parser.add_argument("--script", default="auto", help="Variable script mode (auto, romanized, devanagari, tamil, iast, ...)")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument("--no-prompt", action="store_true", help="Skip one-time [y/N] optional dependency prompt")
    parser.add_argument("--use-cache", action="store_true", help="Enable opt-in SHA-256 index caching on disk")
    parser.add_argument("--clear-cache", action="store_true", help="Clear persisted SHA-256 index cache and exit")
    args = parser.parse_args()

    if args.clear_cache:
        LipiData(docs=[]).clear_cache()
        print("Cleared Lipi Data index cache.")
        return 0

    if args.setup or (args.query and args.query.lower() == "setup"):
        prompt_optional_dependencies(force=True)
        return 0

    if not args.no_prompt and not args.json and sys.stdin.isatty():
        prompt_optional_dependencies(force=False)

    if not args.query:
        parser.print_help()
        return 0

    engine = LipiData(use_cache=args.use_cache)
    if args.folder:
        info = engine.add_folder(args.folder)
        print(f"Indexed {len(info)} file(s) from {args.folder}")
    for fp in args.file:
        info = engine.add_file(fp)
        print(f"Loaded {info['file']} ({info['chunks']} chunks, cached={info['cached']})")

    res = engine.search(args.query, script=args.script)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(f"[{res.language_name} ({res.language}) | script={res.resolved_script} | {res.total_latency_ms:.2f} ms | op={res.answer.operation}]")
    print(f"Answer ({res.answer.confidence}): {res.answer.headline}")
    print(f"Detail: {res.answer.explanation}")
    if res.answer.rows:
        print("\n" + res.answer.format_table())
    if res.answer.source_id:
        print(f"\nSource: {res.answer.source_id} — {res.answer.source_title}")
    return 0
