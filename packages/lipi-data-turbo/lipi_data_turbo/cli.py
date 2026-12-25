"""CLI entrypoint for lipi-data-turbo (Gen 4 Flagship, v4.0.1)."""

import argparse
import json
import sys

from . import __version__
from .engine import LipiDataTurbo
from .setup_helper import prompt_optional_dependencies


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"lipi-data-turbo v{__version__} (Gen 4 Flagship) — Hybrid Semantic + Graph + Auto-JOIN Retrieval"
    )
    parser.add_argument("--version", action="version", version=f"lipi-data-turbo {__version__}")
    parser.add_argument("query", nargs="?", help="Query text (or 'setup' for interactive [y/N] neural setup)")
    parser.add_argument("--setup", action="store_true", help="Run [y/N] optional neural embeddings/translation installer")
    parser.add_argument("--dossier", type=str, help="Show 360° entity dossier across all documents")
    parser.add_argument("--timeline", action="store_true", help="Show chronological event timeline")
    parser.add_argument("--risks", action="store_true", help="Scan all indexed documents for risks & alerts")
    parser.add_argument("--analyze", type=str, help="Generate full Document Intelligence Report for a file")
    parser.add_argument("--file", action="append", default=[], help="Ingest PDF/CSV/TXT/MD/JSON file")
    parser.add_argument("--folder", type=str, help="Ingest all supported files in a folder")
    parser.add_argument("--script", default="auto", help="Variable script mode")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument("--no-prompt", action="store_true", help="Skip one-time [y/N] prompt")
    parser.add_argument("--use-cache", action="store_true", help="Enable opt-in SHA-256 index caching on disk")
    parser.add_argument("--clear-cache", action="store_true", help="Clear persisted SHA-256 index cache and exit")
    args = parser.parse_args()

    if args.clear_cache:
        LipiDataTurbo(docs=[]).clear_cache()
        print("Cleared Lipi Data index cache.")
        return 0

    if args.setup or (args.query and args.query.lower() == "setup"):
        prompt_optional_dependencies(force=True)
        return 0

    if not args.no_prompt and not args.json and sys.stdin.isatty():
        prompt_optional_dependencies(force=False)

    engine = LipiDataTurbo(use_cache=args.use_cache)
    if args.folder:
        engine.add_folder(args.folder)
    for fp in args.file:
        engine.add_file(fp)

    if args.analyze:
        from pathlib import Path
        p = Path(args.analyze)
        info = engine.add_file(p)
        for doc_id, rep in engine.doc_reports.items():
            if doc_id.startswith(p.name):
                print(rep.render())
                return 0
        print(f"Analyzed {info['file']} ({info['chunks']} chunks)")
        return 0

    if args.risks:
        alerts = engine.risk_report()
        print(f"=== CROSS-DOCUMENT RISK & ALERT SCAN ({len(alerts)} alert(s)) ===")
        for a in alerts:
            print(f"  ! [{a['doc_id']} | {a['type']}] {a['alert']}")
        return 0

    if args.dossier:
        d = engine.dossier(args.dossier)
        print(f"=== 360° DOSSIER: {d.entity} ===")
        print(d.summary())
        for f in d.facts:
            print(f"  - [{f['doc_id']}] {f['fact']}")
        return 0

    if args.timeline:
        for ev in engine.timeline():
            print(f"{ev['date']}  [{ev['doc_id']}]  {ev['title']}")
        return 0

    if not args.query:
        parser.print_help()
        return 0

    res = engine.search(args.query, script=args.script)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(res.render_executive())
    print(f"({res.language_name} | mode={res.plan_mode} | retrievers={','.join(res.active_retrievers)} | {res.total_latency_ms:.2f} ms)")
    return 0
