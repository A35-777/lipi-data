"""Command line interface: ``lipi-data index | ask | download-model``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .embedder import DEFAULT_MODEL, LocalE5Embedder, download_model
from .index import Retriever
from .types import SearchResponse


def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lipi-data",
        description=(
            "Local, LLM-free retrieval over English documents with Hindi, Hinglish, "
            "code-mixed and other Indian-language queries (lipi-lid + local multilingual E5)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index a supported file or directory")
    p_index.add_argument(
        "docs",
        help="File or directory containing .txt .md .markdown .pdf .csv .tsv .json .docx .xlsx .html .htm documents",
    )
    p_index.add_argument(
        "--index", "-i", required=True, help="Index directory to create or update"
    )
    p_index.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Target characters per chunk (default 500)",
    )
    p_index.add_argument(
        "--chunk-overlap",
        type=int,
        default=100,
        help="Overlap characters between chunks (default 100)",
    )
    p_index.add_argument(
        "--patterns",
        nargs="+",
        default=None,
        help="Glob patterns for directories (default: all supported formats)",
    )
    p_index.add_argument(
        "--model",
        default=None,
        help=f"Local E5 model id/path (default {DEFAULT_MODEL})",
    )

    p_index.add_argument(
        "--json", action="store_true", help="Emit statistics and warnings as JSON"
    )
    p_ask = sub.add_parser("ask", help="Ask a question against a saved index")
    p_ask.add_argument(
        "query",
        help="Question in English, Hindi, Hinglish, code-mixed, or any supported language",
    )
    p_ask.add_argument("--index", "-i", required=True, help="Saved index directory")
    p_ask.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=3,
        help="Number of chunks to return (default 3)",
    )
    p_ask.add_argument(
        "--lexical-weight", type=float, default=None, help="BM25 weight override, 0..1"
    )
    p_ask.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Drop results below this combined score",
    )
    p_ask.add_argument("--model", default=None, help="Local E5 model id/path override")
    p_ask.add_argument(
        "--no-answer",
        action="store_true",
        help="Skip the extractive answer and print only ranked chunks",
    )
    p_ask.add_argument(
        "--json", action="store_true", help="Print the full response as JSON"
    )

    p_dl = sub.add_parser(
        "download-model", help="One-time explicit download of the local embedding model"
    )
    p_dl.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model id to fetch (default {DEFAULT_MODEL})",
    )

    p_desktop = sub.add_parser(
        "desktop", help="Launch the offline desktop app window (requires pywebview)"
    )
    p_desktop.add_argument(
        "--home",
        default=None,
        help="Folder for the saved index and logs (default: %%LOCALAPPDATA%%\\LipiData)",
    )
    p_desktop.add_argument(
        "--debug", action="store_true", help="Enable the webview developer tools"
    )

    return parser


def _mark_spans(text: str, spans) -> str:
    """Wrap exact-term highlight spans in ``**...**`` for terminal output."""
    if not spans:
        return text
    pieces: List[str] = []
    cursor = 0
    for span in sorted(spans, key=lambda item: item.get("start", 0)):
        start = int(span.get("start", 0))
        end = int(span.get("end", 0))
        if start < cursor or end <= start or end > len(text):
            continue
        pieces.append(text[cursor:start])
        pieces.append("**" + text[start:end] + "**")
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _format_answer(answer) -> List[str]:
    lines: List[str] = []
    if answer is None or answer.mode == "none" or not answer.summary:
        return lines
    lines.append(f"ANSWER ({answer.label} · {answer.status})")
    primary = answer.primary_source
    if primary is not None:
        badge = "  [CORRECTION]" if primary.is_correction else ""
        lines.append(f"  Source: [{primary.index}] {primary.citation}{badge}")
        if primary.source_link:
            lines.append(f"          {primary.source_link}")
    if getattr(answer, "direct_answer", ""):
        lines.append(f"  Answer: {answer.direct_answer}")
    lines.append("  " + answer.summary)
    if getattr(answer, "sections", ()):
        lines.append("  Sections: " + " | ".join(answer.sections))
    if answer.steps:
        lines.append("  Steps:")
        for number, step in enumerate(answer.steps, 1):
            lines.append(f"    {number}. {step.text} [{step.source_index}]")
    if answer.key_points:
        lines.append("  Key points:")
        for point in answer.key_points:
            lines.append(f"    - {point.text} [{point.source_index}]")
    if answer.table is not None:
        table = answer.table
        badge = "  [CORRECTION]" if table.is_correction else ""
        lines.append(f"  Table: {table.citation} [{table.source_index}]{badge}")
        if table.caption:
            lines.append(f"    {table.caption}")
        header = "    | " + " | ".join(table.headers) + " |"
        lines.append(header)
        lines.append("    | " + " | ".join("---" for _ in table.headers) + " |")
        for row_index, row in enumerate(table.rows):
            marker = ">>" if row_index in table.highlighted_rows else "  "
            lines.append(marker + "  | " + " | ".join(row) + " |")
    if len(answer.sources) > 1:
        lines.append("  Sources:")
        for source in answer.sources:
            badge = "  [CORRECTION]" if source.is_correction else ""
            lines.append(f"    [{source.index}] {source.citation}{badge}")
            if source.source_link:
                lines.append(f"        {source.source_link}")
    lines.append("")
    return lines


def _format_response(response: SearchResponse) -> str:
    analysis = response.analysis
    lines: List[str] = []
    lines.append(
        f"Detected : {analysis.language_name} ({analysis.language}) | "
        f"writing style: {analysis.writing_style} | confidence: {analysis.confidence:.2f} | "
        f"code-mixed: {'yes' if analysis.code_mixed else 'no'}"
    )
    lines.append(f"Query    : {analysis.query}")
    if analysis.transliterated:
        lines.append(f"Translit : {analysis.transliterated}")
    else:
        lines.append("Translit : (not needed)")
    lines.append(
        f"Latency  : {response.latency_ms:.1f} ms | chunks retrieved: {len(response.results)}"
    )
    lines.append("")
    lines.extend(_format_answer(response.answer))
    if not response.results:
        lines.append("No results (index is empty or min_score filtered everything).")
        return "\n".join(lines)
    lines.append("RANKED SOURCES:")
    for result in response.results:
        badge = (
            f"  [CORRECTION: {result.correction_label}]" if result.is_correction else ""
        )
        lines.append(
            f"{result.rank}. score={result.score:.3f} "
            f"(dense={result.dense_score:.3f}, lexical={result.lexical_score:.3f}, "
            f"view={result.best_view})  [{result.doc_id}#{result.chunk_index}]{badge}"
        )
        lines.append(f"   Source: {result.citation or result.title or result.doc_id}")
        if result.source_link:
            lines.append(f"   Link  : {result.source_link}")
        highlighted = _mark_spans(result.text, result.highlights)
        lines.append("   " + highlighted.replace("\n", "\n   "))
        lines.append("")
    return "\n".join(lines).rstrip()


def _cmd_index(args: argparse.Namespace) -> int:
    docs_path = Path(args.docs)
    index_path = Path(args.index)
    existing = (index_path / "manifest.json").is_file()
    if existing:
        embedder = LocalE5Embedder(model_name=args.model) if args.model else None
        retriever = Retriever.load(index_path, embedder=embedder)
        if args.model and retriever.embedder.name != args.model:
            print(
                f"error: index was built with '{retriever.embedder.name}', not '{args.model}'",
                file=sys.stderr,
            )
            return 2
    else:
        embedder = LocalE5Embedder(model_name=args.model) if args.model else None
        retriever = Retriever(
            embedder=embedder,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )

    if docs_path.is_dir():
        doc_ids = retriever.add_directory(docs_path, patterns=args.patterns)
    elif docs_path.is_file():
        doc_ids = [retriever.add_file(docs_path)]
    else:
        print(f"error: documents path not found: {docs_path}", file=sys.stderr)
        return 2

    retriever.save(index_path)
    stats = retriever.stats()
    notes = {
        r["doc_id"]: r["metadata"]["extraction_notes"]
        for r in retriever._records
        if r["doc_id"] in doc_ids and r.get("metadata", {}).get("extraction_notes")
    }
    warning = any(
        x.startswith(("Skipped", "Uncached", "Degraded", "OCR"))
        for items in notes.values()
        for x in items
    )
    if args.json:
        print(
            json.dumps(
                {"stats": stats, "notes": notes, "warning": warning}, ensure_ascii=False
            )
        )
        return 3 if warning else 0
    for name, items in notes.items():
        for note in items:
            print(name, note, file=sys.stderr)
    print(f"Indexed {len(doc_ids)} document(s) from {docs_path}")
    print(
        f"Index: {index_path} | documents={stats['num_documents']} chunks={stats['num_chunks']} "
        f"embedder={stats['embedder']} dim={stats['dimension']}"
    )
    return 3 if warning else 0


def _cmd_ask(args: argparse.Namespace) -> int:
    embedder = LocalE5Embedder(model_name=args.model) if args.model else None
    retriever = Retriever.load(args.index, embedder=embedder)
    response = retriever.search(
        args.query,
        top_k=args.top_k,
        lexical_weight=args.lexical_weight,
        min_score=args.min_score,
        include_answer=not args.no_answer,
    )
    if args.json:
        print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(_format_response(response))
    return 0


def _cmd_download_model(args: argparse.Namespace) -> int:
    print(f"Fetching model weights (one-time setup): {args.model}")
    model = download_model(args.model)
    print(f"Done. The model is now cached locally: {model}")
    print("All further indexing and querying runs offline.")
    return 0


def _cmd_desktop(args: argparse.Namespace) -> int:
    from .desktop import main as desktop_main

    argv: List[str] = []
    if args.home:
        argv += ["--home", args.home]
    if args.debug:
        argv.append("--debug")
    return desktop_main(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _force_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            return _cmd_index(args)
        if args.command == "ask":
            return _cmd_ask(args)
        if args.command == "download-model":
            return _cmd_download_model(args)
        if args.command == "desktop":
            return _cmd_desktop(args)
    except (RuntimeError, ValueError, FileNotFoundError, NotADirectoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
