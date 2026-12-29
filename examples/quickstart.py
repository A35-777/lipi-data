"""Quickstart: index English documents locally and query in many languages.

Run (offline, using the cached local model)::

    python examples/quickstart.py

If the local embedding model has not been fetched yet, run this once::

    python -m lipi_data download-model

No network access happens at index or query time once the model is cached.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from lipi_data import Retriever  # noqa: E402

QUERIES = [
    "How can I withdraw my PF money after leaving my job?",
    "EPFO se PF withdrawal kaise kare, document kya chahiye?",
    "mera Aadhaar card update kaise kare",
    "1 saal ki time deposit par kitna interest rate milta hai?",
    "Sukanya Samriddhi Yojana interest rate kya hai?",
    "मेरा पीएफ का पैसा कब मिलेगा?",
    "आधार कार्ड में मोबाइल नंबर कैसे बदलें?",
    "ஆதார் அட்டையில் மொபைல் எண்ணை எப்படி மாற்றுவது?",
    "பாஸ்போர்ட்டுக்கு என்ன ஆவணங்கள் தேவை?",
    "সুকন্যা সমৃদ্ধি যোজনার সুদের হার কত?",
    "ನನ್ನ PF ಹಣವನ್ನು ಯಾವಾಗ ಪಡೆಯಬಹುದು?",
]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="lipi-data-quickstart-") as tmp:
        index_dir = Path(tmp) / "index"

        # 1. Index the bundled English documents (chunk 500 / overlap 100).
        retriever = Retriever()
        doc_ids = retriever.add_directory(ROOT / "docs")
        retriever.save(index_dir)
        stats = retriever.stats()
        print(f"Indexed {len(doc_ids)} documents from {ROOT / 'docs'}")
        print(
            f"Index saved to {index_dir} | documents={stats['num_documents']} "
            f"chunks={stats['num_chunks']} dim={stats['dimension']} "
            f"embedder={stats['embedder']}"
        )
        print()

        # 2. Reload from disk (reusing the already-loaded local embedder here).
        loaded = Retriever.load(index_dir, embedder=retriever.embedder)

        # 3. Ask in English, Hinglish, code-mixed, Hindi and other languages.
        for query in QUERIES:
            response = loaded.search(query, top_k=2)
            analysis = response.analysis
            print(f"Q: {analysis.query}")
            print(
                f"   language={analysis.language_name} ({analysis.language}) "
                f"style={analysis.writing_style} code_mixed={analysis.code_mixed} "
                f"confidence={analysis.confidence:.2f}"
            )
            if analysis.transliterated:
                print(f"   transliterated: {analysis.transliterated}")
            answer = response.answer
            if answer is not None and answer.mode != "none":
                source = answer.primary_source
                if source is not None:
                    badge = " [CORRECTION]" if source.is_correction else ""
                    print(f"   ANSWER [{answer.mode}] source: {source.citation}{badge}")
                    if source.source_link:
                        print(f"          {source.source_link}")
                print(f"   {answer.summary}")
                if getattr(answer, "direct_answer", ""):
                    print(f"     exact answer: {answer.direct_answer}")
                if getattr(answer, "sections", ()):
                    print(f"     sections: {' | '.join(answer.sections)}")
                for step in answer.steps:
                    print(f"     step: {step.text} [{step.source_index}]")
                for point in answer.key_points:
                    print(f"     point: {point.text} [{point.source_index}]")
                if answer.table is not None:
                    table = answer.table
                    print(f"     table: {table.citation} (highlighted rows: {table.highlighted_rows})")
            for result in response.results:
                snippet = result.text
                if len(snippet) > 150:
                    snippet = snippet[:147] + "..."
                print(
                    f"   {result.rank}. {result.doc_id}  score={result.score:.3f} "
                    f"(dense={result.dense_score:.3f}, lexical={result.lexical_score:.3f}, "
                    f"view={result.best_view})"
                )
                print(f"      {result.citation}")
                print(f"      {snippet}")
            print()


if __name__ == "__main__":
    main()
