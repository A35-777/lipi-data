"""Retrieval, persistence and indexing tests for Lipi Data.

Some tests use a tiny deterministic bag-of-words embedder so they run without
the real E5 model.  The end-to-end tests use the session ``retriever`` fixture
(real local multilingual E5 model over ``examples/docs``) and are skipped if
the model is not cached locally.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from lipi_data import (
    DEFAULT_MODEL,
    Document,
    Retriever,
    SearchResponse,
    make_doc_id,
)
from lipi_data.index import _derive_title


class HashingEmbedder:
    """Deterministic hashed bag-of-words embedder for model-free tests."""

    def __init__(self, dim: int = 16, name: str = "fake-hashing") -> None:
        self._dim = int(dim)
        self._name = name
        self.passages: list[str] = []
        self.queries: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed(self, texts):
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self._dim
                matrix[row, bucket] += 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms

    def embed_passages(self, texts):
        self.passages.extend(texts)
        return self._embed(texts)

    def embed_queries(self, texts):
        self.queries.extend(texts)
        return self._embed(texts)


def _fake_retriever(**kwargs):
    embedder = HashingEmbedder()
    return Retriever(embedder=embedder, **kwargs), embedder


# ---------------------------------------------------------------------------
# Defaults, validation and basic bookkeeping (no model needed)
# ---------------------------------------------------------------------------


def test_default_settings(empty_retriever):
    assert empty_retriever.chunk_size == 500
    assert empty_retriever.chunk_overlap == 100
    assert empty_retriever.lexical_weight == 0.10
    assert empty_retriever.is_empty
    assert len(empty_retriever) == 0
    stats = empty_retriever.stats()
    assert stats["num_documents"] == 0
    assert stats["num_chunks"] == 0
    assert stats["dimension"] is None
    # Constructing the retriever does not load the embedding model.
    assert empty_retriever.embedder._model is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 10},
        {"chunk_size": 200, "chunk_overlap": 200},
        {"chunk_size": 200, "chunk_overlap": -1},
        {"lexical_weight": -0.1},
        {"lexical_weight": 1.1},
    ],
)
def test_constructor_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        Retriever(embedder=HashingEmbedder(), **kwargs)


def test_document_validation():
    with pytest.raises(TypeError):
        Document(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Document("text", metadata=["not", "a", "dict"])  # type: ignore[arg-type]
    doc = Document("text", metadata=None)  # type: ignore[arg-type]
    assert doc.metadata == {}


def test_add_text_auto_id_is_deterministic_and_idempotent():
    retriever, embedder = _fake_retriever()
    text = "Alpha beta gamma."
    first = retriever.add_text(text)
    second = retriever.add_text(text)
    assert first == second == make_doc_id(text)
    assert len(retriever) == 1
    assert retriever.stats()["num_documents"] == 1
    # Re-adding replaces the chunk and re-embeds it.
    assert len(embedder.passages) == 2


def test_readding_a_doc_replaces_its_chunks():
    retriever, _ = _fake_retriever(chunk_size=60, chunk_overlap=0)
    long_text = " ".join(f"word{i} talks about topic{i}." for i in range(10))
    retriever.add_text(long_text, doc_id="d1")
    assert len(retriever) > 1

    retriever.add_text("Short replacement text.", doc_id="d1", metadata={"v": 2})
    assert len(retriever) == 1
    docs = retriever.list_documents()
    assert len(docs) == 1
    assert docs[0]["doc_id"] == "d1"
    assert docs[0]["chunks"] == 1
    assert docs[0]["metadata"] == {"v": 2}

    response = retriever.search("replacement", top_k=5, lexical_weight=1.0)
    assert response.results[0].text == "Short replacement text."


def test_replace_false_appends_chunks_for_same_id():
    retriever, _ = _fake_retriever()
    retriever.add_text("Alpha beta.", doc_id="d")
    retriever.add_text("Gamma delta.", doc_id="d", replace=False)
    assert len(retriever) == 2
    assert retriever.list_documents()[0]["chunks"] == 2


def test_whitespace_document_clears_existing_chunks():
    retriever, _ = _fake_retriever()
    retriever.add_text("Keep me.", doc_id="d")
    assert len(retriever) == 1
    retriever.add_text("   \n\t ", doc_id="d")
    assert retriever.is_empty
    assert retriever.list_documents() == []


def test_remove_document():
    retriever, _ = _fake_retriever()
    retriever.add_text("Alpha beta.", doc_id="d1")
    retriever.add_text("Gamma delta.", doc_id="d2")
    assert retriever.remove_document("d1") is True
    assert retriever.remove_document("d1") is False
    assert [d["doc_id"] for d in retriever.list_documents()] == ["d2"]
    response = retriever.search("alpha beta", top_k=5, lexical_weight=1.0)
    assert all(result.doc_id == "d2" for result in response.results)


def test_add_documents_validation_and_duplicate_ids():
    retriever, _ = _fake_retriever()
    assert retriever.add_documents([]) == []
    with pytest.raises(TypeError):
        retriever.add_documents(["not a document"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        retriever.add_documents([Document("Some text", doc_id="   ")])

    retriever.add_documents(
        [
            Document("First version of the note.", doc_id="dup"),
            Document("Second version of the note.", doc_id="dup"),
        ]
    )
    assert len(retriever) == 1
    top = retriever.search("second version", top_k=1, lexical_weight=1.0).results[0]
    assert top.text == "Second version of the note."


# ---------------------------------------------------------------------------
# Titles, metadata, files and directories
# ---------------------------------------------------------------------------


def test_title_derivation_rules():
    assert _derive_title("# My Heading\n\nBody text.") == "My Heading"
    assert _derive_title("## Sub heading ##\n\nBody.") == "Sub heading"
    assert _derive_title("# My Heading\n\nBody", {"title": "Override"}) == "Override"
    assert _derive_title("Plain first line\n\nBody") == "Plain first line"
    assert _derive_title("x" * 130, {"filename": "how-to-save-tax.md"}) == "how to save tax"
    assert _derive_title("x" * 130, {"path": "sub\\my_guide.txt"}) == "my guide"
    assert _derive_title("word " * 40, doc_id="some-topic.txt") == "some topic"
    assert _derive_title("   \n\n") == ""
    assert len(_derive_title("# " + "Long " * 100)) <= 160


def test_title_prefix_is_embedded_but_not_stored():
    retriever, embedder = _fake_retriever()
    text = "Employees can withdraw PF after retirement."
    retriever.add_documents(
        [Document(text, doc_id="pf", metadata={"title": "Retirement Guide"})]
    )
    assert embedder.passages == [f"Retirement Guide\n{text}"]

    response = retriever.search("withdrawal", top_k=1)
    assert response.results[0].text == text
    assert response.results[0].metadata == {"title": "Retirement Guide"}
    assert retriever.list_documents()[0]["title"] == "Retirement Guide"


def test_add_file_metadata_title_and_overrides(tmp_path: Path):
    path = tmp_path / "how-to-save-tax.md"
    path.write_text(
        "# Saving Tax Under Section 80C\n\nInvestments in PPF reduce taxable income.",
        encoding="utf-8",
    )

    retriever, embedder = _fake_retriever()
    doc_id = retriever.add_file(path)
    assert doc_id == path.as_posix()
    doc = retriever.list_documents()[0]
    assert doc["doc_id"] == doc_id
    assert doc["title"] == "Saving Tax Under Section 80C"
    assert doc["metadata"] == {"source": str(path), "filename": "how-to-save-tax.md"}
    assert embedder.passages[0].startswith("Saving Tax Under Section 80C\n")

    custom, _ = _fake_retriever()
    custom_id = custom.add_file(
        path, doc_id="custom", metadata={"title": "Custom Title", "lang": "en"}
    )
    assert custom_id == "custom"
    custom_doc = custom.list_documents()[0]
    assert custom_doc["title"] == "Custom Title"
    assert custom_doc["metadata"] == {
        "source": str(path),
        "filename": "how-to-save-tax.md",
        "title": "Custom Title",
        "lang": "en",
    }

    with pytest.raises(FileNotFoundError):
        retriever.add_file(tmp_path / "missing.md")


def test_add_directory_metadata_order_and_patterns(tmp_path: Path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "guide.md").write_text(
        "# Retirement Guide\n\nEmployees can withdraw PF after retirement.",
        encoding="utf-8",
    )
    (docs / "notes.txt").write_text(
        "Short note about pensions.\n\nPension is paid monthly.", encoding="utf-8"
    )
    (docs / "sub" / "other.txt").write_text("y" * 140, encoding="utf-8")
    (docs / "ignored.json").write_text("{}", encoding="utf-8")

    retriever, _ = _fake_retriever()
    ids = retriever.add_directory(docs)
    assert ids == ["guide.md", "notes.txt", "sub/other.txt"]

    documents = {d["doc_id"]: d for d in retriever.list_documents()}
    assert documents["guide.md"]["title"] == "Retirement Guide"
    assert documents["notes.txt"]["title"] == "Short note about pensions."
    # Long first line -> falls back to the humanised filename.
    assert documents["sub/other.txt"]["title"] == "other"
    assert documents["guide.md"]["metadata"] == {
        "source": str(docs / "guide.md"),
        "path": "guide.md",
        "format": "md",
    }
    assert documents["sub/other.txt"]["metadata"]["path"] == "sub/other.txt"
    assert documents["sub/other.txt"]["metadata"]["format"] == "txt"

    only_md = _fake_retriever()[0]
    assert only_md.add_directory(docs, patterns=["*.md"]) == ["guide.md"]

    with pytest.raises(NotADirectoryError):
        retriever.add_directory(tmp_path / "missing-dir")


# ---------------------------------------------------------------------------
# Search behaviour with the deterministic fake embedder
# ---------------------------------------------------------------------------


def test_empty_retriever_search_returns_no_results_without_embedding():
    retriever, embedder = _fake_retriever()
    response = retriever.search("PF ka paisa kab milega?", top_k=3)
    assert isinstance(response, SearchResponse)
    assert response.results == ()
    assert response.query == "PF ka paisa kab milega?"
    assert response.analysis.language == "hi"
    assert response.analysis.transliterated == "PF का पैसा कब मिलेगा?"
    assert response.top_k == 3
    assert response.latency_ms >= 0.0
    assert embedder.queries == []
    payload = json.loads(json.dumps(response.to_dict(), ensure_ascii=False))
    assert payload["results"] == []
    assert payload["analysis"]["transliterated"] == "PF का पैसा कब मिलेगा?"


@pytest.mark.parametrize(
    "kwargs",
    [{"top_k": 0}, {"top_k": -2}, {"lexical_weight": -0.1}, {"lexical_weight": 1.5}],
)
def test_search_rejects_bad_parameters(empty_retriever, kwargs):
    with pytest.raises(ValueError):
        empty_retriever.search("hello", **kwargs)


def test_search_rejects_empty_or_non_string_query(empty_retriever):
    with pytest.raises(ValueError):
        empty_retriever.search("   ")
    with pytest.raises(TypeError):
        empty_retriever.search(None)  # type: ignore[arg-type]


def test_search_scores_views_lexical_boost_and_filters():
    retriever, embedder = _fake_retriever()
    retriever.add_documents(
        [
            Document(
                "Passport application needs address proof and photos.",
                doc_id="passport",
                metadata={"title": "Passport"},
            ),
            Document(
                "Ration card members can be added at the e-Seva centre.",
                doc_id="ration",
                metadata={"title": "Ration"},
            ),
        ]
    )

    query = "How do I apply for a passport?"
    response = retriever.search(query, top_k=5)
    assert embedder.queries == [query]  # English -> raw view only
    assert [r.doc_id for r in response.results] == ["passport", "ration"]
    assert [r.rank for r in response.results] == [1, 2]
    top, second = response.results
    assert top.score > second.score
    for result in response.results:
        assert 0.0 <= result.dense_score <= 1.0 + 1e-6
        assert 0.0 <= result.lexical_score <= 1.0 + 1e-6
        assert result.score == pytest.approx(
            (1.0 - 0.10) * result.dense_score + 0.10 * result.lexical_score, abs=1e-5
        )
        assert result.best_view == "raw"

    dense_only = retriever.search(query, top_k=2, lexical_weight=0.0)
    assert dense_only.results[0].score == pytest.approx(
        dense_only.results[0].dense_score, abs=1e-6
    )
    lexical_only = retriever.search(query, top_k=2, lexical_weight=1.0)
    assert lexical_only.results[0].doc_id == "passport"
    assert lexical_only.results[0].lexical_score == pytest.approx(1.0)

    threshold = (top.score + second.score) / 2.0
    kept = retriever.search(query, top_k=5, min_score=threshold)
    assert [r.doc_id for r in kept.results] == ["passport"]
    assert kept.results[0].rank == 1
    assert retriever.search(query, top_k=5, min_score=1.1).results == ()


def test_code_mixed_query_embeds_both_views():
    retriever, embedder = _fake_retriever()
    retriever.add_text(
        "Passport application needs address proof and photos.", doc_id="passport"
    )
    query = "passport banane ke liye kya document chahiye"
    response = retriever.search(query, top_k=1)

    assert len(response.analysis.views) == 2
    assert [v.kind for v in response.analysis.views] == ["raw", "transliterated"]
    assert embedder.queries == [
        query,
        response.analysis.transliterated,
    ]
    assert response.results[0].doc_id == "passport"
    assert response.results[0].best_view in {"raw", "transliterated"}


# ---------------------------------------------------------------------------
# Persistence with the fake embedder
# ---------------------------------------------------------------------------


def _saved_fake_index(tmp_path: Path):
    embedder = HashingEmbedder()
    retriever = Retriever(embedder=embedder, chunk_size=120, chunk_overlap=20)
    retriever.add_documents(
        [
            Document(
                "# Alpha Guide\n\nAlpha beta gamma delta epsilon zeta eta theta iota kappa "
                "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega.",
                doc_id="alpha",
                metadata={"title": "Alpha Guide", "kind": "guide"},
            ),
            Document(
                "Ration card members can be added at the e-Seva centre.",
                doc_id="ration",
                metadata={"title": "Ration"},
            ),
        ]
    )
    index_dir = tmp_path / "index"
    retriever.save(index_dir)
    return retriever, index_dir


def test_save_load_roundtrip(tmp_path: Path):
    retriever, index_dir = _saved_fake_index(tmp_path)

    assert (index_dir / "manifest.json").is_file()
    assert (index_dir / "chunks.jsonl").is_file()
    assert (index_dir / "vectors.npy").is_file()

    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "lipi-data-index"
    assert manifest["embedder"] == "fake-hashing"
    assert manifest["chunk_size"] == 120
    assert manifest["chunk_overlap"] == 20
    assert manifest["lexical_weight"] == 0.10
    assert manifest["num_chunks"] == len(retriever)
    assert manifest["dimension"] == 16

    lines = [
        json.loads(line)
        for line in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == len(retriever)
    assert lines[0]["title"] == "Alpha Guide"
    vectors = np.load(index_dir / "vectors.npy")
    assert vectors.shape == (len(retriever), 16)

    loaded = Retriever.load(index_dir, embedder=HashingEmbedder())
    assert loaded.stats() == retriever.stats()
    assert len(loaded) == len(retriever)

    for query in ("alpha beta gamma", "ration card members"):
        before = retriever.search(query, top_k=3).to_dict()
        after = loaded.search(query, top_k=3).to_dict()
        assert before["results"] == after["results"]
        assert before["analysis"] == after["analysis"]
        assert before["query"] == after["query"]


def test_empty_index_save_and_load(tmp_path: Path):
    retriever = Retriever(embedder=HashingEmbedder())
    index_dir = tmp_path / "empty-index"
    assert retriever.save(index_dir) == index_dir

    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_chunks"] == 0
    assert manifest["dimension"] is None

    loaded = Retriever.load(index_dir, embedder=HashingEmbedder())
    assert loaded.is_empty
    assert loaded.stats()["dimension"] is None
    response = loaded.search("anything at all", top_k=3)
    assert response.results == ()
    assert not (index_dir / "vectors.tmp.npy").exists()
    assert not (index_dir / "chunks.jsonl.tmp").exists()


def test_load_rejects_embedder_mismatch(tmp_path: Path):
    _, index_dir = _saved_fake_index(tmp_path)
    with pytest.raises(ValueError, match="built with embedder"):
        Retriever.load(index_dir, embedder=HashingEmbedder(name="other-embedder"))


def test_search_rejects_embedder_dimension_mismatch(tmp_path: Path):
    _, index_dir = _saved_fake_index(tmp_path)
    loaded = Retriever.load(index_dir, embedder=HashingEmbedder(dim=8, name="fake-hashing"))
    with pytest.raises(ValueError, match="dimension mismatch"):
        loaded.search("alpha beta", top_k=3)


def test_load_rejects_missing_or_corrupt_index(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        Retriever.load(tmp_path / "does-not-exist")

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "manifest.json").write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported index format"):
        Retriever.load(bad, embedder=HashingEmbedder())

    _, index_dir = _saved_fake_index(tmp_path)
    manifest_path = index_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dimension"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="dimension"):
        Retriever.load(index_dir, embedder=HashingEmbedder())


# ---------------------------------------------------------------------------
# End-to-end retrieval with the real local multilingual E5 model
# ---------------------------------------------------------------------------


def test_index_stats_and_titles(retriever):
    stats = retriever.stats()
    assert stats["num_documents"] == 16
    assert stats["embedder"] == DEFAULT_MODEL
    assert stats["dimension"] == 384
    assert stats["chunk_size"] == 500
    assert stats["chunk_overlap"] == 100
    assert stats["lexical_weight"] == 0.10
    assert stats["num_chunks"] == len(retriever)
    assert stats["num_chunks"] > stats["num_documents"]

    docs = retriever.list_documents()
    assert len(docs) == 16
    titles = {doc["doc_id"]: doc["title"] for doc in docs}
    assert titles["epfo-pf-withdrawal.md"] == "EPFO Provident Fund (PF) Withdrawal Rules"
    assert titles["aadhaar-update.md"] == "Updating Aadhaar Details Online"
    assert titles["passport.md"] == "Passport Application, Documents and Police Verification"
    assert titles["post-office-savings-schemes.pdf"].startswith("Sukanya Samriddhi Yojana")
    assert all(
        doc["metadata"]["format"] in {"md", "pdf", "txt"} for doc in docs
    )
    formats = {doc["doc_id"]: doc["metadata"]["format"] for doc in docs}
    assert formats["post-office-savings-schemes.pdf"] == "pdf"
    assert formats["savings-schemes.md"] == "md"


# (query, expected doc id) -- every one of these ranks the expected document #1.
TOP1_QUERIES = [
    # English
    ("english", "How can I withdraw my PF money after leaving my job?", "epfo-pf-withdrawal.md"),
    ("english", "What documents are needed for a fresh passport?", "passport.md"),
    ("english", "What is the fee for updating the address on Aadhaar online?", "aadhaar-update.md"),
    # Hinglish / code-mixed
    ("hinglish", "PF ka paisa kab milega?", "epfo-pf-withdrawal.md"),
    ("hinglish", "EPFO se PF withdrawal kaise kare, document kya chahiye?", "epfo-pf-withdrawal.md"),
    ("hinglish", "mera Aadhaar card update kaise kare", "aadhaar-update.md"),
    ("hinglish", "passport banane ke liye kya document chahiye", "passport.md"),
    ("hinglish", "PM Kisan ka paisa kitne din mein aata hai", "pm-kisan.md"),
    ("hinglish", "MGNREGA job card kaise banaye", "mgnrega-job-card.md"),
    # Hindi (Devanagari)
    ("hindi", "मेरा पीएफ का पैसा कब मिलेगा?", "epfo-pf-withdrawal.md"),
    ("hindi", "आधार कार्ड में मोबाइल नंबर कैसे बदलें?", "aadhaar-update.md"),
    ("hindi", "आयकर रिफंड कब आएगा?", "income-tax-refund.md"),
    ("hindi", "पीएम किसान का पैसा कितने दिन में आता है?", "pm-kisan.md"),
    # Other Indian languages (native script)
    ("marathi", "माझं पीएफ पैसे कधी मिळतील?", "epfo-pf-withdrawal.md"),
    ("bengali", "আমার পিএফ টাকা কবে পাব?", "epfo-pf-withdrawal.md"),
    ("bengali", "আধার কার্ডে মোবাইল নম্বর কীভাবে বদলাব?", "aadhaar-update.md"),
    ("tamil", "ஆதார் அட்டையில் மொபைல் எண்ணை எப்படி மாற்றுவது?", "aadhaar-update.md"),
    ("telugu", "నా పీఎఫ్ డబ్బు ఎప్పుడు వస్తుంది?", "epfo-pf-withdrawal.md"),
    ("kannada", "ಆಧಾರ್ ಕಾರ್ಡ್‌ನಲ್ಲಿ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ಹೇಗೆ ಬದಲಿಸುವುದು?", "aadhaar-update.md"),
    ("gujarati", "આધાર કાર્ડમાં મોબાઇલ નંબર કેવી રીતે બદલવો?", "aadhaar-update.md"),
    ("punjabi", "ਮੇਰੇ ਪੀਐਫ ਦੇ ਪੈਸੇ ਕਦੋਂ ਮਿਲਣਗੇ?", "epfo-pf-withdrawal.md"),
    ("malayalam", "എന്റെ പിഎഫ് പണം എപ്പോൾ ലഭിക്കും?", "epfo-pf-withdrawal.md"),
    ("odia", "ମୋର ପିଏଫ ଟଙ୍କା କେବେ ମିଳିବ?", "epfo-pf-withdrawal.md"),
]


@pytest.mark.parametrize(
    ("query", "expected"),
    [(query, expected) for _, query, expected in TOP1_QUERIES],
    ids=[f"{lang}:{expected}" for lang, _, expected in TOP1_QUERIES],
)
def test_multilingual_queries_rank_expected_document_first(retriever, query, expected):
    response = retriever.search(query, top_k=3)
    ranked = [result.doc_id for result in response.results]
    assert ranked, f"no results for {query!r}"
    assert ranked[0] == expected, f"{query!r} -> {ranked}"
    assert expected in ranked
    assert [result.rank for result in response.results] == list(range(1, len(ranked) + 1))
    scores = [result.score for result in response.results]
    assert scores == sorted(scores, reverse=True)
    assert response.results[0].best_view in {"raw", "transliterated"}
    assert response.analysis.language


def test_hard_queries_keep_expected_document_in_top3(retriever):
    for query, expected in [
        ("पीएम आवास योजना में किस्त कब मिलती है?", "pmay-housing.md"),
        ("நான் என் PF பணத்தை எப்போது பெறுவேன்?", "epfo-pf-withdrawal.md"),
    ]:
        ranked = [r.doc_id for r in retriever.search(query, top_k=3).results]
        assert expected in ranked, f"{query!r} -> {ranked}"


def test_hinglish_query_analysis_and_both_views(retriever):
    response = retriever.search(
        "EPFO se PF withdrawal kaise kare, document kya chahiye?", top_k=3
    )
    analysis = response.analysis
    assert analysis.language == "hi"
    assert analysis.writing_style == "romanized"
    assert analysis.code_mixed is True
    assert analysis.transliterated is not None
    assert analysis.transliterated != analysis.query
    assert [view.kind for view in analysis.views] == ["raw", "transliterated"]
    assert analysis.views[0].text == analysis.query
    assert analysis.views[1].text == analysis.transliterated
    assert response.results[0].doc_id == "epfo-pf-withdrawal.md"
    assert response.results[0].best_view in {"raw", "transliterated"}


def test_native_hindi_query_is_not_transliterated(retriever):
    response = retriever.search("आधार कार्ड में मोबाइल नंबर कैसे बदलें?", top_k=3)
    analysis = response.analysis
    assert analysis.language == "hi"
    assert analysis.writing_style == "native"
    assert analysis.transliterated is None
    assert [view.kind for view in analysis.views] == ["raw"]
    assert response.results[0].doc_id == "aadhaar-update.md"


def test_real_search_scores_top_k_and_min_score(retriever):
    query = "What documents are needed for a fresh passport?"
    full = retriever.search(query, top_k=5)
    assert len(full.results) == 5
    assert full.results[0].doc_id == "passport.md"

    previous = None
    for result in full.results:
        assert 0.0 <= result.dense_score <= 1.0 + 1e-5
        assert 0.0 <= result.lexical_score <= 1.0 + 1e-5
        expected = (
            (1.0 - retriever.lexical_weight) * result.dense_score
            + retriever.lexical_weight * result.lexical_score
        )
        assert result.score == pytest.approx(expected, abs=1e-4)
        if previous is not None:
            assert previous >= result.score
        previous = result.score

    single = retriever.search(query, top_k=1)
    assert len(single.results) == 1
    assert single.results[0].score == pytest.approx(full.results[0].score, abs=1e-6)

    everything = retriever.search(query, top_k=1000)
    assert len(everything.results) == len(retriever)

    assert retriever.search(query, top_k=5, min_score=1.01).results == ()

    payload = json.loads(json.dumps(full.to_dict(), ensure_ascii=False))
    assert payload["query"] == query
    assert payload["results"][0]["doc_id"] == "passport.md"
    assert payload["analysis"]["language"] == "en"


def test_saved_index_reloads_with_default_embedder(retriever, tmp_path: Path):
    index_dir = tmp_path / "real-index"
    retriever.save(index_dir)

    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "lipi-data-index"
    assert manifest["embedder"] == DEFAULT_MODEL
    assert manifest["chunk_size"] == 500
    assert manifest["chunk_overlap"] == 100
    assert manifest["num_chunks"] == len(retriever)

    loaded = Retriever.load(index_dir)
    assert loaded.embedder.name == DEFAULT_MODEL
    assert loaded.stats() == retriever.stats()

    query = "EPFO se PF withdrawal kaise kare, document kya chahiye?"
    expected = retriever.search(query, top_k=3)
    actual = loaded.search(query, top_k=3)
    assert [r.doc_id for r in actual.results] == [r.doc_id for r in expected.results]
    assert actual.results[0].doc_id == "epfo-pf-withdrawal.md"
    assert [r.rank for r in actual.results] == [1, 2, 3]
    for got, want in zip(actual.results, expected.results):
        assert got.text == want.text
        assert got.chunk_index == want.chunk_index
        assert got.metadata == want.metadata
        assert got.best_view == want.best_view
        assert got.score == pytest.approx(want.score, abs=1e-5)
