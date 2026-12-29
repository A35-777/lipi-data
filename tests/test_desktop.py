"""Tests for the desktop app backend (no real model or GUI required)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pytest

from lipi_data import DEFAULT_MODEL
from lipi_data import desktop as desktop_mod
from lipi_data.desktop import DesktopBackend, HTML_TEMPLATE


class HashingEmbedder:
    """Tiny deterministic bag-of-words embedder used instead of E5."""

    def __init__(self, dim: int = 32, name: str = "fake-hashing") -> None:
        self._dim = int(dim)
        self._name = name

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
        return self._embed(texts)

    def embed_queries(self, texts):
        return self._embed(texts)


@pytest.fixture()
def fake_desktop(monkeypatch, tmp_path):
    """Patch the desktop backend with fake embedder and sample docs."""
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "aadhaar.md").write_text(
        "# Aadhaar Update\n\nAadhaar holders can update mobile number online.",
        encoding="utf-8",
    )
    (samples / "passport.md").write_text(
        "# Passport Documents\n\nDocuments required for a passport include proof of address.",
        encoding="utf-8",
    )
    monkeypatch.setattr(desktop_mod, "bundled_docs_dir", lambda: samples)
    embedder = HashingEmbedder()
    monkeypatch.setattr(desktop_mod, "build_embedder", lambda: embedder)

    def make(home: Path, **kwargs) -> DesktopBackend:
        backend = DesktopBackend(home=home, **kwargs)
        backend.wait_ready()
        return backend

    return {"samples": samples, "embedder": embedder, "make": make}


def test_startup_builds_sample_index_and_persists(tmp_path, fake_desktop):
    home = tmp_path / "home"
    backend = fake_desktop["make"](home)
    state = backend.wait_ready()
    assert state["ready"] is True
    assert state["error"] is None
    assert state["warning"] is None
    assert state["documents"] == 2
    assert state["chunks"] == 2
    assert state["dimension"] == 32
    assert state["embedder"] == "fake-hashing"
    assert state["source"] == "sample"
    assert "sample" in state["source_label"].lower()
    assert state["sample_available"] is True
    assert state["index_dir"] == str(home / "index")
    assert (home / "index" / "manifest.json").is_file()
    assert (home / "index" / "chunks.jsonl").is_file()
    assert (home / "index" / "vectors.npy").is_file()
    meta = json.loads((home / "app_state.json").read_text(encoding="utf-8"))
    assert meta["source"] == "sample"


def test_search_returns_response_dict_and_titles(tmp_path, fake_desktop):
    backend = fake_desktop["make"](tmp_path / "home")
    result = backend.search("passport documents required", 3)
    assert result["ok"] is True
    response = result["response"]
    assert set(["query", "analysis", "results", "top_k", "latency_ms"]).issubset(response)
    assert response["top_k"] == 3
    top = response["results"][0]
    assert top["doc_id"] == "passport.md"
    assert top["title"] == "Passport Documents"
    assert top["rank"] == 1
    assert 0.0 <= top["lexical_score"] <= 1.0
    assert "score" in top and "dense_score" in top
    # Every search returns a cited, highlighted extractive answer.
    answer = response["answer"]
    assert answer is not None
    assert answer["mode"] in {"general", "steps", "table"}
    assert answer["summary"].endswith("[1]")
    assert answer["primary_source"]["doc_id"] == "passport.md"
    assert answer["primary_source"]["index"] == 1
    assert answer["summary_segments"][0]["highlight"] is True
    assert answer["highlights"][0]["primary"] is True
    assert answer["highlights"][0]["text"] == answer["summary_segments"][0]["text"]
    assert answer["sources"][0]["doc_id"] == "passport.md"
    assert top["citation"].startswith("Passport Documents")
    assert top["source_link"].startswith("file:///")
    # Search results are JSON-serialisable end to end.
    json.dumps(result, ensure_ascii=False)

    # Blank query and top_k clamping are handled gracefully.
    blank = backend.search("   ", 3)
    assert blank["ok"] is False
    assert blank["error"]
    clamped = backend.search("aadhaar mobile update", 99)
    assert clamped["ok"] is True
    assert clamped["response"]["top_k"] == 10
    assert len(clamped["response"]["results"]) <= 2


def test_existing_index_is_reloaded_not_rebuilt(tmp_path, fake_desktop):
    home = tmp_path / "home"
    first = fake_desktop["make"](home)
    (home / "app_state.json").write_text(
        json.dumps({"source": "folder", "source_label": "D:\\my docs"}), encoding="utf-8"
    )
    second = fake_desktop["make"](home)
    state = second.wait_ready()
    assert state["documents"] == 2
    assert state["source"] == "folder"
    assert state["source_label"] == "D:\\my docs"
    assert second.search("aadhaar", 2)["ok"] is True
    # A fresh backend over a missing-index home builds samples again.
    other = fake_desktop["make"](tmp_path / "home2")
    assert other.wait_ready()["source"] == "sample"


def test_index_folder_replaces_index_and_load_samples_restores(tmp_path, fake_desktop):
    home = tmp_path / "home"
    backend = fake_desktop["make"](home)
    docs_dir = tmp_path / "my-docs"
    (docs_dir / "nested").mkdir(parents=True)
    (docs_dir / "pf.md").write_text(
        "# PF Withdrawal Rules\n\nMembers can withdraw PF money after leaving a job.",
        encoding="utf-8",
    )
    (docs_dir / "nested" / "notes.txt").write_text(
        "Passport documents and address proof notes.", encoding="utf-8"
    )
    result = backend.index_folder(docs_dir)
    assert result["ok"] is True
    state = result["state"]
    assert state["source"] == "folder"
    assert state["source_label"] == str(docs_dir)
    assert state["documents"] == 2
    assert state["chunks"] == 2
    found = backend.search("PF withdrawal money job", 2)
    assert found["ok"] is True
    assert found["response"]["results"][0]["doc_id"] == "pf.md"
    assert found["response"]["results"][0]["title"] == "PF Withdrawal Rules"
    assert json.loads((home / "app_state.json").read_text(encoding="utf-8"))["source"] == "folder"

    restored = backend.load_samples()
    assert restored["ok"] is True
    assert restored["state"]["source"] == "sample"
    assert restored["state"]["documents"] == 2
    assert backend.search("aadhaar", 2)["response"]["results"][0]["doc_id"] == "aadhaar.md"


def test_index_folder_includes_pdf_with_page_citations(tmp_path, fake_desktop):
    backend = fake_desktop["make"](tmp_path / "home")
    docs_dir = tmp_path / "pdf-docs"
    docs_dir.mkdir()
    sample_pdf = Path(__file__).resolve().parents[1] / "examples" / "docs" / "post-office-savings-schemes.pdf"
    (docs_dir / "savings.pdf").write_bytes(sample_pdf.read_bytes())
    (docs_dir / "notes.md").write_text("# Notes\n\nPassport notes.", encoding="utf-8")

    result = backend.index_folder(docs_dir)
    assert result["ok"] is True
    assert result["state"]["documents"] == 2
    found = backend.search("Sukanya Samriddhi Yojana interest rate", 10)
    assert found["ok"] is True
    response = found["response"]
    top = response["results"][0]
    assert top["doc_id"] == "savings.pdf"
    assert top["page_start"] == 1
    assert "p. 1" in top["citation"]
    assert top["source_link"].startswith("file:///") and top["source_link"].endswith("#page=1")
    table_hits = [r for r in response["results"] if r["kind"] == "table"]
    assert table_hits and table_hits[0]["page_start"] == 1
    assert table_hits[0]["table"]["headers"][0] == "Scheme"
    answer = response["answer"]
    assert answer["mode"] == "table"
    assert answer["primary_source"]["page_start"] == 1
    assert tuple(answer["table"]["highlighted_rows"]) == (0,)
    assert "8.2%" in answer["summary"]
    assert answer["direct_answer"] == "8.2% per year"


def test_open_source_opens_indexed_files_only(tmp_path, fake_desktop, monkeypatch):
    backend = fake_desktop["make"](tmp_path / "home")
    opened = []
    monkeypatch.setattr(desktop_mod.sys, "platform", "win32")
    monkeypatch.setattr(desktop_mod.os, "startfile", lambda p: opened.append(("startfile", p)), raising=False)
    monkeypatch.setattr(desktop_mod.webbrowser, "open", lambda url: opened.append(("browser", url)) or True)

    # Markdown source opens in the default desktop application.
    md = backend.open_source("passport.md")
    assert md["ok"] is True
    assert md["link"].startswith("file:///")
    assert opened[-1][0] == "startfile" and opened[-1][1].endswith("passport.md")

    # PDF source with a page opens the page-anchored link in the browser.
    docs_dir = tmp_path / "pdf-docs"
    docs_dir.mkdir()
    sample_pdf = Path(__file__).resolve().parents[1] / "examples" / "docs" / "post-office-savings-schemes.pdf"
    (docs_dir / "savings.pdf").write_bytes(sample_pdf.read_bytes())
    assert backend.index_folder(docs_dir)["ok"] is True
    pdf = backend.open_source("savings.pdf", 2)
    assert pdf["ok"] is True
    assert pdf["page"] == 2
    assert pdf["link"].startswith("file:///") and pdf["link"].endswith("#page=2")
    assert opened[-1] == ("browser", pdf["link"])

    # Unknown documents, blank ids and missing files are rejected cleanly.
    assert backend.open_source("not-in-index.md")["ok"] is False
    assert backend.open_source("")["ok"] is False
    assert backend.open_source(None)["ok"] is False
    (docs_dir / "savings.pdf").unlink()
    missing = backend.open_source("savings.pdf", 1)
    assert missing["ok"] is False
    assert "not found" in missing["error"].lower()


def test_index_dropped_files_and_folders(tmp_path, fake_desktop):
    backend = fake_desktop["make"](tmp_path / "home")
    drop_dir = tmp_path / "drop"
    drop_dir.mkdir()
    sample_pdf = Path(__file__).resolve().parents[1] / "examples" / "docs" / "post-office-savings-schemes.pdf"
    pdf = drop_dir / "savings.pdf"
    pdf.write_bytes(sample_pdf.read_bytes())
    md = drop_dir / "passport.md"
    md.write_text("# Passport Notes\n\nPassport documents include address proof.", encoding="utf-8")
    unsupported = drop_dir / "photo.png"
    unsupported.write_bytes(b"\x89PNG\r\n")

    # Dropping individual files indexes the supported ones and reports the rest.
    result = backend.index_dropped([str(md), str(pdf), str(unsupported)])
    assert result["ok"] is True
    assert result["indexed"] == 2
    assert any("photo.png" in item for item in result["skipped"])
    state = result["state"]
    assert state["source"] == "folder"
    assert state["documents"] == 2
    assert state["source_label"].startswith("Dropped files:")
    found = backend.search("Sukanya Samriddhi Yojana interest rate", 10)
    assert found["ok"] is True
    top = found["response"]["results"][0]
    assert top["doc_id"] == "savings.pdf"
    assert top["page_start"] == 1
    assert found["response"]["answer"]["mode"] == "table"
    assert found["response"]["answer"]["primary_source"]["page_start"] == 1

    # Dropping a folder scans it recursively and replaces the index.
    folder = tmp_path / "my-folder"
    (folder / "nested").mkdir(parents=True)
    (folder / "pf.md").write_text("# PF Rules\n\nMembers can withdraw PF after leaving a job.", encoding="utf-8")
    (folder / "nested" / "notes.txt").write_text("Passport notes and address proof.", encoding="utf-8")
    (folder / "ignore.docx").write_bytes(b"not supported")
    folder_result = backend.index_dropped([str(folder)])
    assert folder_result["ok"] is True
    assert folder_result["indexed"] == 2
    assert folder_result["state"]["documents"] == 2
    assert folder_result["state"]["source_label"] == str(folder)
    ids = sorted(doc["doc_id"] for doc in backend._retriever.list_documents())
    assert ids == ["nested/notes.txt", "pf.md"]
    assert backend.search("PF withdrawal job", 2)["response"]["results"][0]["doc_id"] == "pf.md"


def test_index_dropped_rejects_empty_unsupported_and_missing(tmp_path, fake_desktop):
    backend = fake_desktop["make"](tmp_path / "home")
    before = backend.wait_ready()

    empty = backend.index_dropped([])
    assert empty["ok"] is False
    assert "No files or folders" in empty["error"]

    missing = backend.index_dropped([str(tmp_path / "nope.md")])
    assert missing["ok"] is False
    assert "could not be found" in missing["error"].lower()

    unsupported_dir = tmp_path / "unsupported"
    unsupported_dir.mkdir()
    (unsupported_dir / "image.png").write_bytes(b"\x89PNG")
    unsupported = backend.index_dropped([str(unsupported_dir)])
    assert unsupported["ok"] is False
    assert "No .txt, .md, .markdown or .pdf" in unsupported["error"]
    assert unsupported["state"]["documents"] == before["documents"]
    assert backend.search("passport", 2)["ok"] is True


def test_on_files_dropped_indexes_and_notifies_ui(tmp_path, fake_desktop):
    backend = fake_desktop["make"](tmp_path / "home")
    scripts = []

    class FakeWindow:
        def evaluate_js(self, script):
            scripts.append(script)
            return True

    backend.attach_window(FakeWindow())
    dropped = tmp_path / "dropped.md"
    dropped.write_text("# Dropped Guide\n\nDropped documents explain passport rules.", encoding="utf-8")
    backend.on_files_dropped(
        {"type": "drop", "dataTransfer": {"files": [{"name": "dropped.md", "pywebviewFullPath": str(dropped)}]}}
    )
    assert scripts and scripts[-1].startswith("window.lipiOnDrop && window.lipiOnDrop(")
    assert "dropped.md" in scripts[-1]
    assert backend.wait_ready()["documents"] == 1
    assert backend.search("passport rules", 2)["response"]["results"][0]["doc_id"] == "dropped.md"

    # An empty drop reports an error to the UI and keeps the index.
    backend.on_files_dropped({"type": "drop", "dataTransfer": {"files": []}})
    assert "No files or folders were dropped" in scripts[-1]
    assert backend.wait_ready()["documents"] == 1


def test_bad_folder_keeps_previous_index(tmp_path, fake_desktop):
    backend = fake_desktop["make"](tmp_path / "home")
    before = backend.wait_ready()

    empty = tmp_path / "empty"
    empty.mkdir()
    result = backend.index_folder(empty)
    assert result["ok"] is False
    assert "No .txt, .md, .markdown or .pdf" in result["error"]
    assert result["state"]["source"] == before["source"]
    assert result["state"]["documents"] == before["documents"]
    assert backend.search("passport", 2)["ok"] is True

    blank = tmp_path / "blank"
    blank.mkdir()
    (blank / "empty.md").write_text("   \n\n", encoding="utf-8")
    result = backend.index_folder(blank)
    assert result["ok"] is False
    assert "no readable text" in result["error"].lower()
    assert result["state"]["documents"] == before["documents"]

    missing = backend.index_folder(tmp_path / "does-not-exist")
    assert missing["ok"] is False
    assert "not found" in missing["error"].lower()

    bad_arg = backend.index_folder(None)
    assert bad_arg["ok"] is False
    assert "No folder" in bad_arg["error"]


def test_corrupt_saved_index_is_rebuilt_with_warning(tmp_path, fake_desktop):
    home = tmp_path / "home"
    fake_desktop["make"](home)
    (home / "index" / "manifest.json").write_text("{not valid json", encoding="utf-8")
    backend = fake_desktop["make"](home)
    state = backend.wait_ready()
    assert state["error"] is None
    assert state["source"] == "sample"
    assert state["documents"] == 2
    assert state["warning"] and "rebuilt" in state["warning"].lower()
    assert (home / "index" / "manifest.json").read_text(encoding="utf-8").startswith("{")


def test_startup_error_when_model_unavailable(tmp_path, monkeypatch, fake_desktop):
    home = tmp_path / "home"
    monkeypatch.setattr(
        desktop_mod, "build_embedder", lambda: (_ for _ in ()).throw(RuntimeError("offline model missing"))
    )
    backend = DesktopBackend(home=home)
    state = backend.wait_ready()
    assert state["ready"] is True
    assert state["error"] and "offline model missing" in state["error"]
    assert state["documents"] == 0
    result = backend.search("anything", 2)
    assert result["ok"] is False
    assert "offline model missing" in result["error"]
    # Indexing also fails cleanly and keeps the error message.
    bad = backend.index_folder(tmp_path)
    assert bad["ok"] is False
    assert "offline model missing" in bad["error"]


def test_choose_folder_bridge(tmp_path, fake_desktop, monkeypatch):
    backend = fake_desktop["make"](tmp_path / "home")
    assert backend.choose_folder()["ok"] is False  # no window attached yet

    class FakeDialog:
        FOLDER = 20

    class FakeWebview:
        FileDialog = FakeDialog

    monkeypatch.setattr(desktop_mod, "_import_webview", lambda: FakeWebview)
    calls = []

    class FakeWindow:
        def __init__(self, result=None, exc=None):
            self.result = result
            self.exc = exc

        def create_file_dialog(self, kind):
            calls.append(kind)
            if self.exc:
                raise self.exc
            return self.result

    backend.attach_window(FakeWindow(result=(str(tmp_path),)))
    picked = backend.choose_folder()
    assert picked == {"ok": True, "path": str(tmp_path)}
    assert calls == [20]

    backend.attach_window(FakeWindow(result=None))
    assert backend.choose_folder() == {"ok": False, "cancelled": True}

    backend.attach_window(FakeWindow(exc=RuntimeError("no dialog")))
    failed = backend.choose_folder()
    assert failed["ok"] is False
    assert "no dialog" in failed["error"]


def test_open_index_folder_starts_explorer_on_windows(tmp_path, fake_desktop, monkeypatch):
    backend = fake_desktop["make"](tmp_path / "home")
    opened = []
    monkeypatch.setattr(desktop_mod.sys, "platform", "win32")
    monkeypatch.setattr(desktop_mod.os, "startfile", lambda p: opened.append(p), raising=False)
    assert backend.open_index_folder() == {"ok": True}
    assert opened == [str(backend.index_dir)]
    assert backend.index_dir.is_dir()


def test_smoke_done_writes_result_and_closes_window(tmp_path, fake_desktop):
    smoke_out = tmp_path / "smoke" / "out.json"
    backend = fake_desktop["make"](tmp_path / "home", smoke=True, smoke_out=smoke_out)
    destroyed = []

    class FakeWindow:
        def destroy(self):
            destroyed.append(True)

    backend.attach_window(FakeWindow())
    reply = backend.smoke_done({"ok": True, "top_doc": "passport.md", "result_count": 2})
    assert reply == {"ok": True}
    assert backend.smoke_result["top_doc"] == "passport.md"
    assert backend.smoke_result["state"]["documents"] == 2
    deadline = time.time() + 2.0
    while not destroyed and time.time() < deadline:
        time.sleep(0.02)
    assert destroyed == [True]
    payload = json.loads(smoke_out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["state"]["chunks"] == 2
    # Non-smoke backends ignore the hook but still answer.
    normal = fake_desktop["make"](tmp_path / "home2")
    assert normal.smoke_done({"ok": True}) == {"ok": True}


def test_build_embedder_prefers_bundled_model(monkeypatch, tmp_path):
    captured = {}

    class FakeLocalE5:
        def __init__(self, model_name, name=None):
            captured["model_name"] = model_name
            captured["name"] = name

    monkeypatch.setattr(desktop_mod, "LocalE5Embedder", FakeLocalE5)
    bundled = tmp_path / "bundled-model"
    bundled.mkdir()
    (bundled / "config.json").write_text("{}", encoding="utf-8")
    (bundled / "modules.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(desktop_mod, "bundled_model_dir", lambda: bundled)
    desktop_mod.build_embedder()
    assert captured == {"model_name": str(bundled), "name": DEFAULT_MODEL}

    monkeypatch.setattr(desktop_mod, "bundled_model_dir", lambda: None)
    monkeypatch.delenv("LIPI_DATA_MODEL", raising=False)
    desktop_mod.build_embedder()
    assert captured == {"model_name": DEFAULT_MODEL, "name": DEFAULT_MODEL}

    monkeypatch.setenv("LIPI_DATA_MODEL", str(bundled))
    desktop_mod.build_embedder()
    assert captured == {"model_name": str(bundled), "name": DEFAULT_MODEL}


def test_default_home_and_offline_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LIPI_DATA_HOME", str(tmp_path / "custom"))
    assert desktop_mod.default_home() == tmp_path / "custom"
    monkeypatch.delenv("LIPI_DATA_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert desktop_mod.default_home() == tmp_path / "local" / "LipiData"

    for key in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "TOKENIZERS_PARALLELISM",
    ):
        monkeypatch.delenv(key, raising=False)
    # setdefault()-based configuration should set all offline flags.
    saved = {}
    try:
        desktop_mod._configure_offline_env()
        import os

        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            saved[key] = os.environ[key]
        assert saved == {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
    finally:
        for key in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY",
            "HF_HUB_DISABLE_PROGRESS_BARS",
            "TOKENIZERS_PARALLELISM",
        ):
            monkeypatch.delenv(key, raising=False)


def test_html_template_has_required_hooks():
    html = HTML_TEMPLATE
    assert "__SMOKE__" in html
    assert "window.pywebview.api.search" in html
    assert "window.pywebview.api.wait_ready" in html
    assert "window.pywebview.api.choose_folder" in html
    assert "window.pywebview.api.index_folder" in html
    assert "window.pywebview.api.load_samples" in html
    assert "window.pywebview.api.open_index_folder" in html
    assert "window.pywebview.api.open_source" in html
    assert "window.pywebview.api.smoke_done" in html
    assert "pywebviewready" in html
    # Answer card, exact-answer highlighting, citations, tables and source links.
    for needle in (
        "answer-card",
        "answer-source",
        "answer-summary",
        "answer-direct",
        "answer_direct",
        "answer-mark",
        "answer-table",
        "sections-list",
        "highlighted_rows",
        "source-link",
        "result-citation",
        "badge corr",
        "renderAnswer",
        "renderResultText",
        "openSource",
        "smokeSnapshot",
        "dropzone",
        "lipiOnDrop",
        "dragenter",
        "dragover",
        "dataTransfer",
    ):
        assert needle in html, f"missing UI hook: {needle}"
    # No external network resources (fonts, scripts, images, fetch/XHR).
    lowered = html.lower()
    for needle in ("http://", "https://", "//cdn", "googleapis", "cdnjs", "unpkg"):
        assert needle not in lowered
    assert "fetch(" not in lowered
    assert "xmlhttprequest" not in lowered
    assert 'src="http' not in lowered
    assert "href=\"http" not in lowered
    smoke_html = html.replace("__SMOKE__", "true")
    assert "const SMOKE = true;" in smoke_html
    assert "__SMOKE__" not in smoke_html
