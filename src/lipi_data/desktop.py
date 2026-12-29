"""Standalone desktop app for Lipi Data (pywebview window + local model).

Run from source::

    python -m lipi_data.desktop

The packaged Windows build is ``LipiData.exe`` (see ``packaging/``).  The app
is fully offline: the E5-small model and sample documents are bundled, the
index is stored under ``%LOCALAPPDATA%\\LipiData`` and no request leaves the
machine.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

from .desktop_ui import HTML_TEMPLATE
from .embedder import DEFAULT_MODEL, LocalE5Embedder
from .index import Retriever
from .ingest import SUPPORTED_EXTENSIONS, source_link

LOGGER = logging.getLogger("lipi_data.desktop")

SMOKE_TIMEOUT_SECONDS = 240.0

_BUNDLED_DOCS_NAME = "docs"
_BUNDLED_MODEL_NAME = "model"


# ---------------------------------------------------------------------------
# Paths and resources
# ---------------------------------------------------------------------------
def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _bundle_root() -> Path:
    """Directory that holds bundled resources.

    PyInstaller one-folder builds place data files in ``_internal`` and expose
    that directory as ``sys._MEIPASS``; one-file builds extract there too.  In a
    source checkout, resources live at the repository root.
    """
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def bundled_model_dir() -> Optional[Path]:
    """Return the bundled local model directory if one is present."""
    for candidate in (_bundle_root() / _BUNDLED_MODEL_NAME,):
        if (candidate / "config.json").is_file() and (
            (candidate / "modules.json").is_file()
            or (candidate / "1_Pooling").is_dir()
        ):
            return candidate
    return None


def bundled_docs_dir() -> Optional[Path]:
    """Return the folder containing the bundled sample English documents."""
    candidates = [_bundle_root() / _BUNDLED_DOCS_NAME]
    if not is_frozen():
        candidates.append(Path(__file__).resolve().parents[2] / "examples" / "docs")
    for candidate in candidates:
        if candidate.is_dir() and any(
            p.suffix.lower() in {".txt", ".md", ".markdown", ".pdf"}
            for p in candidate.rglob("*")
            if p.is_file()
        ):
            return candidate
    return None


def default_home() -> Path:
    """Per-user data directory (override with ``LIPI_DATA_HOME``)."""
    env = os.environ.get("LIPI_DATA_HOME", "").strip()
    if env:
        return Path(env).expanduser()
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        return Path(local) / "LipiData"
    return Path.home() / ".lipi-data-desktop"


def build_embedder() -> LocalE5Embedder:
    """Create the local E5-small embedder, preferring the bundled model.

    The manifest identity stays ``intfloat/multilingual-e5-small`` even when
    weights are loaded from the app's bundled directory, so indexes are
    interchangeable between the CLI and the desktop app.
    """
    bundled = bundled_model_dir()
    if bundled is not None:
        model_name = str(bundled)
    else:
        model_name = os.environ.get("LIPI_DATA_MODEL", "").strip() or DEFAULT_MODEL
    return LocalE5Embedder(model_name=model_name, name=DEFAULT_MODEL)


def _setup_logging(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    log_path = home / "desktop.log"
    handlers: list[logging.Handler] = [logging.FileHandler(log_path, encoding="utf-8")]
    if sys.stderr is not None:
        try:
            if sys.stderr.isatty() or not is_frozen():
                handlers.append(logging.StreamHandler(sys.stderr))
        except Exception:
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _import_webview():
    try:
        import webview
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "pywebview is required for the desktop app. Install it with "
            "pip install pywebview (or use the packaged LipiData.exe)."
        ) from exc
    return webview


def _friendly_error(exc: BaseException) -> str:
    text = str(exc).strip()
    if text:
        return text
    return f"{type(exc).__name__}"


def _ensure_std_streams() -> None:
    """Windowed PyInstaller builds have no stdout/stderr; give libraries a sink."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _configure_offline_env() -> None:
    for key, value in (
        ("HF_HUB_OFFLINE", "1"),
        ("TRANSFORMERS_OFFLINE", "1"),
        ("HF_DATASETS_OFFLINE", "1"),
        ("HF_HUB_DISABLE_TELEMETRY", "1"),
        ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
        ("TOKENIZERS_PARALLELISM", "false"),
    ):
        os.environ.setdefault(key, value)


# ---------------------------------------------------------------------------
# Backend exposed to the web UI via window.pywebview.api
# ---------------------------------------------------------------------------
class DesktopBackend:
    """Thread-safe backend for the pywebview front-end.

    Every public method callable from JavaScript returns a plain dict
    ``{"ok": True, ...}`` or ``{"ok": False, "error": "..."}``; exceptions are
    logged and never escape into the JS bridge.
    """

    def __init__(
        self,
        home: str | os.PathLike | None = None,
        *,
        smoke: bool = False,
        smoke_out: str | os.PathLike | None = None,
    ) -> None:
        self.home = Path(home) if home is not None else default_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.index_dir = self.home / "index"
        self.meta_path = self.home / "app_state.json"
        self.samples_dir = bundled_docs_dir()
        self.sample_available = self.samples_dir is not None
        self.smoke = bool(smoke)
        self.smoke_out = Path(smoke_out) if smoke_out else None
        self.smoke_result: Optional[Dict[str, Any]] = None

        self._session=None
        self._scope=None
        self._progress=""
        self._window: Any = None
        self._embedder: Optional[LocalE5Embedder] = None
        self._retriever: Optional[Retriever] = None
        self._source = "none"
        self._source_label = ""
        self._startup_error: Optional[str] = None
        self._warning: Optional[str] = None
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._ready = threading.Event()
        self._smoke_done = threading.Event()

        self._init_thread = threading.Thread(
            target=self._initialize, name="lipi-desktop-init", daemon=True
        )
        self._init_thread.start()

    # -- startup ----------------------------------------------------------
    def _initialize(self) -> None:
        started = time.perf_counter()
        try:
            self._embedder = build_embedder()
            loaded = False
            if (self.index_dir / "manifest.json").is_file():
                try:
                    self._retriever = Retriever.load(
                        self.index_dir, embedder=self._embedder
                    )
                    meta = self._read_meta()
                    source = meta.get("source")
                    self._source = source if source in {"sample", "folder"} else "folder"
                    label = meta.get("source_label")
                    self._source_label = (
                        str(label)
                        if isinstance(label, str) and label.strip()
                        else (
                            "Bundled sample documents (English)"
                            if self._source == "sample"
                            else str(self.index_dir)
                        )
                    )
                    loaded = True
                    LOGGER.info(
                        "Loaded existing index %s (%s chunks)",
                        self.index_dir,
                        self._retriever.stats()["num_chunks"],
                    )
                except Exception as exc:  # corrupt/incompatible saved index
                    LOGGER.exception("Could not load existing index")
                    self._warning = (
                        "The saved index could not be loaded and was rebuilt: "
                        f"{_friendly_error(exc)}"
                    )

            if not loaded:
                if self.sample_available:
                    retriever = self._build_sample_retriever()
                    if (self.index_dir/"manifest.json").exists():
                        import shutil
                        shutil.copytree(self.index_dir,self.home/f"recovery-{time.time_ns()}")
                    retriever.save(self.index_dir)
                    self._retriever = retriever
                    self._source = "sample"
                    self._source_label = "Bundled sample documents (English)"
                    self._write_meta()
                    LOGGER.info(
                        "Built sample index (%s docs, %s chunks) in %.1fs",
                        retriever.stats()["num_documents"],
                        retriever.stats()["num_chunks"],
                        time.perf_counter() - started,
                    )
                else:
                    self._retriever = Retriever(embedder=self._embedder)
                    self._source = "none"
                    self._source_label = ""
                    LOGGER.warning(
                        "No saved index and no bundled sample documents at %s",
                        _bundle_root(),
                    )
        except Exception as exc:  # model missing, permission error, ...
            LOGGER.error("Startup failed:\n%s", traceback.format_exc())
            self._startup_error = (
                f"Could not start the search engine: {_friendly_error(exc)}"
            )
            self._retriever = None
        finally:
            self._ready.set()

    def _build_sample_retriever(self) -> Retriever:
        if self.samples_dir is None:
            raise FileNotFoundError("No bundled sample documents were found.")
        if self._embedder is None:
            self._embedder = build_embedder()
        retriever = Retriever(embedder=self._embedder)
        retriever.add_directory(self.samples_dir)
        if retriever.stats()["num_chunks"] <= 0:
            raise RuntimeError("The bundled sample documents contain no text.")
        return retriever

    # -- small persistence helpers for UI source metadata -----------------
    def _read_meta(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_meta(self) -> None:
        try:
            self.home.mkdir(parents=True, exist_ok=True)
            payload = {
                "source": self._source,
                "source_label": self._source_label,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            tmp = self.meta_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.meta_path)
        except Exception:
            LOGGER.exception("Could not write app state metadata")

    # -- state ------------------------------------------------------------
    def _state(self) -> Dict[str, Any]:
        with self._state_lock:
            retriever = self._retriever
            if retriever is not None:
                stats = retriever.stats()
            else:
                stats = {
                    "num_documents": 0,
                    "num_chunks": 0,
                    "dimension": None,
                    "embedder": self._embedder.name if self._embedder else DEFAULT_MODEL,
                }
            error = self._startup_error if retriever is None else None
            return {
                "ready": self._ready.is_set(),
                "documents": int(stats["num_documents"]),
                "chunks": int(stats["num_chunks"]),
                "dimension": stats.get("dimension"),
                "embedder": stats.get("embedder", DEFAULT_MODEL),
                "source": self._source,
                "source_label": self._source_label,
                "index_dir": str(self.index_dir),
                "sample_available": bool(self.sample_available),
                "error": error,
                "warning": self._warning,
                "offline": True,
                "library":[{"id":d["doc_id"],"name":d["title"] or d["doc_id"],"notes":d.get("metadata",{}).get("extraction_notes",[])} for d in retriever.list_documents()] if retriever else [],
            }

    def attach_window(self, window: Any) -> None:
        self._window = window

    # -- JS API -----------------------------------------------------------
    def wait_ready(self) -> Dict[str, Any]:
        """Block until startup has finished, then return the UI state."""
        self._ready.wait()
        return self._state()

    def clear_context(self):
        with self._lock:
            self._session=None
            return True

    def progress(self):
        return self._progress

    def remove(self,doc_id):
        with self._lock:
            if not self._retriever or not doc_id:return {"ok":False,"error":"Select a document."}
            try:
                updated=Retriever.load(self.index_dir,embedder=self._embedder)
                if not updated.remove_document(doc_id):return {"ok":False,"error":"Unknown document."}
                updated.save(self.index_dir)
                self._retriever=updated
                self._session=None
                return {"ok":True,"state":self._state()}
            except Exception as exc:return {"ok":False,"error":_friendly_error(exc)}

    def search(self, query: Any, top_k: Any = 5, language="source", doc_id="", conversation=False) -> Dict[str, Any]:
        """Search the active index.  Returns ``SearchResponse.to_dict()`` plus titles."""
        if not isinstance(query, str) or not query.strip():
            return {"ok": False, "error": "Type a question first.", "state": self._state()}
        try:
            k = int(top_k)
        except (TypeError, ValueError):
            k = 5
        k = max(1, min(10, k))
        self._ready.wait()
        try:
            with self._lock:
                retriever = self._retriever
                if retriever is None:
                    return {
                        "ok": False,
                        "error": self._startup_error or "The search index is not available.",
                        "state": self._state(),
                    }
                if self._session is None or self._session.retriever is not retriever or self._scope!=doc_id:
                    self._session=retriever.session()
                    self._scope=doc_id
                engine=self._session if conversation else retriever
                response=engine.search(query.strip(),top_k=k,answer_language=language,document_ids=[doc_id] if doc_id else None)
                data = response.to_dict()
                titles = {
                    doc["doc_id"]: doc.get("title", "")
                    for doc in retriever.list_documents()
                }
                for result in data.get("results", []):
                    result["title"] = titles.get(result.get("doc_id", ""), "")
            return {"ok": True, "response": data, "state": self._state()}
        except Exception as exc:
            LOGGER.error("Search failed:\n%s", traceback.format_exc())
            return {"ok": False, "error": f"Search failed: {_friendly_error(exc)}", "state": self._state()}

    def choose_folder(self) -> Dict[str, Any]:
        """Open the native folder picker and return the chosen path."""
        try:
            if self._window is None:
                return {"ok": False, "error": "The window is not ready yet."}
            webview = _import_webview()
            result = self._window.create_file_dialog(webview.FileDialog.FOLDER)
            LOGGER.info("Folder picker result: %r", result)
            if not result:
                return {"ok": False, "cancelled": True}
            if isinstance(result, (list, tuple)):
                path = result[0] if result else ""
            else:
                path = str(result)
            path = str(path)
            if not path:
                return {"ok": False, "cancelled": True}
            return {"ok": True, "path": path}
        except Exception as exc:
            LOGGER.error("Folder picker failed:\n%s", traceback.format_exc())
            return {"ok": False, "error": f"Could not open the folder picker: {_friendly_error(exc)}"}

    def index_folder(self, folder: Any) -> Dict[str, Any]:
        """Replace the active index with every .txt/.md/.markdown/.pdf file in ``folder``."""
        if not isinstance(folder, (str, os.PathLike)) or not str(folder).strip():
            return {"ok": False, "error": "No folder was selected.", "state": self._state()}
        path = Path(folder).expanduser()
        self._ready.wait()
        try:
            with self._lock:
                if not path.is_dir():
                    raise NotADirectoryError(f"Folder not found: {path}")
                if self._embedder is None:
                    self._embedder = build_embedder()
                new_retriever = Retriever(embedder=self._embedder)
                self._progress="Reading files"
                try:
                    doc_ids=new_retriever.add_directory(path,progress=lambda n,total: setattr(self,"_progress",f"Reading {n} / {total}" if n<=total else f"Encoding {total} files"))
                finally:self._progress=""
                chunks = int(new_retriever.stats()["num_chunks"])
                if not doc_ids:
                    raise ValueError(
                        "No .txt, .md, .markdown or .pdf files were found in that folder. "
                        "Subfolders are included automatically."
                    )
                if chunks <= 0:
                    raise ValueError("Those files contain no readable text to index.")
                new_retriever.save(self.index_dir)
                self._retriever = new_retriever
                self._source = "folder"
                self._source_label = str(path)
                self._startup_error = None
                self._warning = None
                self._write_meta()
                LOGGER.info(
                    "Indexed folder %s: %s docs, %s chunks",
                    path,
                    new_retriever.stats()["num_documents"],
                    chunks,
                )
                return {"ok": True, "state": self._state()}
        except Exception as exc:
            LOGGER.error("Indexing folder failed:\n%s", traceback.format_exc())
            return {"ok": False, "error": f"Could not index that folder: {_friendly_error(exc)}", "state": self._state()}

    def index_dropped(self, paths: Any) -> Dict[str, Any]:
        """Replace the active index with files/folders dropped onto the window.

        Dropped folders are scanned recursively for ``.txt``, ``.md``,
        ``.markdown`` and ``.pdf`` files; dropped files are indexed directly.
        Unsupported or unreadable items are skipped and reported in
        ``skipped``.  The previous index is kept if nothing indexable was
        dropped.
        """
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        if not isinstance(paths, (list, tuple)) or not paths:
            return {"ok": False, "error": "No files or folders were dropped.", "state": self._state()}
        self._ready.wait()
        try:
            with self._lock:
                if self._embedder is None:
                    self._embedder = build_embedder()
                dropped: list[Path] = []
                skipped: list[str] = []
                for raw in paths:
                    if not isinstance(raw, (str, os.PathLike)) or not str(raw).strip():
                        continue
                    candidate = Path(str(raw)).expanduser()
                    if candidate.exists():
                        dropped.append(candidate)
                    else:
                        skipped.append(f"{candidate} (not found)")
                if not dropped:
                    return {
                        "ok": False,
                        "error": "The dropped item(s) could not be found.",
                        "state": self._state(),
                    }
                dirs = [p for p in dropped if p.is_dir()]
                files = [p for p in dropped if p.is_file()]
                targets: list[tuple[Path, str]] = []
                for directory in dirs:
                    for file_path in sorted(directory.rglob("*")):
                        if not file_path.is_file():
                            continue
                        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                            continue
                        relative = file_path.relative_to(directory).as_posix()
                        doc_id = (
                            relative
                            if len(dirs) == 1 and not files
                            else f"{directory.name}/{relative}"
                        )
                        targets.append((file_path, doc_id))
                for file_path in files:
                    if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                        targets.append((file_path, file_path.name))
                    else:
                        skipped.append(f"{file_path.name} (unsupported type)")
                if not targets:
                    return {
                        "ok": False,
                        "error": "No .txt, .md, .markdown or .pdf files were found in the dropped item(s).",
                        "state": self._state(),
                    }

                # Make doc ids unique when two dropped files share a name.
                used: set = set()
                unique_targets: list[tuple[Path, str]] = []
                for file_path, doc_id in targets:
                    if doc_id in used:
                        stem, suffix = Path(doc_id).stem, Path(doc_id).suffix
                        counter = 2
                        while f"{stem} ({counter}){suffix}" in used:
                            counter += 1
                        doc_id = f"{stem} ({counter}){suffix}"
                    used.add(doc_id)
                    unique_targets.append((file_path, doc_id))

                new_retriever = Retriever(embedder=self._embedder)
                indexed = 0
                for file_path, doc_id in unique_targets:
                    try:
                        new_retriever.add_file(file_path, doc_id=doc_id)
                        indexed += 1
                    except Exception as exc:
                        LOGGER.warning("Skipping dropped file %s: %s", file_path, exc)
                        skipped.append(f"{file_path.name} ({_friendly_error(exc)})")
                chunks = int(new_retriever.stats()["num_chunks"])
                if indexed <= 0 or chunks <= 0:
                    return {
                        "ok": False,
                        "error": "The dropped files contain no readable text to index.",
                        "state": self._state(),
                    }
                new_retriever.save(self.index_dir)
                self._retriever = new_retriever
                self._source = "folder"
                if dirs and not files:
                    self._source_label = (
                        str(dirs[0]) if len(dirs) == 1 else ", ".join(str(d) for d in dirs)
                    )
                else:
                    names = [file_path.name for file_path, _ in unique_targets]
                    shown = ", ".join(names[:3]) + (" …" if len(names) > 3 else "")
                    self._source_label = f"Dropped files: {shown}"
                self._startup_error = None
                self._warning = None
                self._write_meta()
                LOGGER.info(
                    "Indexed dropped items: %s docs, %s chunks, skipped=%s",
                    indexed,
                    chunks,
                    skipped,
                )
                return {
                    "ok": True,
                    "state": self._state(),
                    "indexed": indexed,
                    "skipped": skipped,
                }
        except Exception as exc:
            LOGGER.error("Indexing dropped items failed:\n%s", traceback.format_exc())
            return {
                "ok": False,
                "error": f"Could not index the dropped item(s): {_friendly_error(exc)}",
                "state": self._state(),
            }

    def on_files_dropped(self, event: Any) -> None:
        """pywebview DOM ``drop`` handler: index dropped files/folders, then tell the UI."""
        result: Dict[str, Any]
        try:
            files: list[str] = []
            data_transfer = (event or {}).get("dataTransfer") if isinstance(event, dict) else None
            for item in (data_transfer or {}).get("files") or []:
                if not isinstance(item, dict):
                    continue
                path = item.get("pywebviewFullPath") or item.get("path") or ""
                if path:
                    files.append(str(path))
            result = self.index_dropped(files)
        except Exception as exc:
            LOGGER.error("Drop handler failed:\n%s", traceback.format_exc())
            result = {
                "ok": False,
                "error": f"Could not index the dropped item(s): {_friendly_error(exc)}",
                "state": self._state(),
            }
        window = self._window
        if window is not None:
            try:
                payload = json.dumps(result, ensure_ascii=True)
                window.evaluate_js(
                    f"window.lipiOnDrop && window.lipiOnDrop({payload})"
                )
            except Exception:
                LOGGER.error("Could not notify UI about dropped files:\n%s", traceback.format_exc())

    def load_samples(self) -> Dict[str, Any]:
        """Rebuild and activate the index over the bundled sample documents."""
        self._ready.wait()
        try:
            with self._lock:
                new_retriever = self._build_sample_retriever()
                new_retriever.save(self.index_dir)
                self._retriever = new_retriever
                self._source = "sample"
                self._source_label = "Bundled sample documents (English)"
                self._startup_error = None
                self._warning = None
                self._write_meta()
                LOGGER.info("Reloaded bundled sample documents")
                return {"ok": True, "state": self._state()}
        except Exception as exc:
            LOGGER.error("Loading samples failed:\n%s", traceback.format_exc())
            return {"ok": False, "error": f"Could not load the sample documents: {_friendly_error(exc)}", "state": self._state()}

    def open_source(self, doc_id: Any, page: Any = None) -> Dict[str, Any]:
        """Open the local file behind an indexed document (PDFs at ``page``).

        Only documents that are part of the active index can be opened, so the
        UI cannot be tricked into launching arbitrary paths.  PDF page links
        use ``file:///...#page=N`` in the default browser; other files open in
        their default desktop application.
        """
        if not isinstance(doc_id, str) or not doc_id.strip():
            return {"ok": False, "error": "No source document was specified."}
        self._ready.wait()
        try:
            with self._lock:
                retriever = self._retriever
                if retriever is None:
                    return {
                        "ok": False,
                        "error": self._startup_error or "The search index is not available.",
                    }
                docs = {doc["doc_id"]: doc for doc in retriever.list_documents()}
                doc = docs.get(doc_id)
                if doc is None:
                    return {"ok": False, "error": "That source is not in the current index."}
                meta = doc.get("metadata") or {}
                source = str(meta.get("source") or "").strip()
                if not source:
                    return {"ok": False, "error": "This document has no local file path to open."}
                path = Path(source)
                if path.suffix.lower() not in SUPPORTED_EXTENSIONS or str(path).startswith("\\\\"):
                    return {"ok":False,"error":"Only supported local source files can open."}
                if not path.is_file():
                    return {"ok": False, "error": f"Source file not found: {path}"}
                page_no: Optional[int] = None
                if page is not None and str(page).strip() != "":
                    try:
                        page_no = int(page)
                    except (TypeError, ValueError):
                        page_no = None
                    if page_no is not None and page_no <= 0:
                        page_no = None
                is_pdf = (
                    str(meta.get("format") or "").lower() == "pdf"
                    or path.suffix.lower() == ".pdf"
                )
                link = source_link(str(path), page_no, is_pdf=is_pdf)
            if is_pdf and page_no:
                opened = False
                try:
                    opened = bool(webbrowser.open(link))
                except Exception:
                    opened = False
                if not opened:
                    self._open_path(path)
            else:
                self._open_path(path)
            return {"ok": True, "doc_id": doc_id, "link": link, "page": page_no}
        except Exception as exc:
            LOGGER.error("Open source failed:\n%s", traceback.format_exc())
            return {"ok": False, "error": f"Could not open the source: {_friendly_error(exc)}"}

    @staticmethod
    def _open_path(path: Path) -> None:
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def open_index_folder(self) -> Dict[str, Any]:
        """Open the folder holding the saved index in the system file browser."""
        try:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            if sys.platform.startswith("win"):
                os.startfile(str(self.index_dir))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(self.index_dir)])
            else:
                subprocess.Popen(["xdg-open", str(self.index_dir)])
            return {"ok": True}
        except Exception as exc:
            LOGGER.error("Open index folder failed:\n%s", traceback.format_exc())
            return {"ok": False, "error": f"Could not open the index folder: {_friendly_error(exc)}"}

    # -- smoke test hooks -------------------------------------------------
    def smoke_done(self, payload: Any) -> Dict[str, Any]:
        """Called by the UI when the automated smoke sequence completes."""
        if not self.smoke:
            return {"ok": True}
        data = dict(payload) if isinstance(payload, dict) else {"ok": False, "error": "Invalid smoke payload"}
        LOGGER.info("Smoke payload: %s", json.dumps(data, ensure_ascii=False))
        self._finish_smoke(data)
        return {"ok": True}

    def _finish_smoke(self, payload: Dict[str, Any]) -> None:
        if self._smoke_done.is_set():
            return
        data = dict(payload)
        data["state"] = self._state()
        self.smoke_result = data
        self._smoke_done.set()
        if self.smoke_out is not None:
            try:
                self.smoke_out.parent.mkdir(parents=True, exist_ok=True)
                self.smoke_out.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                LOGGER.info("Wrote smoke result to %s", self.smoke_out)
            except Exception:
                LOGGER.error("Could not write smoke output:\n%s", traceback.format_exc())

        window = self._window

        def _close() -> None:
            if window is not None:
                try:
                    window.destroy()
                except Exception:
                    LOGGER.error("Could not close window:\n%s", traceback.format_exc())

        threading.Timer(0.2, _close).start()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _smoke_watchdog(backend: DesktopBackend) -> None:
    if not backend.smoke:
        return
    if not backend._smoke_done.wait(SMOKE_TIMEOUT_SECONDS):
        LOGGER.error("Smoke test timed out after %.0fs", SMOKE_TIMEOUT_SECONDS)
        backend._finish_smoke(
            {"ok": False, "error": f"Smoke test timed out after {SMOKE_TIMEOUT_SECONDS:.0f}s"}
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lipi-data-desktop",
        description="Lipi Data desktop app: ask in any Indian language, search English documents offline.",
    )
    parser.add_argument("--home", default=None, help="Folder for the saved index and logs (default: %%LOCALAPPDATA%%\\LipiData)")
    parser.add_argument("--debug", action="store_true", help="Enable the webview developer tools")
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    _ensure_std_streams()
    _configure_offline_env()
    home = Path(args.home).expanduser() if args.home else (default_home() if os.getenv("LIPI_DATA_HOME") else default_home()/"v04")
    _setup_logging(home)
    LOGGER.info(
        "Starting Lipi Data desktop (frozen=%s, home=%s, bundle=%s)",
        is_frozen(),
        home,
        _bundle_root(),
    )

    try:
        webview = _import_webview()
    except Exception as exc:
        LOGGER.error("%s", exc)
        if args.smoke and args.smoke_out:
            Path(args.smoke_out).write_text(
                json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return 1

    backend = DesktopBackend(home=home, smoke=args.smoke, smoke_out=args.smoke_out)
    html = HTML_TEMPLATE.replace("__SMOKE__", "true" if args.smoke else "false")
    window = webview.create_window(
        "Lipi Data — Offline Multilingual Document Search",
        html=html,
        js_api=backend,
        width=1180,
        height=840,
        min_size=(900, 640),
        background_color="#f4f0e6",
        text_select=True,
    )
    backend.attach_window(window)

    # Drag and drop: pywebview resolves the real paths of dropped files and
    # delivers them to this DOM handler; the backend indexes them and calls
    # window.lipiOnDrop(...) so the UI can refresh.
    def _register_drop_handler() -> None:
        try:
            from webview.dom import DOMEventHandler

            window.dom.document.on(
                "drop",
                DOMEventHandler(backend.on_files_dropped, prevent_default=True),
            )
            LOGGER.info("Drag-and-drop handler registered")
        except Exception:
            LOGGER.error("Could not register drag-and-drop handler:\n%s", traceback.format_exc())

    try:
        window.events.loaded += _register_drop_handler
    except Exception:
        LOGGER.error("Could not hook window loaded event:\n%s", traceback.format_exc())

    if args.smoke:
        threading.Thread(
            target=_smoke_watchdog, args=(backend,), name="lipi-smoke-watchdog", daemon=True
        ).start()

    try:
        webview.start(debug=bool(args.debug), private_mode=True)
    except Exception:
        LOGGER.error("Webview failed:\n%s", traceback.format_exc())
        if args.smoke:
            backend._finish_smoke(
                {"ok": False, "error": "The desktop window could not be started; see desktop.log."}
            )
        return 1

    if args.smoke:
        result = backend.smoke_result
        if result is None:
            result = {"ok": False, "error": "The window closed before the smoke test completed."}
            backend._finish_smoke(result)
        LOGGER.info("Smoke exit: %s", "PASS" if result.get("ok") else "FAIL")
        return 0 if result.get("ok") else 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
