"""Local embedding backends.

The default embedder is ``intfloat/multilingual-e5-small`` running on CPU
through ``sentence-transformers``.  E5 is a small multilingual *encoder*
(not a generative LLM, not a translation model): Hindi/Tamil/Bengali/... text
and English text land in one shared vector space, which is what lets a
non-English query retrieve an English passage without any translation step.

Runtime is offline: models are loaded with ``local_files_only=True`` by
default, so no request leaves the machine.  The only optional network step is
the one-time model download performed explicitly by :func:`download_model`
(or ``lipi-data download-model``).
"""

from __future__ import annotations

import os
from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-small"

# Known output dimensions so an empty index can report its size without
# loading the model.
_KNOWN_DIMS = {
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-base": 768,
    "intfloat/multilingual-e5-large": 1024,
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
    "sentence-transformers/LaBSE": 768,
}


@runtime_checkable
class Embedder(Protocol):
    """Minimal interface any custom local embedding backend must satisfy."""

    @property
    def name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def _missing_model_message(model_name: str, exc: BaseException) -> str:
    return (
        f"Local embedding model '{model_name}' is not available offline. "
        "Runtime loading is intentionally offline (no network calls). "
        "Fetch the model once during setup, in a separate terminal/process:\n"
        f"    python -m lipi_data download-model --model {model_name}\n"
        "or set LIPI_DATA_MODEL / pass a local model directory to "
        "LocalE5Embedder(model_name='...'). "
        f"Underlying error: {type(exc).__name__}: {exc}"
    )


class LocalE5Embedder:
    """Offline multilingual sentence encoder backed by a local E5 model.

    Parameters
    ----------
    model_name:
        Hugging Face model id (must already be cached) or a local directory.
        Defaults to ``intfloat/multilingual-e5-small``.
    device:
        ``"cpu"`` (default), ``"cuda"``, ``"mps"``, ...
    batch_size:
        Encode batch size.
    allow_download:
        If ``True``, allow Hugging Face Hub access to fetch missing weights.
        Defaults to ``False``: runtime never touches the network.
    name:
        Optional stable identity recorded in index manifests and checked on
        load (defaults to ``model_name``).  Useful when the same model is
        loaded from a different local directory (e.g. a bundled desktop app).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        batch_size: int = 32,
        allow_download: bool = False,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        name: Optional[str] = None,
    ) -> None:
        self.model_name = str(model_name)
        import os

        self._name = (
            str(name)
            if name
            else (
                DEFAULT_MODEL
                if self.model_name == os.environ.get("LIPI_DATA_MODEL")
                else self.model_name
            )
        )
        self.device = device
        self.batch_size = int(batch_size)
        self.allow_download = bool(allow_download)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self._model = None
        self._cache = {}

    # -- identity ---------------------------------------------------------
    @property
    def name(self) -> str:
        return self._name

    @property
    def dimension(self) -> int:
        if self.model_name in _KNOWN_DIMS:
            return _KNOWN_DIMS[self.model_name]
        model = self._load()
        dim = model.get_sentence_embedding_dimension()
        if dim is None:  # pragma: no cover - defensive
            dim = int(self._encode(["probe"]).shape[1])
        return int(dim)

    # -- loading ----------------------------------------------------------
    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "sentence-transformers is required for LocalE5Embedder. "
                "Install it with: pip install 'lipi-data'"
            ) from exc

        # The model is a local path or a cached Hub id; local_files_only keeps
        # every Hugging Face call on disk.
        local_only = not self.allow_download
        try:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                local_files_only=local_only,
            )
        except TypeError as exc:
            # sentence-transformers < 3 does not accept local_files_only.
            if local_only:
                raise RuntimeError(
                    "sentence-transformers>=3.0 is required for offline loading; "
                    "please upgrade it."
                ) from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise RuntimeError(_missing_model_message(self.model_name, exc)) from exc
        return self._model

    # -- encoding ---------------------------------------------------------
    def clear_cache(self) -> None:
        self._cache.clear()
        self._model = None

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts or len(texts) > 512:
            return self._encode_new(texts)
        current = dict(self._cache)
        missing = list(dict.fromkeys(t for t in texts if t not in current))
        if missing:
            current.update(zip(missing, self._encode_new(missing)))
        result = np.stack([current[t] for t in texts])
        self._cache = {
            t: current[t].copy() if t in missing else current[t]
            for t in list(current)[-2048:]
        }
        return result

    def _encode_new(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Embed English document chunks (E5 ``passage:`` prefix)."""
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Embed user-query views (E5 ``query:`` prefix)."""
        return self._encode([self.query_prefix + t for t in texts])


def download_model(
    model_name: str = DEFAULT_MODEL,
    device: str = "cpu",
) -> str:
    """One-time, explicit fetch of the local embedding model.

    This is the only function in the library that may touch the network, and
    it is never called automatically.  It downloads public model weights to
    the local Hugging Face cache so that all later runs are fully offline.
    For a fresh process, prefer the CLI::

        python -m lipi_data download-model

    Returns the model name/path that was fetched.
    """
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(var, None)
    try:  # in case huggingface_hub was already imported in offline mode
        import huggingface_hub.constants as hf_constants

        hf_constants.HF_HUB_OFFLINE = False
    except Exception:
        pass
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(model_name, device=device)
    return model_name
