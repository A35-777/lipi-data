"""Shared pytest fixtures for Lipi Data tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lipi_data import Retriever  # noqa: E402


@pytest.fixture(scope="session")
def docs_dir() -> Path:
    return ROOT / "examples" / "docs"


@pytest.fixture(scope="session")
def retriever(docs_dir: Path):
    """Retriever over the bundled English documents (real local E5 model)."""
    try:
        instance = Retriever()
        instance.add_directory(docs_dir)
    except RuntimeError as exc:  # model not cached and runtime is offline
        pytest.skip(f"local embedding model unavailable: {exc}")
    return instance


@pytest.fixture()
def empty_retriever():
    """Retriever with no documents; does not load any embedding model."""
    return Retriever()
