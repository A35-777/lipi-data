"""
lipi-data-turbo (Gen 4 Flagship) — Interactive [y/N] Optional Neural Stack Installer.
Allows users to opt in (`y`) or skip (`n`) for:
  1. Neural multilingual embeddings (`sentence-transformers` + `intfloat/multilingual-e5-small`)
  2. Offline translation & transliteration (`indic-transliteration` + `argostranslate`)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

PREFS_PATH = Path.home() / ".lipi_data_turbo_prefs.json"


def _load_prefs() -> Dict[str, object]:
    if PREFS_PATH.exists():
        try:
            return json.loads(PREFS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_prefs(prefs: Dict[str, object]) -> None:
    try:
        PREFS_PATH.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    except Exception:
        pass


def _ask_yn(question: str, default: bool = False) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    try:
        ans = input(question + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default
    if not ans:
        return default
    return ans in ("y", "yes")


def prompt_optional_dependencies(force: bool = False) -> Dict[str, bool]:
    prefs = _load_prefs()
    res = {"neural_embeddings": False, "translate": False}
    if not force and (prefs.get("asked") or not sys.stdin.isatty()):
        return res

    print("\n=== lipi-data-turbo (Gen 4 Flagship) Optional Setup ===")
    print("Core Turbo already runs Hybrid BM25 + NumPy LSA/SVD + Knowledge Graph + Auto-JOIN 100% offline!\n")

    want_neural = _ask_yn(
        "Install optional neural multilingual embeddings (sentence-transformers)?",
        default=False,
    )
    if want_neural:
        p = subprocess.run([sys.executable, "-m", "pip", "install", "sentence-transformers>=2.6.0"])
        res["neural_embeddings"] = p.returncode == 0

    want_trans = _ask_yn(
        "Install optional translation & transliteration (indic-transliteration + argostranslate)?",
        default=False,
    )
    if want_trans:
        p = subprocess.run(
            [sys.executable, "-m", "pip", "install", "indic-transliteration>=2.3.0", "argostranslate>=1.9.0"]
        )
        res["translate"] = p.returncode == 0

    prefs["asked"] = True
    prefs["choices"] = res
    _save_prefs(prefs)
    if not want_neural and not want_trans:
        print("Skipped. Run `lipi-data-turbo setup` anytime later.\n")
    return res
