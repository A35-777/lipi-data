"""
lipi-data (Gen 4) — Interactive [y/N] Optional Dependency Setup Helper.

Because `pip install` itself cannot safely prompt users during wheel install,
`lipi-data` provides:
  1. `lipi-data setup` (or `lipi-data --setup`)
  2. One-time interactive `[y/N]` prompt on first CLI/app run (when running in a TTY)
     to install optional `indic-transliteration` + `argostranslate` and optional
     offline language packs. User choice is saved to `~/.lipi_data_prefs.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

PREFS_PATH = Path.home() / ".lipi_data_prefs.json"


def load_prefs() -> Dict[str, object]:
    if PREFS_PATH.exists():
        try:
            return json.loads(PREFS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_prefs(prefs: Dict[str, object]) -> None:
    try:
        PREFS_PATH.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    except Exception:
        pass


def has_package(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def _ask_yn(question: str, default: bool = False) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    try:
        ans = input(question + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default
    if not ans:
        return default
    return ans in ("y", "yes")


def install_translate_extras(lang_code: str = "") -> Dict[str, bool]:
    """Install optional translation/transliteration packages via pip."""
    results = {"indic_transliteration": False, "argostranslate": False, "pack": False}
    pkgs: List[str] = ["indic-transliteration>=2.3.0", "argostranslate>=1.9.0"]
    print(f"\nInstalling optional dependencies via pip: {', '.join(pkgs)} ...")
    proc = subprocess.run([sys.executable, "-m", "pip", "install", *pkgs])
    if proc.returncode == 0:
        results["indic_transliteration"] = has_package("indic_transliteration")
        results["argostranslate"] = has_package("argostranslate")
    if results["argostranslate"] and lang_code:
        try:
            import argostranslate.package as ap  # type: ignore

            print(f"Downloading offline Argos Translate pack ({lang_code}->en)...")
            ap.update_package_index()
            pkg = next(
                (p for p in ap.get_available_packages() if p.from_code == lang_code and p.to_code == "en"),
                None,
            )
            if pkg is not None:
                ap.install_from_path(pkg.download())
                results["pack"] = True
                print(f"Installed {lang_code}->en offline pack.")
            else:
                print(f"No pack found for {lang_code}->en.")
        except Exception as exc:
            print(f"Could not download pack: {exc}")
    return results


def prompt_optional_dependencies(force: bool = False) -> bool:
    """
    Ask the user [y/N] whether to download optional neural translation/transliteration
    dependencies (`indic-transliteration` + `argostranslate`).
    Returns True if user accepted, False if skipped/non-interactive.
    """
    prefs = load_prefs()
    if not force and prefs.get("asked_translate_deps"):
        return False
    if not force and not sys.stdin.isatty():
        return False

    has_it = has_package("indic_transliteration")
    has_ar = has_package("argostranslate")
    if has_it and has_ar and not force:
        prefs["asked_translate_deps"] = True
        save_prefs(prefs)
        return True

    print("\n=== lipi-data Optional Dependency Setup ===")
    print("Core lipi-data (Gen 4) is already installed and works 100% offline!")
    print("Optional add-on for unseen vocabulary & full script transliteration:")
    print("  • indic-transliteration  (romanized <-> native script conversion)")
    print("  • argostranslate         (offline CPU neural translation)")
    print("Note: argostranslate works best on Python 3.11-3.13.\n")

    accepted = _ask_yn(
        "Download optional translation dependencies (indic-transliteration + argostranslate)?",
        default=False,
    )
    prefs["asked_translate_deps"] = True
    prefs["accepted_translate_deps"] = accepted
    save_prefs(prefs)

    if not accepted:
        print("Skipped. You can run `lipi-data setup` anytime later.\n")
        return False

    want_pack = _ask_yn(
        "Also download an offline Hindi->English Argos pack (~50-100 MB)?",
        default=False,
    )
    lang = "hi" if want_pack else ""
    install_translate_extras(lang_code=lang)
    return True
