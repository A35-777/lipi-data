"""
lipi-data (Gen 4) — Variable Script / Lipi Bridge.
Detection/tokenization covers: Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil,
Telugu, Kannada, Malayalam, Perso-Arabic, Shahmukhi, Ol Chiki, IAST, and Latin/Romanized.
Transliteration (requires optional `indic-transliteration`) covers ONLY the scripts in
`TRANSLITERATION_SCRIPTS`: Devanagari, Bengali, Tamil, Telugu, Gujarati, Kannada,
Malayalam, Gurmukhi, Odia, IAST, ITRANS, HK, and SLP1.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from lipi_data_mini.nlp import LANGUAGE_SCRIPTS, SUPPORTED_SCRIPTS, detect_scripts

TRANSLITERATION_SCRIPTS = {
    "devanagari", "bengali", "tamil", "telugu", "gujarati",
    "kannada", "malayalam", "gurmukhi", "odia", "iast", "itrans", "hk", "slp1",
}
# Extended script identifiers (detection + transliteration schemes)
EXTENDED_SCRIPTS = set(SUPPORTED_SCRIPTS) | TRANSLITERATION_SCRIPTS

_LANG_TO_DEFAULT_NATIVE = {
    "hi": "DEVANAGARI",
    "mr": "DEVANAGARI",
    "ne": "DEVANAGARI",
    "sa": "DEVANAGARI",
    "kok": "DEVANAGARI",
    "mai": "DEVANAGARI",
    "bn": "BENGALI",
    "as": "BENGALI",
    "ta": "TAMIL",
    "te": "TELUGU",
    "gu": "GUJARATI",
    "kn": "KANNADA",
    "ml": "MALAYALAM",
    "pa": "GURMUKHI",
    "or": "ORIYA",
}

_NAME_TO_SANSCRIPT = {
    "devanagari": "DEVANAGARI",
    "bengali": "BENGALI",
    "tamil": "TAMIL",
    "telugu": "TELUGU",
    "gujarati": "GUJARATI",
    "kannada": "KANNADA",
    "malayalam": "MALAYALAM",
    "gurmukhi": "GURMUKHI",
    "odia": "ORIYA",
    "iast": "IAST",
    "itrans": "ITRANS",
    "hk": "HK",
    "slp1": "SLP1",
}


class ScriptBridge:
    """Optional transliteration & variable-script conversion bridge."""

    def __init__(self) -> None:
        self._sanscript: Any = None
        self._probed = False

    def _ensure_sanscript(self) -> Any:
        if not self._probed:
            self._probed = True
            try:
                from indic_transliteration import sanscript  # type: ignore

                self._sanscript = sanscript
            except Exception:
                self._sanscript = None
        return self._sanscript

    @property
    def has_transliterator(self) -> bool:
        return self._ensure_sanscript() is not None

    def available_scripts_for(self, lang_code: str) -> List[str]:
        return LANGUAGE_SCRIPTS.get(lang_code, ["romanized"])

    def convert(
        self,
        text: str,
        target_script: str = "auto",
        lang_code: str = "hi",
        source_script: str = "auto",
    ) -> str:
        """
        Convert text into target_script when `indic-transliteration` is installed.
        Gracefully returns original text if unavailable or target is 'auto'.
        """
        target = (target_script or "auto").lower().strip()
        if target in ("auto", "romanized", "latin", "mixed"):
            return text
        sc = self._ensure_sanscript()
        if sc is None:
            return text

        # Pick target scheme
        if target == "native":
            t_name = _LANG_TO_DEFAULT_NATIVE.get(lang_code)
        else:
            t_name = _NAME_TO_SANSCRIPT.get(target)
        if not t_name:
            return text
        t_scheme = getattr(sc, t_name, None)
        if t_scheme is None:
            return text

        # Detect source scheme
        det = detect_scripts(text)
        if source_script != "auto":
            s_name = _NAME_TO_SANSCRIPT.get(source_script.lower(), "ITRANS")
        elif det[0] == "latin":
            s_name = "ITRANS"
        else:
            s_name = _NAME_TO_SANSCRIPT.get(det[0], "DEVANAGARI")
        s_scheme = getattr(sc, s_name, None)
        if s_scheme is None or s_scheme == t_scheme:
            return text

        try:
            return sc.transliterate(text, s_scheme, t_scheme)
        except Exception:
            return text
