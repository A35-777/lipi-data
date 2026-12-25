"""
lipi-data (Gen 4) — Messy-Document Cleaner, Enterprise File & Folder Ingestion
with SHA-256 Persistent Cache. Supports PDF (`pypdf`), CSV, TXT, MD, and JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SUPPORTED_EXTS = {".pdf", ".txt", ".md", ".csv", ".json"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB safety cap

_RE_HYPHEN_WRAP = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_RE_PAGE_NOISE = re.compile(
    r"(?im)^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|confidential|internal\s+use\s+only|[-=_*~]{4,})\s*$"
)
_RE_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00a0]")
_RE_SPACED_INR = re.compile(
    r"(?:₹|Rs\.?|INR)\s*(\d{1,3}(?:[ ]*,[ ]*\d{2,3})*)(?:\.(\d{1,2}))?",
    re.IGNORECASE,
)
_RE_PLAIN_INR = re.compile(
    r"(?:₹|Rs\.?|INR)\s*(\d{4,})(?:\.(\d{1,2}))?",
    re.IGNORECASE,
)
_RE_PIPE_ROW = re.compile(r"\s*\|\s*")
_RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_RE_MULTI_NL = re.compile(r"\n{3,}")


def clean_messy_text(text: str) -> str:
    """
    Normalize messy real-world PDF / OCR / WhatsApp / Excel-paste text:
      - Removes invisible chars / BOM / NBSP
      - Repairs hyphenated line wraps ('dis-\\npatched' -> 'dispatched')
      - Strips noisy page headers/footers ('Page 2 of 10', '----', 'CONFIDENTIAL')
      - Normalizes broken Indian currency ('Rs . 4 , 86 , 200' -> '₹4,86,200')
      - Converts pipe/tab table rows into clean readable key-value sentences
      - Repairs single line breaks inside paragraphs
    """
    if not text:
        return ""
    s = _RE_INVISIBLE.sub(" ", text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    s = _RE_HYPHEN_WRAP.sub(r"\1\2", s)
    s = _RE_PAGE_NOISE.sub("", s)

    # Convert noisy pipe/tab separated table lines into clean punctuation
    lines: List[str] = []
    for raw_line in s.split("\n"):
        ln = raw_line.strip()
        if not ln:
            lines.append("")
            continue
        if "|" in ln:
            cols = [c.strip() for c in _RE_PIPE_ROW.split(ln) if c.strip()]
            if len(cols) >= 2 and not all(set(c) <= set("-: ") for c in cols):
                lines.append(f"{cols[0]}: {' — '.join(cols[1:])}.")
                continue
        if "\t" in ln:
            cols = [c.strip() for c in ln.split("\t") if c.strip()]
            if len(cols) >= 2:
                lines.append(f"{cols[0]}: {' — '.join(cols[1:])}.")
                continue
        lines.append(ln)
    s = "\n".join(lines)

    # Fix broken currency spacing: 'Rs. 4 , 86 , 200' -> '₹4,86,200' (without corrupting 'inroad' or eating adjacent numbers!)
    s = re.sub(r"\bRs\s*\.\s*", "₹", s, flags=re.IGNORECASE)
    s = re.sub(r"\bINR(?=\s|\d)\s*", "₹", s, flags=re.IGNORECASE)
    s = _RE_SPACED_INR.sub(
        lambda m: "₹"
        + re.sub(r"\s+", "", m.group(1))
        + (f".{m.group(2)}" if m.group(2) else ""),
        s,
    )
    def _fmt_indian(n_str: str) -> str:
        if len(n_str) <= 3:
            return n_str
        last3 = n_str[-3:]
        rest = n_str[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        return ",".join(reversed(groups)) + "," + last3
    s = _RE_PLAIN_INR.sub(
        lambda m: "₹" + _fmt_indian(m.group(1)) + (f".{m.group(2)}" if m.group(2) else ""),
        s,
    )

    s = _RE_MULTI_NL.sub("\n\n", s)
    s = _RE_MULTI_SPACE.sub(" ", s)
    # Join broken mid-sentence newlines while keeping paragraph breaks
    s = re.sub(r"(?<![.!?:;])\n(?!\n)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def chunk_text(text: str, target_words: int = 85, overlap: int = 20) -> List[str]:
    clean = clean_messy_text(text)
    if not clean:
        return []
    words = clean.split(" ")
    if len(words) <= target_words + 15:
        return [clean]
    out: List[str] = []
    i = 0
    while i < len(words):
        out.append(" ".join(words[i : i + target_words]))
        if i + target_words >= len(words):
            break
        i += target_words - overlap
    return out


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def load_file(path: Path) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file extension '{ext}'. Supported: {sorted(SUPPORTED_EXTS)}")
    size = path.stat().st_size
    if size > MAX_FILE_SIZE_BYTES:
        raise ValueError(f"File '{path.name}' ({size} bytes) exceeds 50 MB safety limit.")
    if size == 0:
        raise ValueError(f"File '{path.name}' is empty.")
    chunks: List[Dict[str, Any]] = []
    raw_csv: Optional[str] = None

    if ext == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(str(path))
            for p_idx, page in enumerate(reader.pages, 1):
                txt = (page.extract_text() or "").strip()
                if not txt:
                    continue
                parts = chunk_text(txt)
                for c_idx, part in enumerate(parts):
                    chunks.append(
                        {
                            "id": f"{path.name}:p{p_idx}:c{c_idx}",
                            "title": f"{path.name} — Page {p_idx}"
                            + (f" (part {c_idx+1})" if len(parts) > 1 else ""),
                            "category": "",
                            "time_bucket": "",
                            "file": path.name,
                            "page": p_idx,
                            "text": part,
                        }
                    )
        except Exception as exc:
            raise ValueError(f"Failed to read PDF '{path.name}': {exc}") from exc
    elif ext == ".csv":
        raw_csv = path.read_text(encoding="utf-8-sig", errors="ignore")
        preview = clean_messy_text(raw_csv[:2000].replace("\n", " | "))
        chunks.append(
            {
                "id": f"{path.name}:table",
                "title": f"{path.name} (structured table)",
                "category": "",
                "time_bucket": "",
                "file": path.name,
                "page": 1,
                "text": preview,
            }
        )
    elif ext == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON file '{path.name}': {exc}") from exc
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if isinstance(item, dict):
                    raw = str(
                        item.get("text")
                        or f"{item.get('summary','')} {item.get('details','')}".strip()
                        or json.dumps(item, ensure_ascii=False)
                    )
                    chunks.append(
                        {
                            "id": str(item.get("id", f"{path.name}:{idx}")),
                            "title": str(item.get("title", f"{path.name} #{idx+1}")),
                            "category": str(item.get("category", "")),
                            "time_bucket": str(item.get("time_bucket", "")),
                            "file": path.name,
                            "page": idx + 1,
                            "text": clean_messy_text(raw),
                        }
                    )
        else:
            raw = json.dumps(data, ensure_ascii=False)
            for i, part in enumerate(chunk_text(raw)):
                chunks.append(
                    {
                        "id": f"{path.name}:c{i}",
                        "title": f"{path.name} (part {i+1})",
                        "category": "",
                        "time_bucket": "",
                        "file": path.name,
                        "page": 1,
                        "text": part,
                    }
                )
    else:
        raw = path.read_text(encoding="utf-8-sig", errors="ignore").strip()
        parts = chunk_text(raw)
        for i, part in enumerate(parts):
            chunks.append(
                {
                    "id": f"{path.name}:c{i}",
                    "title": f"{path.name}" + (f" (part {i+1})" if len(parts) > 1 else ""),
                    "category": "",
                    "time_bucket": "",
                    "file": path.name,
                    "page": 1,
                    "text": part,
                }
            )

    return chunks, raw_csv


class IndexCache:
    """Opt-in SHA-256 JSON cache with restrictive permissions and clear_cache()."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.path = cache_path or (Path.home() / ".lipi_data_index_cache.json")
        self._data: Dict[str, Any] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def _save(self) -> None:
        try:
            self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
            try:
                os.chmod(self.path, 0o600)
            except Exception:
                pass
        except Exception:
            pass

    def clear_cache(self) -> None:
        """Delete all cached plaintext chunks from memory and disk."""
        self._data = {}
        try:
            if self.path.exists():
                self.path.unlink()
        except Exception:
            pass

    def invalidate(self, path: Path) -> None:
        key = str(path.resolve())
        if key in self._data:
            del self._data[key]
            self._save()

    def get_or_load(self, path: Path) -> Tuple[List[Dict[str, Any]], Optional[str], bool]:
        key = str(path.resolve())
        fhash = _file_hash(path)
        entry = self._data.get(key)
        if entry and entry.get("hash") == fhash:
            return entry["chunks"], entry.get("raw_csv"), True
        chunks, raw_csv = load_file(path)
        self._data[key] = {"hash": fhash, "chunks": chunks, "raw_csv": raw_csv}
        self._save()
        return chunks, raw_csv, False
