"""
lipi-data-turbo (Gen 4 Flagship) — Exact-Span Fact Verifier &
Cross-Document Numeric Conflict Detector.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from lipi_data_mini.analyzer import MONEY_RE


def _to_float(raw: str) -> Optional[float]:
    s = re.sub(r"[₹$€£,\s]|Rs\.?|INR|USD|EUR|GBP", "", raw, flags=re.IGNORECASE).strip()
    try:
        return float(s)
    except ValueError:
        return None


def _norm_span(text: str) -> str:
    s = re.sub(r"(?:rs\.?|inr)", "₹", text.lower(), flags=re.IGNORECASE)
    return re.sub(r"[,\s]+", "", s)


@dataclass
class ConflictAlert:
    topic: str
    values: List[Dict[str, str]]  # [{"doc_id": ..., "title": ..., "value": ...}]
    message: str


@dataclass
class VerificationReport:
    grounded: bool
    calibrated_confidence: float  # 0.0 - 1.0
    label: str                    # VERIFIED | HIGH | MEDIUM | LOW | ABSTAIN
    conflicts: List[ConflictAlert] = field(default_factory=list)


def detect_conflicts(
    hits: List[Tuple[float, List[str], Dict[str, Any]]],
    intent: str,
) -> List[ConflictAlert]:
    """
    Detect when two documents report conflicting primary currency amounts for the
    same topic/period — works both WITH metadata (category+time_bucket) and
    WITHOUT metadata (metadata-free fallback across top-scoring hits).
    """
    if intent not in ("money", "conflict") or len(hits) < 2:
        return []

    groups: Dict[Tuple[str, str], List[Tuple[float, str, Dict[str, Any]]]] = {}
    untagged: List[Tuple[float, str, Dict[str, Any]]] = []
    top_sc = hits[0][0] if hits else 0.0

    for sc, _m, doc in hits[:6]:
        cat = str(doc.get("category", "")).lower()
        tb = str(doc.get("time_bucket", "")).lower()
        m = MONEY_RE.search(doc.get("text", ""))
        if not m:
            continue
        val = _to_float(m.group(0))
        if val is None or val <= 0:
            continue
        if cat and tb:
            groups.setdefault((cat, tb), []).append((val, m.group(0).strip(), doc))
        elif sc >= max(2.0, top_sc * 0.55):
            untagged.append((val, m.group(0).strip(), doc))

    alerts: List[ConflictAlert] = []
    for (cat, tb), entries in groups.items():
        if len(entries) < 2:
            continue
        unique_vals = {round(v, 2) for v, _, _ in entries}
        if len(unique_vals) >= 2:
            vals_info = [
                {
                    "doc_id": str(d.get("id", "")),
                    "title": str(d.get("title", "")),
                    "value": raw,
                }
                for _, raw, d in entries
            ]
            summary = " vs ".join(f"{vi['doc_id']}={vi['value']}" for vi in vals_info)
            alerts.append(
                ConflictAlert(
                    topic=f"{cat} ({tb})",
                    values=vals_info,
                    message=f"Conflicting {cat} figures detected for {tb}: {summary}.",
                )
            )

    if not alerts and len(untagged) >= 2:
        v0, r0, d0 = untagged[0]
        v1, r1, d1 = untagged[1]
        if abs(v0 - v1) / max(1.0, max(v0, v1)) > 0.01:
            vals_info = [
                {"doc_id": str(d0.get("id", "")), "title": str(d0.get("title", "")), "value": r0},
                {"doc_id": str(d1.get("id", "")), "title": str(d1.get("title", "")), "value": r1},
            ]
            alerts.append(
                ConflictAlert(
                    topic="untagged_records",
                    values=vals_info,
                    message=f"Conflicting figures detected across untagged documents: {d0.get('id')}={r0} vs {d1.get('id')}={r1}.",
                )
            )
    return alerts


def verify_answer(
    headline: str,
    found: bool,
    raw_score: float,
    hits: List[Tuple[float, List[str], Dict[str, Any]]],
    intent: str,
    is_computed: bool = False,
) -> VerificationReport:
    """
    Ground every extracted headline literally against the retrieved documents
    and surface calibrated confidence + cross-doc conflict alerts.
    """
    if not found or not headline or headline.lower().startswith("no reliable"):
        return VerificationReport(
            grounded=True,
            calibrated_confidence=0.0,
            label="ABSTAIN",
            conflicts=[],
        )

    conflicts = detect_conflicts(hits, intent)

    if is_computed:
        conf = 0.98 if not conflicts else 0.78
        return VerificationReport(
            grounded=True,
            calibrated_confidence=conf,
            label="VERIFIED" if not conflicts else "MEDIUM",
            conflicts=conflicts,
        )

    # Exact-span grounding (currency/comma-normalized so '₹1,40,000' matches 'INR 140000')
    h_clean = re.sub(r"[,.;:\s]+$", "", headline).lower()
    h_norm = _norm_span(h_clean)
    grounded = False
    for _sc, _m, doc in hits[:4]:
        corpus = f"{doc.get('title','')} {doc.get('text','')}".lower()
        if h_clean in corpus or (len(h_norm) >= 2 and h_norm in _norm_span(corpus)):
            grounded = True
            break

    # Logistic-like calibration from score + grounding + conflicts
    norm_sc = min(1.0, max(0.0, raw_score / 22.0))
    conf = norm_sc * 0.75 + (0.25 if grounded else 0.0)
    if conflicts:
        conf = max(0.35, conf - 0.22)
    conf = round(min(0.99, max(0.05, conf)), 3)

    if conflicts:
        label = "CONFLICT"
    elif grounded and conf >= 0.78:
        label = "VERIFIED"
    elif conf >= 0.62:
        label = "HIGH"
    elif conf >= 0.40:
        label = "MEDIUM"
    else:
        label = "LOW"

    return VerificationReport(
        grounded=grounded,
        calibrated_confidence=conf,
        label=label,
        conflicts=conflicts,
    )
