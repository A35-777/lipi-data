"""
lipi-data-turbo (Gen 4 Flagship) — Multi-Table Relational CSV Auto-JOIN Engine.
Automatically detects shared foreign keys across CSV tables (e.g. `customer`,
`customer_id`, `sku`, `invoice_id`) and executes real relational LEFT JOINs
before running `AdvancedTableAnalyzer` (`SUM`, `MAX`, `MIN`, `AVG`, `COUNT`,
`WHERE`, `GROUP BY`).
"""

from __future__ import annotations

import csv
import io
from typing import Dict, List, Optional, Tuple

from lipi_data.analytics import AdvancedTableAnalyzer, TableResult
from lipi_data_mini.nlp import ParsedQuery, tokenize


def _rows_to_csv(columns: List[str], rows: List[Dict[str, str]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


class MultiTableEngine:
    """Stores multiple named CSV tables and automatically joins them when a query spans tables."""

    def __init__(self) -> None:
        self.tables: Dict[str, AdvancedTableAnalyzer] = {}

    def add_table(self, csv_text: str, name: str) -> AdvancedTableAnalyzer:
        ta = AdvancedTableAnalyzer(csv_text, name=name)
        self.tables[name] = ta
        return ta

    def _find_join_pairs(self) -> List[Tuple[str, str, str]]:
        """Return (left_name, right_name, shared_key_col) for all joinable table pairs."""
        names = list(self.tables.keys())
        pairs: List[Tuple[str, str, str]] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ln, rn = names[i], names[j]
                lcols = {c.lower(): c for c in self.tables[ln].columns}
                rcols = {c.lower(): c for c in self.tables[rn].columns}
                shared = sorted(set(lcols.keys()) & set(rcols.keys()))
                for sk in shared:
                    pairs.append((ln, rn, lcols[sk]))
        return pairs

    def _build_joined_analyzer(self, left_name: str, right_name: str, join_key: str) -> Tuple[AdvancedTableAnalyzer, Optional[str]]:
        lt = self.tables[left_name]
        rt = self.tables[right_name]
        r_key_col = next((c for c in rt.columns if c.lower() == join_key.lower()), join_key)

        # Group right-table rows by join key so one-to-many relationships aggregate
        # numeric columns cleanly instead of silently dropping duplicate keys.
        r_groups: Dict[str, List[Dict[str, str]]] = {}
        for rr in rt.rows:
            k = str(rr.get(r_key_col, "")).strip().lower()
            if not k:
                continue  # Never join blank keys onto blank keys
            r_groups.setdefault(k, []).append(rr)

        r_index: Dict[str, Dict[str, str]] = {}
        agg_keys = 0
        for k, group_rows in r_groups.items():
            if len(group_rows) == 1:
                r_index[k] = group_rows[0]
                continue
            agg_keys += 1
            merged_r: Dict[str, str] = {}
            for col in rt.columns:
                if col.lower() == join_key.lower():
                    merged_r[col] = group_rows[0].get(col, "")
                elif col in rt.numeric_cols:
                    vals = []
                    for gr in group_rows:
                        s_val = str(gr.get(col, "")).replace(",", "").strip()
                        try:
                            vals.append(float(s_val))
                        except ValueError:
                            pass
                    total_v = sum(vals)
                    merged_r[col] = f"{int(round(total_v))}" if abs(total_v - round(total_v)) < 1e-6 else f"{total_v:.2f}"
                else:
                    merged_r[col] = next(
                        (str(gr.get(col, "")).strip() for gr in group_rows if str(gr.get(col, "")).strip()),
                        "",
                    )
            r_index[k] = merged_r

        joined_cols = list(lt.columns)
        l_col_set = {c.lower() for c in joined_cols}
        r_prefix = right_name.rsplit(".", 1)[0]
        r_col_map: List[Tuple[str, str]] = []
        for c in rt.columns:
            if c.lower() == join_key.lower():
                continue
            target_name = f"{r_prefix}_{c}" if c.lower() in l_col_set else c
            joined_cols.append(target_name)
            r_col_map.append((c, target_name))

        joined_rows: List[Dict[str, str]] = []
        missing_count = 0
        for lr in lt.rows:
            k = str(lr.get(join_key, "")).strip().lower()
            rr = r_index.get(k) if k else None
            if rr is None:
                missing_count += 1
                rr = {}
            merged = dict(lr)
            for src_c, dst_c in r_col_map:
                merged[dst_c] = str(rr.get(src_c, ""))
            joined_rows.append(merged)

        warn_parts: List[str] = []
        if agg_keys:
            warn_parts.append(
                f"Aggregated {agg_keys} one-to-many join key(s) in '{right_name}' without double-counting '{left_name}' rows."
            )
        if missing_count:
            warn_parts.append(f"{missing_count} left row(s) had no match in '{right_name}'.")
        warning = " ".join(warn_parts) if warn_parts else None

        j_name = f"{left_name} ⋈ {right_name} ON {join_key}"
        return AdvancedTableAnalyzer(_rows_to_csv(joined_cols, joined_rows), name=j_name), warning

    def answer(self, parsed: ParsedQuery) -> Optional[TableResult]:
        if not self.tables:
            return None
        q_toks = set(parsed.expanded_terms + parsed.raw_nouns + tokenize(parsed.raw))

        # 1. If 2+ tables exist and query mentions columns from BOTH tables, auto-JOIN first!
        if len(self.tables) >= 2:
            for ln, rn, jk in self._find_join_pairs():
                lt_cols = {t for c in self.tables[ln].columns for t in tokenize(c)}
                rt_cols = {t for c in self.tables[rn].columns for t in tokenize(c)}
                # Require unique contribution from both tables
                only_l = (lt_cols - rt_cols) & q_toks
                only_r = (rt_cols - lt_cols) & q_toks
                if only_l and only_r:
                    joined, warning = self._build_joined_analyzer(ln, rn, jk)
                    tr = joined.answer(parsed)
                    if tr is not None:
                        tr.operation = f"JOIN({jk}) + {tr.operation}"
                        if warning:
                            tr.explanation = f"{tr.explanation} [Note: {warning}]"
                        return tr

        # 2. Otherwise query individual tables
        for ta in self.tables.values():
            tr = ta.answer(parsed)
            if tr is not None:
                return tr
        return None
