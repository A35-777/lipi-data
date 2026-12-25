"""
Lipi Data Gen 4.1 — Unified Knowledge Fabric.
Integrates:
  - Fact Store (typed atomic facts with provenance)
  - Entity Registry & Resolver (fuzzy + alias + ID normalization)
  - Graph Index (entity <-> fact <-> document edges)
  - Temporal Index (chronological event log + period bucketing)
  - Relational Table Store (registered CSV + reconstructed embedded tables)
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from .perception import perceive_document
from .schema import (
    DocumentRecord,
    EntityNode,
    RelationEdge,
    StructuredFact,
    TemporalEvent,
)


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _edit_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    sa = {a[i : i + 2] for i in range(max(1, len(a) - 1))}
    sb = {b[i : i + 2] for i in range(max(1, len(b) - 1))}
    return (2.0 * len(sa & sb)) / (len(sa) + len(sb))


class KnowledgeFabric:
    """Unified graph, relational, temporal, and fact-level knowledge store."""

    def __init__(self) -> None:
        self.documents: Dict[str, DocumentRecord] = {}
        self.facts: List[StructuredFact] = []
        self.fact_by_id: Dict[str, StructuredFact] = {}
        self.entities: Dict[str, EntityNode] = {}
        self._entity_alias_map: Dict[str, str] = {}
        self.edges: List[RelationEdge] = []
        self._adj: Dict[str, List[RelationEdge]] = defaultdict(list)
        self.events: List[TemporalEvent] = []
        self.tables: Dict[str, str] = {}
        self._by_doc_facts: Dict[str, List[StructuredFact]] = defaultdict(list)
        self._by_type_facts: Dict[str, List[StructuredFact]] = defaultdict(list)
        self._by_id_facts: Dict[str, List[StructuredFact]] = defaultdict(list)

    def build(self, raw_docs: List[Dict[str, Any]]) -> None:
        """Rebuild the full Knowledge Fabric from raw document dicts."""
        self.documents.clear()
        self.facts.clear()
        self.fact_by_id.clear()
        self.entities.clear()
        self._entity_alias_map.clear()
        self.edges.clear()
        self._adj.clear()
        self.events.clear()
        self._by_doc_facts.clear()
        self._by_type_facts.clear()
        self._by_id_facts.clear()

        for idx, rd in enumerate(raw_docs):
            rec = perceive_document(rd, idx=idx)
            self.documents[rec.doc_id] = rec

            # Register embedded tables recovered during perception
            for t_i, csv_str in enumerate(rec.embedded_tables_csv):
                self.tables[f"{rec.doc_id}:table{t_i + 1}"] = csv_str

            # Register entities & IDs
            for ent in rec.entities:
                self._upsert_entity(ent, "org_or_item", rec.doc_id)
            for ident in rec.identifiers:
                self._upsert_entity(ident, "id_ref", rec.doc_id)

            # Register facts & edges
            for f in rec.facts:
                self.facts.append(f)
                self.fact_by_id[f.fact_id] = f
                self._by_doc_facts[f.doc_id].append(f)
                self._by_type_facts[f.fact_type].append(f)
                for ident in f.identifiers:
                    self._by_id_facts[_norm_key(ident)].append(f)
                    en = self._upsert_entity(ident, "id_ref", rec.doc_id)
                    if f.fact_id not in en.fact_ids:
                        en.fact_ids.append(f.fact_id)
                    self._add_edge(en.entity_id, f.predicate, f.doc_id, f.evidence.span_text if f.evidence else "")
                for ent in f.entities:
                    en = self._upsert_entity(ent, "org_or_item", rec.doc_id)
                    if f.fact_id not in en.fact_ids:
                        en.fact_ids.append(f.fact_id)
                    self._add_edge(en.entity_id, f.predicate, f.doc_id, f.evidence.span_text if f.evidence else "")

            # Register temporal events
            self.events.extend(rec.events)

        self.events.sort(key=lambda e: e.sort_key)

    def register_table(self, name: str, csv_text: str) -> None:
        self.tables[name] = csv_text

    def _upsert_entity(self, raw_name: str, entity_type: str, doc_id: str) -> EntityNode:
        nk = _norm_key(raw_name)
        if not nk:
            nk = raw_name.lower().strip()
        existing_id = self._entity_alias_map.get(nk)
        if existing_id and existing_id in self.entities:
            node = self.entities[existing_id]
            if doc_id not in node.doc_ids:
                node.doc_ids.append(doc_id)
            if raw_name not in node.aliases:
                node.aliases.append(raw_name)
            return node

        # Fuzzy alias merge for near-identical multi-char names (never merge distinct IDs!)
        if entity_type != "id_ref" and len(nk) >= 7:
            for key, eid in list(self._entity_alias_map.items()):
                if self.entities[eid].entity_type == "id_ref":
                    continue
                if abs(len(key) - len(nk)) <= 2 and _edit_sim(key, nk) >= 0.88:
                    node = self.entities[eid]
                    self._entity_alias_map[nk] = eid
                    if raw_name not in node.aliases:
                        node.aliases.append(raw_name)
                    if doc_id not in node.doc_ids:
                        node.doc_ids.append(doc_id)
                    return node

        eid = f"ENT:{nk}"
        node = EntityNode(
            entity_id=eid,
            canonical_name=raw_name,
            entity_type=entity_type,
            aliases=[raw_name],
            doc_ids=[doc_id],
        )
        self.entities[eid] = node
        self._entity_alias_map[nk] = eid
        return node

    def _add_edge(self, src_id: str, relation: str, dst_id: str, evidence_text: str = "") -> None:
        edge = RelationEdge(src_id=src_id, relation=relation, dst_id=dst_id, doc_id=dst_id, evidence_text=evidence_text)
        self.edges.append(edge)
        self._adj[src_id].append(edge)
        self._adj[dst_id].append(edge)

    def resolve_entity(self, query_name: str, min_sim: float = 0.78) -> Optional[EntityNode]:
        """Resolve an entity name or ID across aliases and minor spelling typos."""
        nk = _norm_key(query_name)
        if not nk:
            return None
        if nk in self._entity_alias_map:
            return self.entities[self._entity_alias_map[nk]]
        # Never fuzzy-match short numeric IDs to wrong IDs (INV-999 != INV-882)
        if re.search(r"\d", query_name):
            return None
        best_node: Optional[EntityNode] = None
        best_sc = min_sim
        for alias_k, eid in self._entity_alias_map.items():
            node = self.entities[eid]
            if node.entity_type == "id_ref":
                continue
            sc = _edit_sim(nk, alias_k)
            if sc >= best_sc:
                best_sc = sc
                best_node = node
        return best_node

    def facts_for_entity(self, name_or_id: str) -> List[StructuredFact]:
        node = self.resolve_entity(name_or_id)
        if node is None:
            nk = _norm_key(name_or_id)
            return list(self._by_id_facts.get(nk, []))
        return [self.fact_by_id[fid] for fid in node.fact_ids if fid in self.fact_by_id]

    def facts_for_type(self, fact_type: str) -> List[StructuredFact]:
        return list(self._by_type_facts.get(fact_type, []))

    def neighbors(self, node_id: str, hops: int = 1) -> Set[str]:
        """Bounded BFS graph traversal from any entity or document node."""
        visited: Set[str] = {node_id}
        frontier: Set[str] = {node_id}
        for _ in range(max(1, hops)):
            nxt: Set[str] = set()
            for cur in frontier:
                for edge in self._adj.get(cur, ()):
                    for target in (edge.src_id, edge.dst_id):
                        if target not in visited:
                            visited.add(target)
                            nxt.add(target)
            frontier = nxt
            if not frontier:
                break
        visited.discard(node_id)
        return visited

    def corpus_gaps(self) -> List[Dict[str, Any]]:
        """Report missing metadata/fields detected across the Knowledge Fabric."""
        return [
            {"doc_id": r.doc_id, "title": r.title, "missing_fields": r.missing_fields}
            for r in self.documents.values()
            if r.missing_fields
        ]

    def summary(self) -> Dict[str, Any]:
        return {
            "documents": len(self.documents),
            "facts": len(self.facts),
            "entities": len(self.entities),
            "edges": len(self.edges),
            "events": len(self.events),
            "tables": len(self.tables),
            "docs_with_gaps": len(self.corpus_gaps()),
        }
