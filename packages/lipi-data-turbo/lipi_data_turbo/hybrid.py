"""
lipi-data-turbo (Gen 4 Flagship) — 3-Signal Hybrid Retrieval Engine:
  1. Sparse: Inverted Okapi BM25
  2. Dense (Built-in, Pure NumPy, Zero Downloads): Subword Char (3-5g) + Word TF-IDF -> Truncated SVD/LSA
  3. Dense Neural (Optional, Confidence-Gated): `intfloat/multilingual-e5-small` via sentence-transformers
Fused via weighted Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lipi_data_mini.nlp import strip_agglutinative_suffix, tokenize


def _subword_features(text: str) -> List[str]:
    """Generate combined word + stemmed + char (3-4g) features for cross-lingual/typo density."""
    toks = tokenize(text)
    feats: List[str] = []
    for t in toks:
        feats.append(f"w:{t}")
        st = strip_agglutinative_suffix(t)
        if st != t:
            feats.append(f"w:{st}")
        if len(t) >= 3:
            p = f"^{t}$"
            for n in (3, 4):
                if len(p) >= n:
                    for i in range(len(p) - n + 1):
                        feats.append(f"c:{p[i:i+n]}")
    return feats


class HybridRetriever:
    """
    Pure-NumPy Sparse + Dense (LSA/SVD) + Optional Neural Bi-Encoder retriever
    fused via Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, lsa_dim: int = 48, enable_neural: bool = False) -> None:
        self.lsa_dim = lsa_dim
        self.enable_neural = enable_neural
        self._neural_model: Any = None
        self._neural_probed = False
        self._neural_vecs: Optional[np.ndarray] = None

        self.docs: List[Dict[str, Any]] = []
        # BM25 structures
        self._doc_lens: List[int] = []
        self._avgdl: float = 1.0
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._title_postings: Dict[str, set] = defaultdict(set)
        self._doc_cats: List[str] = []
        self._doc_tbs: List[str] = []
        self._doc_outstanding: List[bool] = []
        self.vocab: set = set()

        # LSA/SVD Dense structures (pure NumPy)
        self._feat_index: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._vk: Optional[np.ndarray] = None      # (k, V)
        self._lsa_vecs: Optional[np.ndarray] = None  # (N, k) normalized

    def _get_neural_model(self) -> Any:
        if not self.enable_neural:
            return None
        if not self._neural_probed:
            self._neural_probed = True
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._neural_model = SentenceTransformer(
                    "intfloat/multilingual-e5-small", local_files_only=True
                )
            except Exception:
                self._neural_model = None
        return self._neural_model

    def fit(self, docs: List[Dict[str, Any]]) -> None:
        """Build BM25 inverted index + pure-NumPy LSA/SVD dense index (+ optional neural)."""
        self.docs = list(docs)
        n = len(self.docs)
        self._doc_lens = []
        self._postings = defaultdict(list)
        self._title_postings = defaultdict(set)
        self._doc_cats = []
        self._doc_tbs = []
        self._doc_outstanding = []

        if n == 0:
            self.vocab = set()
            self._lsa_vecs = None
            self._neural_vecs = None
            return

        # 1. Sparse BM25 index
        doc_feats: List[Counter] = []
        feat_df: Counter = Counter()

        for idx, doc in enumerate(self.docs):
            title = str(doc.get("title", ""))
            text = str(doc.get("text", ""))
            self._doc_cats.append(str(doc.get("category", "")).lower())
            self._doc_tbs.append(str(doc.get("time_bucket", "")).lower())
            self._doc_outstanding.append("outstanding" in title.lower())

            for t in set(tokenize(title)):
                self._title_postings[t].add(idx)

            body_toks = tokenize(f"{title} {text}")
            stemmed = [
                strip_agglutinative_suffix(t)
                for t in body_toks
                if strip_agglutinative_suffix(t) != t
            ]
            self._doc_lens.append(max(1, len(body_toks)))
            for term, freq in Counter(body_toks + stemmed).items():
                self._postings[term].append((idx, freq))

            fc = Counter(_subword_features(f"{title} {title} {text}"))
            doc_feats.append(fc)
            for feat in fc.keys():
                feat_df[feat] += 1

        self.vocab = set(self._postings.keys())
        self._avgdl = sum(self._doc_lens) / n

        # 2. Pure-NumPy Subword TF-IDF + Truncated SVD (LSA) Dense Index
        # Cap vocabulary to top 2048 informative features for speed & tiny RAM
        top_feats = [f for f, _ in feat_df.most_common(2048)]
        self._feat_index = {f: i for i, f in enumerate(top_feats)}
        v_size = len(top_feats)

        if v_size >= 2 and n >= 1:
            idf = np.zeros(v_size, dtype=np.float32)
            for f, i in self._feat_index.items():
                idf[i] = math.log((n + 1.0) / (feat_df[f] + 1.0)) + 1.0
            self._idf = idf

            mat = np.zeros((n, v_size), dtype=np.float32)
            for row_idx, fc in enumerate(doc_feats):
                for f, cnt in fc.items():
                    col = self._feat_index.get(f)
                    if col is not None:
                        mat[row_idx, col] = (1.0 + math.log(cnt)) * idf[col]

            # Normalize rows before SVD
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat /= norms

            k = min(self.lsa_dim, n, v_size)
            if n >= 2 and k >= 1:
                try:
                    u, s, vt = np.linalg.svd(mat, full_matrices=False)
                    uk = u[:, :k] * s[:k]
                    self._vk = vt[:k, :]  # (k, V)
                    u_norms = np.linalg.norm(uk, axis=1, keepdims=True)
                    u_norms[u_norms == 0] = 1.0
                    self._lsa_vecs = (uk / u_norms).astype(np.float32)
                except Exception:
                    self._vk = None
                    self._lsa_vecs = mat
            else:
                self._vk = None
                self._lsa_vecs = mat
        else:
            self._idf = None
            self._vk = None
            self._lsa_vecs = None

        # 3. Optional Neural Bi-Encoder embeddings (only if locally cached)
        model = self._get_neural_model()
        if model is not None:
            try:
                passages = [f"passage: {d.get('title','')} {d.get('text','')}" for d in self.docs]
                vecs = model.encode(passages, normalize_embeddings=True)
                self._neural_vecs = np.asarray(vecs, dtype=np.float32)
            except Exception:
                self._neural_vecs = None
        else:
            self._neural_vecs = None

    def _encode_lsa(self, text: str) -> Optional[np.ndarray]:
        if self._idf is None or self._lsa_vecs is None:
            return None
        fc = Counter(_subword_features(text))
        vec = np.zeros(len(self._idf), dtype=np.float32)
        word_hits = 0
        char_hits = 0
        for f, cnt in fc.items():
            col = self._feat_index.get(f)
            if col is not None:
                vec[col] = (1.0 + math.log(cnt)) * self._idf[col]
                if f.startswith("w:"):
                    word_hits += 1
                else:
                    char_hits += 1
        # Require meaningful feature overlap (at least 1 exact word or >=50% subword coverage)
        total_feats = max(1, len(fc))
        if word_hits == 0 and (char_hits / total_feats) < 0.55:
            return None
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            return None
        vec /= norm
        if self._vk is not None:
            proj = self._vk @ vec
            pnorm = float(np.linalg.norm(proj))
            if pnorm > 0.0:
                return proj / pnorm
            return None
        return vec

    def search(
        self,
        terms: List[str],
        raw_query: str,
        concepts: List[str],
        time_filter: Optional[str] = None,
        top_k: int = 8,
    ) -> Tuple[List[Tuple[float, List[str], Dict[str, Any]]], List[str]]:
        """
        Execute multi-signal hybrid retrieval fused via Reciprocal Rank Fusion (RRF).
        Returns (ranked_hits, active_retriever_names).
        """
        n = len(self.docs)
        if n == 0:
            return [], []

        active: List[str] = ["bm25"]
        bm25_scores: Dict[int, float] = defaultdict(float)
        matched_terms: Dict[int, List[str]] = defaultdict(list)

        # Signal 1: Sparse BM25
        k1, b = 1.5, 0.75
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            title_hits = self._title_postings.get(term)
            for idx, freq in postings:
                dl = self._doc_lens[idx]
                tf_p = (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / self._avgdl)))
                bm25_scores[idx] += idf * (tf_p + (1.4 if title_hits and idx in title_hits else 0.0))
                matched_terms[idx].append(term)

        cset = set(concepts)
        want_neg = "neg_missing" in cset
        for idx in range(n):
            if self._doc_cats[idx] and self._doc_cats[idx] in cset:
                bm25_scores[idx] += 4.5
            if time_filter and self._doc_tbs[idx] == time_filter:
                bm25_scores[idx] += 5.0
            if want_neg and self._doc_outstanding[idx]:
                bm25_scores[idx] += 4.0

        bm25_ranked = [
            idx for idx, sc in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True) if sc > 0
        ]

        # Signal 2: Dense pure-NumPy subword LSA/SVD cosine similarity (content terms only!)
        lsa_ranked: List[int] = []
        lsa_scores: Dict[int, float] = {}
        q_vec = self._encode_lsa(" ".join(terms))
        if q_vec is not None and self._lsa_vecs is not None:
            active.append("lsa_dense")
            sims = self._lsa_vecs @ q_vec
            order = np.argsort(-sims)
            for i in order:
                s_val = float(sims[i])
                if s_val >= 0.16:
                    idx = int(i)
                    lsa_scores[idx] = s_val
                    lsa_ranked.append(idx)

        # Signal 3: Optional neural multilingual bi-encoder
        neural_ranked: List[int] = []
        neural_scores: Dict[int, float] = {}
        if self._neural_vecs is not None and self._neural_model is not None:
            try:
                active.append("e5_neural")
                nv = self._neural_model.encode(f"query: {raw_query}", normalize_embeddings=True)
                nsims = self._neural_vecs @ np.asarray(nv, dtype=np.float32)
                for i in np.argsort(-nsims):
                    sv = float(nsims[i])
                    if sv >= 0.30:
                        idx = int(i)
                        neural_scores[idx] = sv
                        neural_ranked.append(idx)
            except Exception:
                pass

        # Reciprocal Rank Fusion (RRF) scaled to interpretable BM25-compatible magnitude
        rrf_k = 40.0
        fused: Dict[int, float] = defaultdict(float)

        for rank, idx in enumerate(bm25_ranked):
            fused[idx] += 2.2 * (1.0 / (rrf_k + rank + 1.0)) * 50.0 + bm25_scores[idx] * 0.72
        for rank, idx in enumerate(lsa_ranked):
            fused[idx] += 1.4 * (1.0 / (rrf_k + rank + 1.0)) * 50.0 + lsa_scores[idx] * 6.0
        for rank, idx in enumerate(neural_ranked):
            fused[idx] += 2.0 * (1.0 / (rrf_k + rank + 1.0)) * 50.0 + neural_scores[idx] * 10.0

        # If BM25 had zero keyword hits AND dense LSA score is weak, abstain cleanly (prevents hallucinations)
        if not bm25_ranked and (not lsa_scores or max(lsa_scores.values()) < 0.55) and not neural_ranked:
            return [], active

        final = sorted(
            ((sc, matched_terms.get(idx, []), self.docs[idx]) for idx, sc in fused.items() if sc > 0.5),
            key=lambda x: x[0],
            reverse=True,
        )[:top_k]
        return final, active
