"""Hybrid sparse + dense retrieval using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass

from verirank.bm25 import BM25Index, Document
from verirank.dense import DenseSVDIndex


@dataclass
class RetrievalCandidate:
    doc: Document
    doc_idx: int
    bm25_score: float
    dense_score: float
    bm25_rank: int
    dense_rank: int
    rrf_score: float
    rerank_score: float = 0.0


class HybridRetriever:
    """Combines BM25 sparse retrieval and Dense SVD retrieval via Reciprocal Rank Fusion."""

    def __init__(self, rrf_k: int = 60, dense_dim: int = 64) -> None:
        self.rrf_k = rrf_k
        self.bm25 = BM25Index()
        self.dense = DenseSVDIndex(n_components=dense_dim)
        self.docs: list[Document] = []

    def fit(self, docs: list[Document]) -> HybridRetriever:
        self.docs = list(docs)
        self.bm25.fit(self.docs)
        self.dense.fit(self.docs)
        return self

    def retrieve(self, query: str, top_k: int = 20) -> list[RetrievalCandidate]:
        n = len(self.docs)
        bm25_scores = self.bm25.score_all(query)
        dense_scores = self.dense.score_all(query)

        bm25_order = sorted(range(n), key=lambda i: bm25_scores.get(i, 0.0), reverse=True)
        dense_order = sorted(range(n), key=lambda i: float(dense_scores[i]), reverse=True)

        bm25_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        dense_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(dense_order)}

        # Gather union of top candidates from both sparse and dense retrievers.
        pool_size = min(n, max(top_k * 2, 25))
        pool = set(bm25_order[:pool_size]) | set(dense_order[:pool_size])

        candidates: list[RetrievalCandidate] = []
        for idx in pool:
            b_rank = bm25_ranks[idx]
            d_rank = dense_ranks[idx]
            rrf = (1.0 / (self.rrf_k + b_rank)) + (1.0 / (self.rrf_k + d_rank))
            candidates.append(
                RetrievalCandidate(
                    doc=self.docs[idx],
                    doc_idx=idx,
                    bm25_score=float(bm25_scores.get(idx, 0.0)),
                    dense_score=float(dense_scores[idx]),
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                    rrf_score=rrf,
                )
            )

        candidates.sort(key=lambda c: c.rrf_score, reverse=True)
        return candidates[:top_k]
