"""End-to-end VeriRank pipeline: Hybrid Retrieval -> Re-Ranking -> Grounded Synthesis -> Verification."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from verirank.bm25 import Document
from verirank.hybrid import HybridRetriever, RetrievalCandidate
from verirank.reranker import PairwiseReranker
from verirank.tokenizer import tokenize
from verirank.verifier import SelfVerifier, VerificationReport

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class PipelineResponse:
    query: str
    answer: str
    claims: list[dict[str, str]]
    results: list[RetrievalCandidate]
    verification: VerificationReport
    latency_ms: float


class VeriRankPipeline:
    """Orchestrates retrieval, learned re-ranking, extractive synthesis, and self-verification."""

    def __init__(self, rrf_k: int = 60, dense_dim: int = 48) -> None:
        self.retriever = HybridRetriever(rrf_k=rrf_k, dense_dim=dense_dim)
        self.reranker = PairwiseReranker()
        self.verifier = SelfVerifier()

    def fit(
        self,
        docs: list[Document],
        train_queries: list[tuple[str, dict[str, int]]] | None = None,
    ) -> VeriRankPipeline:
        self.retriever.fit(docs)
        if train_queries:
            train_examples = [
                (q, self.retriever.retrieve(q, top_k=20), qrels)
                for q, qrels in train_queries
            ]
            self.reranker.fit(train_examples)
        return self

    def search(self, query: str, top_k: int = 5, pool_k: int = 20) -> list[RetrievalCandidate]:
        candidates = self.retriever.retrieve(query, top_k=pool_k)
        return self.reranker.rerank(query, candidates, top_k=top_k)

    def _synthesize_grounded_json(
        self, query: str, top_candidates: list[RetrievalCandidate], max_claims: int = 2
    ) -> dict[str, Any]:
        """Extractive grounded synthesizer that selects highest-overlap sentences with citations."""
        q_set = set(tokenize(query))
        claims: list[dict[str, str]] = []

        for cand in top_candidates[:max_claims]:
            sentences = [s.strip() for s in _SENT_SPLIT_RE.split(cand.doc.text) if s.strip()]
            if not sentences:
                continue
            best_sent = max(
                sentences,
                key=lambda s: len(q_set & set(tokenize(s))) / max(len(q_set), 1),
            )
            claims.append({"statement": best_sent, "doc_id": cand.doc.doc_id})

        answer = " ".join(c["statement"] for c in claims) if claims else "No relevant evidence found."
        return {"answer": answer, "claims": claims}

    def ask(self, query: str, top_k: int = 5) -> PipelineResponse:
        t0 = time.perf_counter()
        results = self.search(query, top_k=top_k)
        evidence_docs = [c.doc for c in results]
        payload = self._synthesize_grounded_json(query, results)
        verification = self.verifier.verify_json_payload(payload, evidence_docs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineResponse(
            query=query,
            answer=payload["answer"],
            claims=payload["claims"],
            results=results,
            verification=verification,
            latency_ms=round(latency_ms, 2),
        )
