"""FastAPI service exposing hybrid search, re-ranking, and self-verification endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from data.corpus import build_corpus, build_eval_queries
from verirank.pipeline import VeriRankPipeline

app = FastAPI(
    title="VeriRank API",
    description="Hybrid BM25 + Dense SVD Retrieval, Learned Pairwise Re-Ranking, and Claim Self-Verification.",
    version="0.1.0",
)

_DOCS = build_corpus()
_TRAIN_Q, _ = build_eval_queries()
_PIPELINE = VeriRankPipeline().fit(_DOCS, _TRAIN_Q)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)


class VerifyRequest(BaseModel):
    payload: dict[str, Any]
    doc_ids: list[str]


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "corpus_size": len(_DOCS),
        "reranker_fitted": _PIPELINE.reranker.is_fitted,
    }


@app.post("/search")
def search(req: SearchRequest) -> dict[str, Any]:
    hits = _PIPELINE.search(req.query, top_k=req.top_k)
    return {
        "query": req.query,
        "results": [
            {
                "doc_id": c.doc.doc_id,
                "title": c.doc.title,
                "domain": c.doc.domain,
                "bm25_score": round(c.bm25_score, 4),
                "dense_score": round(c.dense_score, 4),
                "rrf_score": round(c.rrf_score, 4),
                "rerank_score": round(c.rerank_score, 4),
            }
            for c in hits
        ],
    }


@app.post("/ask")
def ask(req: SearchRequest) -> dict[str, Any]:
    resp = _PIPELINE.ask(req.query, top_k=req.top_k)
    return {
        "query": resp.query,
        "answer": resp.answer,
        "claims": resp.claims,
        "latency_ms": resp.latency_ms,
        "verification": {
            "passed": resp.verification.passed,
            "schema_valid": resp.verification.schema_valid,
            "grounding_score": resp.verification.grounding_score,
            "unsupported_count": resp.verification.unsupported_count,
        },
    }


@app.post("/verify")
def verify(req: VerifyRequest) -> dict[str, Any]:
    doc_map = {d.doc_id: d for d in _DOCS}
    evidence = [doc_map[did] for did in req.doc_ids if did in doc_map]
    report = _PIPELINE.verifier.verify_json_payload(req.payload, evidence)
    return {
        "passed": report.passed,
        "schema_valid": report.schema_valid,
        "grounding_score": report.grounding_score,
        "unsupported_count": report.unsupported_count,
        "schema_errors": report.schema_errors,
        "claim_audits": [
            {
                "statement": a.statement,
                "cited_doc_id": a.cited_doc_id,
                "supported": a.supported,
                "lexical_support": a.lexical_support,
                "missing_numbers": a.missing_numbers,
                "reason": a.reason,
            }
            for a in report.claim_audits
        ],
    }
