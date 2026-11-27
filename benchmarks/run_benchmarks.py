#!/usr/bin/env python3
"""Reproducible retrieval ablation & self-verification benchmark for VeriRank."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repo root is on sys.path when invoked directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.corpus import build_corpus, build_eval_queries, build_verification_test_cases
from verirank.bm25 import BM25Index
from verirank.dense import DenseSVDIndex
from verirank.hybrid import HybridRetriever
from verirank.reranker import PairwiseReranker
from verirank.verifier import SelfVerifier


def recall_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 5) -> float:
    relevant = {d for d, r in qrels.items() if r > 0}
    if not relevant:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant)
    return hits / len(relevant)


def mrr_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    def dcg(rels: list[int]) -> float:
        return sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(rels))

    actual_rels = [qrels.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal_rels = sorted(qrels.values(), reverse=True)[:k]
    idcg = dcg(ideal_rels)
    return dcg(actual_rels) / idcg if idcg > 0 else 0.0


def eval_system(name: str, search_fn, test_queries: list[tuple[str, dict[str, int]]]) -> dict[str, float]:
    recalls, mrrs, ndcgs, latencies = [], [], [], []
    # Warmup
    _ = search_fn(test_queries[0][0])
    for query, qrels in test_queries:
        t0 = time.perf_counter()
        ranked_ids = search_fn(query)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        recalls.append(recall_at_k(ranked_ids, qrels, k=5))
        mrrs.append(mrr_at_k(ranked_ids, qrels, k=10))
        ndcgs.append(ndcg_at_k(ranked_ids, qrels, k=10))

    return {
        "name": name,
        "recall@5": float(np.mean(recalls)),
        "mrr@10": float(np.mean(mrrs)),
        "ndcg@10": float(np.mean(ndcgs)),
        "mean_ms": float(np.mean(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
    }


def main() -> None:
    docs = build_corpus()
    train_queries, test_queries = build_eval_queries()

    bm25 = BM25Index().fit(docs)
    dense = DenseSVDIndex(n_components=40).fit(docs)
    hybrid = HybridRetriever(rrf_k=60, dense_dim=40).fit(docs)

    train_examples = [
        (q, hybrid.retrieve(q, top_k=20), qrels)
        for q, qrels in train_queries
    ]
    reranker = PairwiseReranker(l2_reg=0.02, lr=0.05, epochs=250).fit(train_examples)

    rows = [
        eval_system(
            "BM25 Only (Sparse)",
            lambda q: [d.doc_id for d, _ in bm25.search(q, top_k=10)],
            test_queries,
        ),
        eval_system(
            "Dense SVD Only",
            lambda q: [d.doc_id for d, _ in dense.search(q, top_k=10)],
            test_queries,
        ),
        eval_system(
            "Hybrid (BM25 + Dense RRF)",
            lambda q: [c.doc.doc_id for c in hybrid.retrieve(q, top_k=10)],
            test_queries,
        ),
        eval_system(
            "Hybrid + Learned Re-Ranker",
            lambda q: [c.doc.doc_id for c in reranker.rerank(q, hybrid.retrieve(q, top_k=20), top_k=10)],
            test_queries,
        ),
    ]

    print(f"=== VeriRank Retrieval Ablation (Held-Out Test Split: {len(test_queries)} Queries, {len(docs)} Docs) ===")
    print(f"{'Pipeline':<28}{'Recall@5':>10}{'MRR@10':>10}{'NDCG@10':>10}{'Mean(ms)':>10}{'p95(ms)':>10}")
    print("-" * 78)
    for r in rows:
        print(
            f"{r['name']:<28}"
            f"{r['recall@5']:>10.4f}"
            f"{r['mrr@10']:>10.4f}"
            f"{r['ndcg@10']:>10.4f}"
            f"{r['mean_ms']:>10.2f}"
            f"{r['p95_ms']:>10.2f}"
        )

    print("\n=== Learned Pairwise Re-Ranker Feature Weights ===")
    for feat, weight in sorted(reranker.feature_importances().items(), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {feat:<22}: {weight:+.4f}")

    # Self-verification gate evaluation
    verifier = SelfVerifier()
    cases = build_verification_test_cases()
    tp = fp = tn = fn = 0
    for payload, expected_pass, _ in cases:
        report = verifier.verify_json_payload(payload, docs)
        predicted_hallucination = not report.passed
        actual_hallucination = not expected_pass
        if predicted_hallucination and actual_hallucination:
            tp += 1
        elif predicted_hallucination and not actual_hallucination:
            fp += 1
        elif not predicted_hallucination and not actual_hallucination:
            tn += 1
        else:
            fn += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    print(f"\n=== Self-Verification Gate ({len(cases)} Cases: 10 Valid / 10 Adversarial) ===")
    print(f"  Hallucination Detection Precision : {precision:.4f} (TP={tp}, FP={fp})")
    print(f"  Hallucination Detection Recall    : {recall:.4f} (FN={fn}, TN={tn})")
    print(f"  Hallucination Detection F1        : {f1:.4f}")


if __name__ == "__main__":
    main()
