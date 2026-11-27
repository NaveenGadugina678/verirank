"""Comprehensive unittest suite for VeriRank retrieval, re-ranking, verification, and FastAPI."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from data.corpus import build_corpus, build_eval_queries, build_verification_test_cases
from verirank.api import app
from verirank.bm25 import BM25Index
from verirank.dense import DenseSVDIndex
from verirank.hybrid import HybridRetriever
from verirank.pipeline import VeriRankPipeline
from verirank.reranker import PairwiseReranker
from verirank.verifier import SelfVerifier


class TestVeriRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.docs = build_corpus()
        cls.train_q, cls.test_q = build_eval_queries()
        cls.pipeline = VeriRankPipeline(dense_dim=40).fit(cls.docs, cls.train_q)

    def test_bm25_exact_keyword_hit(self) -> None:
        bm25 = BM25Index().fit(self.docs)
        hits = bm25.search("FlashAttention SRAM HBM tiling", top_k=3)
        self.assertEqual(hits[0][0].doc_id, "ml-01")

    def test_dense_svd_semantic_hit(self) -> None:
        dense = DenseSVDIndex(n_components=40).fit(self.docs)
        hits = dense.search("approximate nearest neighbor proximity graph FAISS", top_k=5)
        top_ids = [d.doc_id for d, _ in hits]
        self.assertIn("ir-02", top_ids)

    def test_hybrid_rrf_merges_candidates(self) -> None:
        hybrid = HybridRetriever(dense_dim=40).fit(self.docs)
        cands = hybrid.retrieve("Redis cache stampede TTL jitter", top_k=5)
        self.assertEqual(cands[0].doc.doc_id, "sys-03")
        self.assertGreater(cands[0].rrf_score, 0.0)

    def test_pairwise_reranker_learns_weights(self) -> None:
        self.assertTrue(self.pipeline.reranker.is_fitted)
        weights = self.pipeline.reranker.feature_importances()
        self.assertEqual(len(weights), 8)
        self.assertTrue(any(abs(v) > 0.05 for v in weights.values()))

    def test_self_verifier_catches_all_adversarial_cases(self) -> None:
        verifier = SelfVerifier()
        for payload, expected_pass, label in build_verification_test_cases():
            report = verifier.verify_json_payload(payload, self.docs)
            self.assertEqual(report.passed, expected_pass, f"Verifier mismatch on {label}")

    def test_end_to_end_ask_is_verified(self) -> None:
        resp = self.pipeline.ask("How does QLoRA fine-tune a 65B model on one GPU?")
        self.assertTrue(resp.verification.passed)
        self.assertEqual(resp.verification.grounding_score, 1.0)
        self.assertGreater(len(resp.claims), 0)

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_search = client.post("/search", json={"query": "LSM tree SSTable compaction", "top_k": 3})
        self.assertEqual(r_search.status_code, 200)
        self.assertEqual(r_search.json()["results"][0]["doc_id"], "sys-01")

        r_ask = client.post("/ask", json={"query": "Bloom filter false positive rate", "top_k": 3})
        self.assertEqual(r_ask.status_code, 200)
        self.assertTrue(r_ask.json()["verification"]["passed"])

        r_verify = client.post(
            "/verify",
            json={
                "payload": {
                    "answer": "FlashAttention achieves 999x speedup.",
                    "claims": [{"statement": "FlashAttention achieves 999x speedup.", "doc_id": "ml-01"}],
                },
                "doc_ids": ["ml-01"],
            },
        )
        self.assertEqual(r_verify.status_code, 200)
        self.assertFalse(r_verify.json()["passed"])
        self.assertIn("999", r_verify.json()["claim_audits"][0]["missing_numbers"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
