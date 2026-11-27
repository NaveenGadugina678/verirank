"""Learned Pairwise Re-Ranker (RankNet / Lambda-weighted pairwise logistic loss)."""

from __future__ import annotations

import numpy as np

from verirank.hybrid import RetrievalCandidate
from verirank.tokenizer import bigrams, tokenize

FEATURE_NAMES = (
    "bm25_norm",
    "dense_score",
    "rrf_score",
    "body_coverage",
    "title_coverage",
    "bigram_overlap",
    "rank_agreement",
    "exact_title_phrase",
)


def extract_features(query: str, candidates: list[RetrievalCandidate]) -> np.ndarray:
    """Compute an [M, 8] feature matrix for a query's candidate documents."""
    if not candidates:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)

    q_tokens = tokenize(query)
    q_set = set(q_tokens)
    q_bigrams = bigrams(q_tokens)
    q_norm = " ".join(q_tokens)

    max_bm25 = max((c.bm25_score for c in candidates), default=1.0)
    if max_bm25 <= 1e-8:
        max_bm25 = 1.0

    feats = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float64)
    for idx, cand in enumerate(candidates):
        body_toks = tokenize(cand.doc.text)
        title_toks = tokenize(cand.doc.title)
        body_set = set(body_toks)
        title_set = set(title_toks)

        body_cov = len(q_set & body_set) / max(len(q_set), 1)
        title_cov = len(q_set & title_set) / max(len(q_set), 1)

        doc_bigrams = bigrams(title_toks) | bigrams(body_toks)
        bigram_ov = len(q_bigrams & doc_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0

        rank_agree = 1.0 / (1.0 + abs(cand.bm25_rank - cand.dense_rank))
        title_str = " ".join(title_toks)
        exact_phrase = 1.0 if (q_norm and (q_norm in title_str or title_str in q_norm)) else 0.0

        feats[idx] = [
            cand.bm25_score / max_bm25,
            cand.dense_score,
            cand.rrf_score * 30.0,  # Scale RRF into ~[0, 1] range
            body_cov,
            title_cov,
            bigram_ov,
            rank_agree,
            exact_phrase,
        ]
    return feats


class PairwiseReranker:
    """Linear pairwise learning-to-rank model optimized with relevance-gap weighted logistic loss."""

    def __init__(self, l2_reg: float = 1e-2, lr: float = 0.05, epochs: int = 250) -> None:
        self.l2_reg = l2_reg
        self.lr = lr
        self.epochs = epochs
        self.weights = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.is_fitted = False

    def fit(
        self,
        training_examples: list[tuple[str, list[RetrievalCandidate], dict[str, int]]],
    ) -> PairwiseReranker:
        """Train pairwise weights from (query, candidates, {doc_id: relevance_grade}) tuples."""
        pair_diffs: list[np.ndarray] = []
        pair_weights: list[float] = []

        for query, candidates, qrels in training_examples:
            x = extract_features(query, candidates)
            rels = [qrels.get(c.doc.doc_id, 0) for c in candidates]
            m = len(candidates)
            for i in range(m):
                for j in range(m):
                    if rels[i] > rels[j]:
                        pair_diffs.append(x[i] - x[j])
                        # Weight pairs with larger relevance gap (e.g. 2 vs 0) higher.
                        pair_weights.append(float(rels[i] - rels[j]))

        if not pair_diffs:
            self.weights = np.array([0.3, 0.3, 0.4, 0.3, 0.4, 0.3, 0.1, 0.2], dtype=np.float64)
            self.is_fitted = True
            return self

        D = np.vstack(pair_diffs)  # [P, F]
        W_pair = np.array(pair_weights, dtype=np.float64)
        W_pair = W_pair / np.mean(W_pair)

        w = np.zeros(D.shape[1], dtype=np.float64)
        m_adam = np.zeros_like(w)
        v_adam = np.zeros_like(w)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, self.epochs + 1):
            margins = np.clip(D @ w, -30.0, 30.0)
            # Derivative of log(1 + exp(-margin)) w.r.t. margin is -sigmoid(-margin).
            sig_neg = 1.0 / (1.0 + np.exp(margins))
            grad = -(D.T @ (W_pair * sig_neg)) / len(D) + self.l2_reg * w

            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam / (1.0 - beta1**step)
            v_hat = v_adam / (1.0 - beta2**step)
            w -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        self.weights = w
        self.is_fitted = True
        return self

    def rerank(
        self, query: str, candidates: list[RetrievalCandidate], top_k: int = 10
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []
        x = extract_features(query, candidates)
        scores = x @ self.weights if self.is_fitted else np.array([c.rrf_score for c in candidates])

        reranked: list[RetrievalCandidate] = []
        for cand, score in zip(candidates, scores):
            cand.rerank_score = float(score)
            reranked.append(cand)
        reranked.sort(key=lambda c: c.rerank_score, reverse=True)
        return reranked[:top_k]

    def feature_importances(self) -> dict[str, float]:
        return {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, self.weights)}
