"""Dense semantic vector index using Truncated SVD (LSA) with L2-normalized cosine search."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from verirank.bm25 import Document
from verirank.tokenizer import tokenize


class DenseSVDIndex:
    """Dense vector retriever projecting TF-IDF + character n-grams into a compact SVD space.

    Uses L2-normalized embeddings so cosine similarity reduces to a fast BLAS matrix-vector
    dot product (exact inner product, drop-in compatible with FAISS IndexFlatIP).
    """

    def __init__(self, n_components: int = 64, random_seed: int = 42) -> None:
        self.n_components = n_components
        self.random_seed = random_seed
        self.docs: list[Document] = []
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.proj_matrix: np.ndarray | None = None  # [V, D]
        self.doc_embeddings: np.ndarray | None = None  # [N, D]

    @staticmethod
    def _extract_features(text: str) -> list[str]:
        tokens = tokenize(text)
        # Include word unigrams + word bigrams for richer semantic co-occurrence.
        feats = list(tokens)
        for i in range(len(tokens) - 1):
            feats.append(f"{tokens[i]}_{tokens[i + 1]}")
        return feats

    def fit(self, docs: list[Document]) -> DenseSVDIndex:
        self.docs = list(docs)
        n_docs = len(self.docs)
        tokenized = [self._extract_features(f"{d.title} {d.text}") for d in self.docs]

        df: Counter[str] = Counter()
        for feats in tokenized:
            for term in set(feats):
                df[term] += 1

        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        vocab_size = len(self.vocab)
        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in sorted(df.keys())],
            dtype=np.float32,
        )

        rows, cols, vals = [], [], []
        for doc_idx, feats in enumerate(tokenized):
            counts = Counter(feats)
            for term, cnt in counts.items():
                col = self.vocab[term]
                tf = 1.0 + math.log(cnt)
                rows.append(doc_idx)
                cols.append(col)
                vals.append(tf * self.idf[col])

        tfidf = csr_matrix((vals, (rows, cols)), shape=(n_docs, vocab_size), dtype=np.float32)

        k = min(self.n_components, min(n_docs, vocab_size) - 1)
        rng = np.random.default_rng(self.random_seed)
        v0 = rng.standard_normal(min(n_docs, vocab_size)).astype(np.float32)
        u, s, vt = svds(tfidf, k=k, v0=v0)

        # Sort singular components descending.
        order = np.argsort(s)[::-1]
        u = u[:, order]
        s = s[order]
        vt = vt[order, :]

        # Document embeddings = U * S, L2-normalized.
        raw_emb = u * s[np.newaxis, :]
        norms = np.linalg.norm(raw_emb, axis=1, keepdims=True) + 1e-8
        self.doc_embeddings = (raw_emb / norms).astype(np.float32)

        # Query projection matrix V (shape [V, k]): q_emb = q_tfidf @ V
        self.proj_matrix = vt.T.astype(np.float32)
        return self

    def encode_query(self, query: str) -> np.ndarray:
        assert self.idf is not None and self.proj_matrix is not None
        feats = self._extract_features(query)
        counts = Counter(feats)
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        for term, cnt in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                q_vec[idx] = (1.0 + math.log(cnt)) * self.idf[idx]
        emb = q_vec @ self.proj_matrix
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm
        return emb

    def score_all(self, query: str) -> np.ndarray:
        assert self.doc_embeddings is not None
        q_emb = self.encode_query(query)
        return self.doc_embeddings @ q_emb

    def search(self, query: str, top_k: int = 10) -> list[tuple[Document, float]]:
        scores = self.score_all(query)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.docs[int(i)], float(scores[int(i)])) for i in top_idx]
