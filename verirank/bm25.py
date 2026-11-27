"""Okapi BM25 sparse lexical retriever backed by an inverted index."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from verirank.tokenizer import tokenize


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    domain: str = "general"


class BM25Index:
    """Okapi BM25 retriever with inverted posting lists and title boosting."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, title_weight: float = 2.0) -> None:
        self.k1 = k1
        self.b = b
        self.title_weight = title_weight
        self.docs: list[Document] = []
        self.doc_lengths: list[float] = []
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)

    def fit(self, docs: list[Document]) -> BM25Index:
        self.docs = list(docs)
        self.doc_lengths = []
        self.postings = defaultdict(list)
        df: Counter[str] = Counter()

        for idx, doc in enumerate(self.docs):
            body_tokens = tokenize(doc.text)
            title_tokens = tokenize(doc.title)
            tf: dict[str, float] = defaultdict(float)
            for tok in body_tokens:
                tf[tok] += 1.0
            for tok in title_tokens:
                tf[tok] += self.title_weight

            doc_len = float(len(body_tokens)) + self.title_weight * float(len(title_tokens))
            self.doc_lengths.append(max(doc_len, 1.0))

            for term, freq in tf.items():
                df[term] += 1
                self.postings[term].append((idx, freq))

        n_docs = len(self.docs)
        self.avgdl = sum(self.doc_lengths) / max(n_docs, 1)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    def score_all(self, query: str) -> dict[int, float]:
        q_tokens = tokenize(query)
        scores: dict[int, float] = defaultdict(float)
        for term in q_tokens:
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for doc_idx, tf in self.postings[term]:
                dl = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def search(self, query: str, top_k: int = 10) -> list[tuple[Document, float]]:
        scores = self.score_all(query)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.docs[idx], float(score)) for idx, score in ranked]
