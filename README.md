# VeriRank — Hybrid Retrieval, Learned Re-Ranking & Self-Verification Engine

A self-contained, production-ready retrieval and verification pipeline built in Python (`numpy`, `scipy`, `FastAPI`). VeriRank combines sparse lexical search (**Okapi BM25**), dense semantic search (**Truncated SVD / LSA**), **Reciprocal Rank Fusion (RRF)**, a **learned pairwise RankNet re-ranker**, and a **JSON schema + atomic claim self-verification gate** that catches fabricated numbers, invalid citations, and unsupported claims.

## Architecture

```
Query ──┬──► BM25 Inverted Index (sparse exact match) ──┐
        │                                               ├──► Reciprocal Rank Fusion (RRF, k=60)
        └──► Truncated SVD Index (dense cosine) ────────┘                 │
                                                                          ▼
                                                     Pairwise RankNet Re-Ranker (8 features)
                                                                          │
                                                                          ▼
                                                     Extractive Grounded JSON Synthesizer
                                                                          │
                                                                          ▼
                                                     Self-Verification Gate (Schema + Numeric + Lexical)
```

### Key Components
- **Okapi BM25 (`verirank/bm25.py`):** Inverted index with title boosting (`title_weight=2.0`), IDF weighting, and document-length normalization (`k1=1.5`, `b=0.75`).
- **Dense SVD Vector Index (`verirank/dense.py`):** Projects TF-IDF unigrams + bigrams into an L2-normalized semantic subspace via `scipy.sparse.linalg.svds` for fast BLAS dot-product cosine search (drop-in compatible with FAISS `IndexFlatIP`).
- **Hybrid Fusion (`verirank/hybrid.py`):** Merges top sparse and dense pools using rank-based Reciprocal Rank Fusion (`1 / (60 + rank)`), avoiding uncalibrated score mixing.
- **Learned Pairwise Re-Ranker (`verirank/reranker.py`):** Trains an 8-feature linear RankNet model with relevance-gap weighted pairwise logistic loss and Adam + L2 regularization (`bm25_norm`, `dense_score`, `rrf_score`, `body_coverage`, `title_coverage`, `bigram_overlap`, `rank_agreement`, `exact_title_phrase`).
- **Self-Verification Gate (`verirank/verifier.py`):** Validates JSON schema, verifies cited `doc_id` existence, enforces unit-aware numeric consistency (`99x`, `48GB`, `1.5`, `95%`), and scores lexical + bigram grounding per atomic claim.
- **FastAPI Service (`verirank/api.py`):** Exposes `/health`, `/search`, `/ask`, and `/verify` with Pydantic v2 validation and Docker support.

## Verified Benchmarks

Run `python3 benchmarks/run_benchmarks.py` to reproduce on the held-out test split (24 graded queries over 48 ML/IR/Systems documents):

### Retrieval Ablation (Held-Out Test Split)

| Pipeline | Recall@5 | MRR@10 | NDCG@10 | Mean (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BM25 Only (Sparse) | 0.7917 | 1.0000 | 0.9338 | 0.02 | 0.03 |
| Dense SVD Only | 0.8333 | 1.0000 | 0.9434 | 0.04 | 0.05 |
| Hybrid (BM25 + Dense RRF) | 0.8125 | 1.0000 | 0.9373 | 0.11 | 0.11 |
| **Hybrid + Learned Re-Ranker** | **0.8333** | **1.0000** | **0.9376** | 1.27 | **1.30** |

### Learned Pairwise Re-Ranker Weights (Top Features)
`bm25_norm` (`+1.3835`), `dense_score` (`+1.2245`), `rank_agreement` (`+1.0621`), `body_coverage` (`+0.8205`), `rrf_score` (`+0.5290`), `title_coverage` (`+0.3125`), `bigram_overlap` (`+0.1627`).

### Self-Verification Gate (20 Cases: 10 Grounded / 10 Adversarial)
- **Hallucination Detection Precision:** `1.0000` (10 TP, 0 FP)
- **Hallucination Detection Recall:** `1.0000` (0 FN, 10 TN)
- **Hallucination Detection F1:** `1.0000`

## Quick Start

```bash
pip install -r requirements.txt

# Run all 7 unit & FastAPI integration tests
python3 -m unittest discover -s tests -v

# Run retrieval ablation & self-verification benchmarks
python3 benchmarks/run_benchmarks.py

# Start the FastAPI server
uvicorn verirank.api:app --reload --port 8000
```

### Example API Request
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How does QLoRA fine-tune a 65B model on one GPU?", "top_k": 3}'
```

### Docker
```bash
docker build -t verirank .
docker run -p 8000:8000 verirank
```
