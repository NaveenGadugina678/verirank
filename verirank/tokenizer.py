"""Domain-aware text tokenizer preserving technical terms, symbols, and numbers."""

from __future__ import annotations

import re

STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "of", "in", "to", "for", "with", "on",
    "at", "from", "by", "about", "as", "into", "through", "during", "before",
    "after", "above", "below", "between", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "and",
    "but", "if", "or", "because", "while", "what", "which", "who", "this",
    "that", "these", "those", "it", "its", "we", "our", "they", "their",
})

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._+-][a-zA-Z0-9]+)*")
_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9])\d+(?:\.\d+)?(?:%|ms|gb|mb|kb|bit|x|b|k|m)?(?![a-zA-Z0-9])", re.IGNORECASE)


def _light_stem(token: str) -> str:
    """Lightweight suffix normalization that keeps technical stems intact."""
    if len(token) <= 4 or any(ch.isdigit() for ch in token):
        return token
    for suffix in ("ings", "ing", "ations", "ation", "ments", "ment", "ities", "ity", "ies", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize technical prose while retaining identifiers and numeric values."""
    raw = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        if remove_stopwords and tok in STOPWORDS:
            continue
        out.append(_light_stem(tok) if stem else tok)
    return out


def bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Return adjacent token pairs for phrase-overlap scoring."""
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def extract_numbers(text: str) -> set[str]:
    """Extract numeric literals (integers, decimals, percentages) for claim verification."""
    return {m.lower() for m in _NUMBER_RE.findall(text)}
