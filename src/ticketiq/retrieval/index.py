"""Lexical retrieval indexes.

Both score a query against every document with one sparse matrix product, so tens of
thousands of tickets need no vector database or approximate search.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# TF-IDF cosine at which a candidate is flagged. On incident dev data about 25% of known
# duplicate pairs reach it and about 15% of unlinked tickets get such a candidate.
# Precision is unknown until data/annotation/duplicate_audit.csv is filled in.
DUPLICATE_THRESHOLD = 0.5


def _postings(scorer) -> sparse.csr_matrix:
    """The index transposed to term x document, built once.

    A query then only touches the rows of its own terms, with no format conversion.
    """
    if getattr(scorer, "_term_document", None) is None:
        scorer._term_document = scorer.matrix.T.tocsr()
    return scorer._term_document


class TfidfScorer:
    """Cosine similarity of L2-normalised TF-IDF vectors (0 to 1)."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 1)) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range, sublinear_tf=True, strip_accents="unicode"
        )

    def fit(self, documents: Sequence[str]) -> "TfidfScorer":
        self.matrix = self.vectorizer.fit_transform(documents)
        self._term_document = None
        return self

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        return (self.vectorizer.transform(queries) @ _postings(self)).toarray()


class BM25Scorer:
    """Okapi BM25.

    score(q, d) = sum over query terms t of
        idf(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

    k1 controls how fast repeated occurrences stop adding score; b controls how strongly
    long documents are penalised. Everything but the query is precomputed.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.vectorizer = CountVectorizer(strip_accents="unicode", binary=False)

    def fit(self, documents: Sequence[str]) -> "BM25Scorer":
        counts = self.vectorizer.fit_transform(documents).tocsr().astype(np.float64)
        n_docs = counts.shape[0]
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        norm = self.k1 * (1 - self.b + self.b * lengths / max(lengths.mean(), 1e-9))
        rows = np.repeat(np.arange(n_docs), np.diff(counts.indptr))
        data = counts.data * (self.k1 + 1) / (counts.data + norm[rows]) * idf[counts.indices]
        self.matrix = sparse.csr_matrix((data, counts.indices, counts.indptr), counts.shape)
        self._term_document = None
        return self

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        terms = self.vectorizer.transform(queries)
        terms.data[:] = 1  # each distinct query term counts once
        return (terms @ _postings(self)).toarray()


class FusionScorer:
    """Reciprocal rank fusion: combines rankings without having to calibrate their scores."""

    def __init__(self, scorers: list, k: int = 60) -> None:
        self.scorers, self.k = scorers, k

    def fit(self, documents: Sequence[str]) -> "FusionScorer":
        for scorer in self.scorers:
            scorer.fit(documents)
        return self

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        total = 0.0
        for scorer in self.scorers:
            order = np.argsort(-scorer.scores(queries), axis=1, kind="stable")
            ranks = np.empty_like(order)
            np.put_along_axis(ranks, order, np.arange(order.shape[1])[None, :], axis=1)
            total = total + 1.0 / (self.k + 1 + ranks)
        return total


class SearchIndex:
    """A scorer plus the records it indexes.

    `similarity` is always the TF-IDF cosine, because it is bounded and comparable across
    queries; `score` is whatever the ranking method produced.
    """

    def __init__(self, records: pd.DataFrame, texts: Sequence[str], scorer) -> None:
        self.records = records.reset_index(drop=True)
        self.scorer = scorer.fit(list(texts))
        self.cosine = scorer if isinstance(scorer, TfidfScorer) else TfidfScorer().fit(list(texts))

    def search(self, query: str, k: int = 5, where: dict | None = None) -> list[dict]:
        if not query.strip() or k <= 0:
            return []
        scores = self.scorer.scores([query])[0]
        similarity = scores if self.cosine is self.scorer else self.cosine.scores([query])[0]
        allowed = np.ones(len(self.records), dtype=bool)
        for column, value in (where or {}).items():
            allowed &= self.records[column].to_numpy() == value
        # Documents sharing no word with the query are not results.
        candidates = np.flatnonzero(allowed & (similarity > 0))
        best = candidates[np.argsort(-scores[candidates], kind="stable")[:k]]
        return [
            {
                **self.records.iloc[i].to_dict(),
                "score": round(float(scores[i]), 5),
                "similarity": round(float(min(similarity[i], 1.0)), 4),
                "likely_duplicate": bool(similarity[i] >= DUPLICATE_THRESHOLD),
            }
            for i in best
        ]
