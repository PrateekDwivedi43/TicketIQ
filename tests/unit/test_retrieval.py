import math

import numpy as np
import pandas as pd
import pytest

from ticketiq.retrieval.evaluate import metrics
from ticketiq.retrieval.index import BM25Scorer, FusionScorer, SearchIndex, TfidfScorer

DOCS = ["disk full error on node", "login password reset", "disk disk replaced", "unrelated text"]


def reference_bm25(query: str, docs: list[str], k1: float, b: float) -> list[float]:
    """Direct, slow implementation of the formula, to check the sparse one."""
    tokens = [d.split() for d in docs]
    average = sum(map(len, tokens)) / len(tokens)
    result = []
    for doc in tokens:
        total = 0.0
        for term in set(query.split()):
            df = sum(term in other for other in tokens)
            if not df:
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            tf = doc.count(term)
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / average))
        result.append(total)
    return result


@pytest.mark.parametrize("k1,b", [(1.2, 0.75), (0.9, 0.0), (1.6, 1.0)])
def test_bm25_matches_reference(k1, b):
    query = "disk error disk missing"
    got = BM25Scorer(k1, b).fit(DOCS).scores([query])[0]
    np.testing.assert_allclose(got, reference_bm25(query, DOCS, k1, b))


def test_fusion_ranks_a_document_both_methods_like_first():
    scorer = FusionScorer([BM25Scorer(), TfidfScorer()]).fit(DOCS)
    assert scorer.scores(["login password"])[0].argmax() == 1


def test_search_filters_orders_and_skips_unrelated():
    records = pd.DataFrame({"id": list("abcd"), "project": ["x", "x", "y", "y"]})
    index = SearchIndex(records, DOCS, BM25Scorer())
    hits = index.search("disk error", k=5)
    assert [h["id"] for h in hits] == ["a", "c"]
    assert all(0 < h["similarity"] <= 1 for h in hits)
    assert [h["id"] for h in index.search("disk error", where={"project": "y"})] == ["c"]
    assert index.search("   ") == [] and index.search("zzz qqq") == []


def test_retrieval_metrics():
    result = metrics(pd.Series([[1], [4], [20], [2, 30]]))
    assert result["recall@1"] == pytest.approx(0.25)
    assert result["recall@5"] == pytest.approx((1 + 1 + 0 + 0.5) / 4)
    assert result["mrr@10"] == pytest.approx((1 + 0.25 + 0 + 0.5) / 4)
