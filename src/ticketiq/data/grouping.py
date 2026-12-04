"""Group near-duplicate texts so that a group never crosses a data split."""

from collections.abc import Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer


def similar_pairs(
    texts: Sequence[str], min_similarity: float, batch_size: int = 500
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs (i < j) with TF-IDF cosine similarity >= `min_similarity`.

    TF-IDF rows are L2-normalised, so the dot product X @ X.T is the cosine similarity.
    The product is computed in row batches and stays sparse, which bounds memory.

    The vectorizer is fitted on all rows. That is not label or model leakage: it is only
    used to decide which rows must stay together.
    """
    matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    transposed = matrix.T.tocsc()
    rows, cols, values = [], [], []
    for start in range(0, matrix.shape[0], batch_size):
        product = (matrix[start : start + batch_size] @ transposed).tocoo()
        i = product.row + start
        keep = (product.data >= min_similarity - 1e-9) & (i < product.col)
        rows.append(i[keep])
        cols.append(product.col[keep])
        values.append(product.data[keep])
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(values)


def group_ids(
    size: int, pairs: tuple[np.ndarray, np.ndarray, np.ndarray], threshold: float
) -> np.ndarray:
    """Connected components of the 'similarity >= threshold' graph.

    Components are transitive: if A~B and B~C then A, B and C share a group even when
    A and C are less similar. That errs on the side of less leakage.
    """
    rows, cols, values = pairs
    keep = values >= threshold - 1e-9
    graph = coo_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(size, size))
    return connected_components(graph, directed=False)[1]
