"""Drift indicators.

Population Stability Index: PSI = sum over bins of (current - reference) * ln(current / reference).
The usual reading (a rule of thumb, not a test): below 0.1 stable, 0.1 to 0.25 moderate,
above 0.25 large. Drift means inputs or outputs changed; it does not say accuracy fell.
"""

import numpy as np

MIN_SAMPLES = 100
_FLOOR = 1e-4


def psi(reference: dict | list, current: dict | list) -> float:
    """PSI between two distributions given as {category: share or count} or aligned lists."""
    if isinstance(reference, dict):
        keys = sorted(set(reference) | set(current))
        reference = [reference.get(k, 0) for k in keys]
        current = [current.get(k, 0) for k in keys]
    expected = np.asarray(reference, float)
    actual = np.asarray(current, float)
    expected = np.maximum(expected / expected.sum(), _FLOOR)
    actual = np.maximum(actual / actual.sum(), _FLOOR)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def level(value: float) -> str:
    return "stable" if value < 0.1 else "moderate" if value <= 0.25 else "large"


def length_psi(reference_deciles: list[float], word_counts: list[int]) -> float:
    """Compare current text lengths with the training deciles.

    Repeated deciles are merged, and each bin's expected share is what its merged width implies.
    """
    edges, counts = np.unique(reference_deciles, return_counts=True)
    # Share at or below an edge = the highest decile having that value (deciles are tenths).
    cumulative = np.cumsum(counts) / (len(reference_deciles) + 1)
    expected = np.diff(np.concatenate([[0.0], cumulative, [1.0]]))
    observed = np.bincount(
        np.searchsorted(edges, word_counts, side="left"), minlength=len(edges) + 1
    )
    return psi(expected.tolist(), observed.tolist())


def unknown_word_rate(vocabulary: set[str], texts: list[str], analyzer) -> float:
    """Share of word tokens in `texts` that the model has never seen."""
    total = unknown = 0
    for text in texts:
        words = [token for token in analyzer(text) if " " not in token]
        total += len(words)
        unknown += sum(word not in vocabulary for word in words)
    return unknown / total if total else 0.0
