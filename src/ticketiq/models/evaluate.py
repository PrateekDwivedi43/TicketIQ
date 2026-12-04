"""Metrics, cross-validation, confidence intervals and calibration measures."""

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def scores(truth, predicted) -> dict[str, float]:
    """Macro averages weigh every class equally; weighted averages follow class frequency."""
    macro = precision_recall_fscore_support(truth, predicted, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(f1_score(truth, predicted, average="weighted", zero_division=0)),
    }


def per_class(truth, predicted) -> dict:
    labels = sorted(set(truth))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0
    )
    return {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }


def confusion(truth, predicted) -> dict:
    labels = sorted(set(truth))
    return {"labels": labels, "matrix": confusion_matrix(truth, predicted, labels=labels).tolist()}


def cross_validate(build: Callable, data: pd.DataFrame, folds: list) -> dict:
    """Fit a fresh pipeline per fold, so the vocabulary never sees the held-out fold."""
    texts, labels = data["text"].to_numpy(), data["label"].to_numpy()
    fold_scores, predictions = [], np.empty(len(data), dtype=object)
    held_out = np.zeros(len(data), dtype=bool)
    started = time.perf_counter()
    for train_index, test_index in folds:
        model = build().fit(texts[train_index], labels[train_index])
        predicted = model.predict(texts[test_index])
        fold_scores.append(scores(labels[test_index], predicted))
        predictions[test_index] = predicted
        held_out[test_index] = True
    mean = {key: float(np.mean([f[key] for f in fold_scores])) for key in fold_scores[0]}
    truth, predicted = labels[held_out].astype(str), predictions[held_out].astype(str)
    return {
        **mean,
        "macro_f1_std": float(np.std([f["macro_f1"] for f in fold_scores], ddof=1)),
        "fit_seconds": round(time.perf_counter() - started, 1),
        "per_class": per_class(truth, predicted),
        "confusion": confusion(truth, predicted),
    }


def bootstrap_macro_f1(
    truth, predicted, groups, samples: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval by resampling whole groups, because tickets in a group are not independent."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    members = list(pd.Series(np.arange(len(truth))).groupby(np.asarray(groups)).indices.values())
    labels = sorted(set(truth))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        chosen = rng.integers(0, len(members), len(members))
        index = np.concatenate([members[i] for i in chosen])
        values.append(
            f1_score(
                truth[index], predicted[index], labels=labels, average="macro", zero_division=0
            )  # fmt: skip
        )
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def expected_calibration_error(confidence, correct, bins: int = 10) -> float:
    """Average gap between confidence and accuracy over equal-width confidence bins."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            error += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return float(error)


def brier_score(probabilities: np.ndarray, classes, truth) -> float:
    """Multiclass Brier score: mean squared distance to the one-hot truth (lower is better)."""
    one_hot = (np.asarray(truth)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(((probabilities - one_hot) ** 2).sum(axis=1).mean())
