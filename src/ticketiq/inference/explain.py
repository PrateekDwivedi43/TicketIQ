"""Explain linear text classifiers.

For a linear model the score of class c is  sum_i x_i * w_ci + b_c, where x_i is the TF-IDF
value of term i. The term x_i * w_ci is therefore exactly how much term i added to that
score. This explains the model, not the ticket: it says nothing about whether the model is right.
"""

from weakref import WeakKeyDictionary

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# get_feature_names_out() rebuilds the whole vocabulary array on every call, which dominated
# request latency, so it is computed once per vectorizer.
_TERMS: WeakKeyDictionary = WeakKeyDictionary()


def _terms(model: Pipeline) -> np.ndarray:
    vectorizer = model.named_steps["tfidf"]
    if vectorizer not in _TERMS:
        _TERMS[vectorizer] = vectorizer.get_feature_names_out()
    return _TERMS[vectorizer]


def class_weights(model: Pipeline) -> tuple[np.ndarray, np.ndarray]:
    """(classes, weights[n_classes, n_terms]) for the classifier inside the pipeline."""
    classifier = model.named_steps["clf"]
    if isinstance(classifier, CalibratedClassifierCV):
        # Average the weights of the per-fold estimators behind the calibrators.
        weights = np.mean(
            [_weights(c.estimator) for c in classifier.calibrated_classifiers_], axis=0
        )
        return classifier.classes_, weights
    return classifier.classes_, _weights(classifier)


def _weights(classifier) -> np.ndarray:
    if isinstance(classifier, MultinomialNB):
        # NB log-probabilities are all negative; centre them to compare classes.
        return classifier.feature_log_prob_ - classifier.feature_log_prob_.mean(axis=0)
    weights = classifier.coef_
    # A binary linear model stores one vector, for the second class.
    return np.vstack([-weights[0], weights[0]]) if weights.shape[0] == 1 else weights


def top_terms_per_class(model: Pipeline, k: int = 10) -> dict[str, list[str]]:
    classes, weights = class_weights(model)
    terms = _terms(model)
    return {
        str(label): [str(terms[i]) for i in np.argsort(weights[row])[::-1][:k]]
        for row, label in enumerate(classes)
    }


def explain_prediction(model: Pipeline, text: str, label: str, k: int = 8) -> list[dict]:
    """The terms in `text` that pushed hardest towards `label`."""
    classes, weights = class_weights(model)
    row = list(classes).index(label)
    vector = model.named_steps["tfidf"].transform([text]).tocsr()
    contributions = vector.data * weights[row][vector.indices]
    terms = _terms(model)
    order = np.argsort(contributions)[::-1][:k]
    return [
        {"term": str(terms[vector.indices[i]]), "contribution": round(float(contributions[i]), 4)}
        for i in order
        if contributions[i] > 0
    ]
