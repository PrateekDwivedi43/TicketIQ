import json

import numpy as np
import pandas as pd
import pytest

from ticketiq.models.evaluate import (
    bootstrap_macro_f1,
    brier_score,
    cross_validate,
    expected_calibration_error,
    scores,
)
from ticketiq.models.registry import load_model, save_model
from ticketiq.models.specs import TASKS, build_pipeline, make_folds


def test_macro_f1_exposes_what_accuracy_hides():
    truth = ["a"] * 9 + ["b"]
    result = scores(truth, ["a"] * 10)
    assert result["accuracy"] == pytest.approx(0.9)
    assert result["macro_f1"] == pytest.approx((18 / 19) / 2)


def test_calibration_measures():
    assert expected_calibration_error([0.75] * 4, [1, 1, 1, 0]) == pytest.approx(0.0)
    assert expected_calibration_error([0.95, 0.95], [0, 0]) == pytest.approx(0.95)
    perfect = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert brier_score(perfect, ["a", "b"], ["a", "b"]) == 0.0
    assert brier_score(perfect, ["a", "b"], ["b", "a"]) == pytest.approx(2.0)


def test_bootstrap_interval_contains_perfect_score():
    truth = ["a", "b"] * 20
    assert bootstrap_macro_f1(truth, truth, np.arange(40), samples=50) == (1.0, 1.0)


def _data(rows: int = 60) -> pd.DataFrame:
    labels = np.array(["billing", "network"])[np.arange(rows) % 2]
    texts = [f"{'invoice refund' if lab == 'billing' else 'router offline'} {i}"
             for i, lab in enumerate(labels)]  # fmt: skip
    return pd.DataFrame({"text": texts, "label": labels, "group": np.arange(rows) // 2 * 2})


@pytest.mark.parametrize("model", ["naive_bayes", "logistic_regression", "linear_svm"])
def test_each_model_learns_a_separable_problem(model):
    data = _data()
    data["group"] = np.arange(len(data))
    folds = make_folds(TASKS["queue"], data, 3, seed=0)
    assert cross_validate(lambda: build_pipeline(model, 0), data, folds)["macro_f1"] == 1.0


def test_time_ordered_folds_never_train_on_the_future():
    folds = make_folds(TASKS["incident_priority"], _data(), 4, seed=0)
    assert all(train.max() < test.min() for train, test in folds)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline("transformer", 0)


def test_registry_round_trip_versioning_and_tamper_check(tmp_path):
    data = _data()
    model = build_pipeline("logistic_regression", 0).fit(data["text"], data["label"])
    metadata = {"stage": "baseline", "settings": {"a": 1}, "data_sha256": "x"}
    version = save_model(tmp_path, "queue", model, metadata)
    assert save_model(tmp_path, "queue", model, metadata) == version
    assert save_model(tmp_path, "type", model, {**metadata, "data_sha256": "y"}) != version

    # Identical data and settings for another task must not share a version id.
    assert save_model(tmp_path, "priority_copy", model, metadata) != version

    loaded, record = load_model(tmp_path, "queue")
    assert list(loaded.predict(["router offline"])) == ["network"]
    assert record["version"] == version and "scikit-learn" in record["libraries"]
    json.dumps(record)

    (tmp_path / "models" / "queue" / version / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        load_model(tmp_path, "queue")
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path, "priority")
