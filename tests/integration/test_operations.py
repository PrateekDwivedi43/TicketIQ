"""Monitoring, drift, retraining and experiment tracking on tiny real models."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from model_data import write_processed

from ticketiq.api.app import create_app
from ticketiq.core.settings import Settings
from ticketiq.data.prepare import read_processed, save
from ticketiq.inference.sentiment import ensure_lexicon
from ticketiq.inference.service import ModelService
from ticketiq.models import retrain, tune
from ticketiq.models.registry import load_model
from ticketiq.models.specs import load_train_config
from ticketiq.monitoring.drift import length_psi, level, psi, unknown_word_rate
from ticketiq.retrieval import evaluate

ROOT = Path(__file__).parents[2]
LEXICON = ROOT / "data" / "external" / "nltk_data"


def test_psi_and_levels():
    same = {"a": 0.5, "b": 0.5}
    assert psi(same, {"a": 50, "b": 50}) == pytest.approx(0.0)
    assert level(psi(same, {"a": 100})) == "large"
    assert [level(v) for v in (0.05, 0.2, 0.3)] == ["stable", "moderate", "large"]


def test_length_psi_uses_training_deciles_even_when_repeated():
    rng = np.random.default_rng(0)
    training = rng.integers(1, 200, 20_000)
    deciles = np.quantile(training, [i / 10 for i in range(1, 10)]).tolist()
    assert length_psi(deciles, rng.integers(1, 200, 5000).tolist()) < 0.02
    assert length_psi(deciles, [1000] * 100) > 0.25
    assert length_psi([5.0] * 9, [5] * 90 + [6] * 10) < 0.02


def test_unknown_word_rate():
    assert unknown_word_rate({"a1"}, ["a1 b1"], str.split) == pytest.approx(0.5)
    assert unknown_word_rate(set(), [], str.split) == 0.0


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("ops")
    (root / "configs").mkdir()
    target = root / "configs" / "train.toml"
    target.write_text((ROOT / "configs" / "train.toml").read_text("utf-8"), encoding="utf-8")
    config = load_train_config(target)
    write_processed(config.processed_dir)
    tune.run(config)
    evaluate.run(config)
    ensure_lexicon(LEXICON)
    return config


def test_monitoring_endpoint_reports_drift_and_feedback(project, tmp_path):
    service = ModelService(project.artifacts_dir, LEXICON)
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'm.db'}", artifacts_dir=tmp_path, nltk_dir=LEXICON
    )
    with TestClient(create_app(settings, service)) as client:
        empty = client.get("/monitoring").json()
        assert empty["tickets"] == 0 and empty["tasks"]["queue"]["predictions"] == 0
        # Only one topic and much longer unfamiliar text: both drift indicators should react.
        body = "router offline " + " ".join(f"novel{i}" for i in range(60))
        for _ in range(100):
            client.post("/tickets", json={"body": body})
        client.post("/tickets/1/feedback", json={"task": "queue", "label": "Billing"})
        queue = client.get("/monitoring").json()["tasks"]["queue"]
        assert queue["prediction_drift"]["level"] == "large"
        assert queue["length_drift"]["level"] == "large"
        assert queue["unknown_word_rate"] > 0.8
        assert queue["feedback"] == {"judged": 1, "agreement": 0.0}
        few = client.get("/monitoring?window=5").json()["tasks"]["queue"]
        assert few["prediction_drift"]["value"] is None


def test_retraining_promotes_only_on_new_data_and_not_worse(project):
    assert retrain.retrain(project, "queue")["action"] == "skipped"
    _, before = load_model(project.artifacts_dir, "queue")
    path = project.processed_dir / "support.csv"
    original = read_processed(path)

    broken = original.copy()
    train = broken["split"] == "train"
    broken.loc[train, "queue"] = np.random.default_rng(1).permutation(broken.loc[train, "queue"])
    save(broken, path)
    assert retrain.retrain(project, "queue")["action"] == "rejected"
    assert load_model(project.artifacts_dir, "queue")[1]["version"] == before["version"]

    save(original.iloc[1:], path)
    assert retrain.retrain(project, "queue", dry_run=True)["action"] == "would promote"
    promoted = retrain.retrain(project, "queue")
    after = load_model(project.artifacts_dir, "queue")[1]
    assert promoted["action"] == "promoted" and after["version"] == promoted["version"]
    assert after["previous_version"] == before["version"]
    assert after["test"]["macro_f1"] is None  # old test scores are not carried over
    save(original, path)


def test_mlflow_logging_is_idempotent(project):
    mlflow = pytest.importorskip("mlflow")
    from ticketiq import tracking

    # Re-run tuning so the registry matches the report again after the retraining test.
    tune.run(project)
    assert tracking.log_final(project) == 4
    assert tracking.log_final(project) == 0
    runs = mlflow.search_runs(experiment_names=["ticketiq-queue"])
    assert runs["metrics.test_macro_f1"].notna().sum() == 1
    assert runs["metrics.cv_macro_f1"].notna().sum() > 10
