from pathlib import Path

from model_data import write_processed

from ticketiq.inference.explain import explain_prediction, top_terms_per_class
from ticketiq.models.registry import load_model
from ticketiq.models.specs import load_train_config
from ticketiq.models.tune import choose_calibration, main, select

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "train.toml"


def _candidate(model: str, f1: float, tfidf: dict | None = None) -> dict:
    return {"model": model, "macro_f1": f1, "macro_f1_std": 0.02, "tfidf": tfidf or {}}


def test_selection_prefers_the_simpler_model_within_noise():
    close = [_candidate("linear_svm", 0.80), _candidate("logistic_regression", 0.79)]
    assert select(close)["model"] == "logistic_regression"
    clear = [_candidate("linear_svm", 0.80), _candidate("logistic_regression", 0.70)]
    assert select(clear)["model"] == "linear_svm"


def test_calibration_must_not_give_away_macro_f1():
    options = {
        "none": {"macro_f1": 0.50, "ece": 0.20},
        "sigmoid": {"macro_f1": 0.40, "ece": 0.01},
        "isotonic": {"macro_f1": 0.49, "ece": 0.04},
    }
    assert choose_calibration(options) == "isotonic"
    assert choose_calibration({"none": {"macro_f1": 0.5}, "sigmoid": options["sigmoid"]}) == "none"


def test_tuning_end_to_end_and_explanations(tmp_path):
    (tmp_path / "configs").mkdir()
    target = tmp_path / "configs" / "train.toml"
    target.write_text(REPO_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    config = load_train_config(target)
    write_processed(config.processed_dir)

    main(["--config", str(target)])

    report = (config.docs_dir / "phase3" / "model_report.md").read_text(encoding="utf-8")
    assert "## Summary (test split)" in report and "`incident_priority`" in report
    model, metadata = load_model(config.artifacts_dir, "queue")
    assert metadata["stage"] == "final" and "reference" in metadata
    network_terms = " ".join(top_terms_per_class(model)["Network"])
    assert any(word in network_terms for word in ("router", "offline", "connection", "timeout"))
    terms = explain_prediction(model, "router offline today", "Network")
    assert terms and all(t["contribution"] > 0 for t in terms)
    assert {"router", "offline", "router offline"} & {t["term"] for t in terms}
