from pathlib import Path

import pandas as pd
import pytest
from model_data import write_processed

from ticketiq.inference.sentiment import ensure_lexicon, escalation_flags, sentiment
from ticketiq.models import lexicon_eval
from ticketiq.models.registry import load_model
from ticketiq.models.specs import load_train_config
from ticketiq.retrieval import evaluate

ROOT = Path(__file__).parents[2]
LEXICON = ROOT / "data" / "external" / "nltk_data"


@pytest.fixture
def project(tmp_path):
    (tmp_path / "configs").mkdir()
    target = tmp_path / "configs" / "train.toml"
    target.write_text((ROOT / "configs" / "train.toml").read_text("utf-8"), encoding="utf-8")
    config = load_train_config(target)
    write_processed(config.processed_dir)
    return config, str(target)


def test_retrieval_evaluation_builds_report_and_indexes(project):
    config, path = project
    evaluate.main(["--config", path])
    report = (config.docs_dir / "phase4" / "retrieval_report.md").read_text("utf-8")
    assert "precision is unknown" in report and "Chosen on dev" in report
    sheet = config.processed_dir.parent / "annotation" / "duplicate_audit.csv"
    sheet.write_text("someone's work", encoding="utf-8")
    assert evaluate.write_audit_sheet(config) == sheet
    assert sheet.read_text("utf-8") == "someone's work"
    index, _ = load_model(config.artifacts_dir, "search_incident")
    assert index.search("router offline timeout", k=3)
    support, _ = load_model(config.artifacts_dir, "search_support")
    assert "answer" in support.search("invoice refund", k=1)[0]


def test_sentiment_and_rules():
    ensure_lexicon(LEXICON)
    assert sentiment("This is terrible and I am angry", LEXICON)["label"] == "negative"
    assert sentiment("Great, thank you so much!", LEXICON)["label"] == "positive"
    assert sentiment("The server is in rack four", LEXICON)["label"] == "neutral"
    assert escalation_flags("The portal is down after a data breach") == [
        "service down",
        "security",
    ]
    assert escalation_flags("Please send last month's invoice") == []


def test_lexicon_report_scores_only_human_labels(project, monkeypatch):
    config, path = project
    ensure_lexicon(LEXICON)
    monkeypatch.setattr(lexicon_eval, "ensure_lexicon", lambda _: None)
    real = lexicon_eval.sentiment
    monkeypatch.setattr(lexicon_eval, "sentiment", lambda text, _: real(text, LEXICON))

    lexicon_eval.main(["--config", path])
    report = config.docs_dir / "phase4" / "sentiment_report.md"
    assert "Not evaluated" in report.read_text("utf-8")

    sheet = config.processed_dir.parent / "annotation" / "sentiment.csv"
    filled = pd.read_csv(sheet, dtype=str, keep_default_na=False).assign(label="neutral")
    filled.to_csv(sheet, index=False)
    lexicon_eval.main(["--config", path])
    assert "one annotator" in report.read_text("utf-8")
    assert (pd.read_csv(sheet)["label"] == "neutral").all()  # the sheet was not overwritten

    filled.assign(label="angry").to_csv(sheet, index=False)
    with pytest.raises(ValueError, match="unknown labels"):
        lexicon_eval.main(["--config", path])
