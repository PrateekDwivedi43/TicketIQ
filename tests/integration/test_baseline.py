from pathlib import Path

from model_data import write_processed

from ticketiq.models.baseline import main
from ticketiq.models.registry import load_model
from ticketiq.models.specs import load_train_config

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "train.toml"


def test_baseline_run_writes_report_gate_and_artifacts(tmp_path):
    (tmp_path / "configs").mkdir()
    target = tmp_path / "configs" / "train.toml"
    target.write_text(REPO_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    config = load_train_config(target)
    write_processed(config.processed_dir)

    main(["--config", str(target)])

    report = (config.docs_dir / "phase2" / "baseline_report.md").read_text(encoding="utf-8")
    assert "**PASS**" in report and "test split has not been used" in report
    model, metadata = load_model(config.artifacts_dir, "queue")
    assert metadata["stage"] == "baseline"
    assert model.predict(["router offline connection"])[0] == "Network"
