"""Record training results in a local MLflow store (SQLite).

python -m ticketiq.tracking            # log the reports of the last training run
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import json
import logging
from pathlib import Path

import mlflow

from ticketiq.core.logging import configure_logging
from ticketiq.models.specs import TrainConfig, load_train_config

logger = logging.getLogger(__name__)
_SCALARS = ("accuracy", "macro_f1", "weighted_f1", "ece", "brier")


def _client(config: TrainConfig) -> None:
    root = config.artifacts_dir.parent
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")


def _experiment(config: TrainConfig, name: str) -> None:
    if mlflow.get_experiment_by_name(name) is None:
        artifacts = (config.artifacts_dir.parent / "mlruns" / name).resolve().as_uri()
        mlflow.create_experiment(name, artifact_location=artifacts)
    mlflow.set_experiment(name)


def _logged(version: str) -> bool:
    """Avoid recording the same model version twice."""
    found = mlflow.search_runs(filter_string=f"tags.model_version = '{version}'")
    return len(found) > 0


def log_final(config: TrainConfig) -> int:
    """One run per task, with every cross-validated candidate as a nested run."""
    report = config.artifacts_dir / "reports" / "final.json"
    summary = json.loads(report.read_text("utf-8"))
    _client(config)
    logged = 0
    for task, result in summary.items():
        _experiment(config, f"ticketiq-{task}")
        if _logged(result["version"]):
            continue
        folder = config.artifacts_dir / "models" / task / result["version"]
        metadata = json.loads((folder / "metadata.json").read_text("utf-8"))
        with mlflow.start_run(run_name=f"final-{result['version']}"):
            mlflow.set_tags(
                {
                    "model_version": result["version"],
                    "data_sha256": metadata["data_sha256"],
                    "show_confidence": str(result["show_confidence"]),
                }
            )
            mlflow.log_params({k: json.dumps(v) for k, v in metadata["settings"].items()})
            mlflow.log_metrics(
                {f"test_{k}": result["test"][k] for k in _SCALARS if k in result["test"]}
            )
            mlflow.log_artifacts(str(folder), artifact_path="model")
            for number, candidate in enumerate(result["candidates"]):
                with mlflow.start_run(run_name=f"cv-{number:02d}", nested=True):
                    mlflow.log_params(
                        {
                            "model": candidate["model"],
                            "params": json.dumps(candidate["params"]),
                            "tfidf": json.dumps(candidate["tfidf"]),
                        }
                    )
                    mlflow.log_metrics(
                        {f"cv_{k}": candidate[k] for k in ("macro_f1", "macro_f1_std", "accuracy")}
                    )
        logged += 1
    return logged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.toml"))
    args = parser.parse_args(argv)
    configure_logging()
    count = log_final(load_train_config(args.config))
    logger.info("logged to MLflow", extra={"fields": {"new_runs": count}})


if __name__ == "__main__":
    main()
