"""Retrain with the current settings and promote only if validation does not get worse.

    python -m ticketiq.models.retrain [--task queue] [--dry-run]

No hyperparameter search here (use `ticketiq.models.tune` for that). The test split is not
read. Human feedback is not added to training automatically: labels typed into the app need
review first.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ticketiq.core.logging import configure_logging
from ticketiq.data.download import sha256_of
from ticketiq.models.evaluate import scores
from ticketiq.models.registry import load_model, save_model
from ticketiq.models.specs import (
    TASKS,
    TrainConfig,
    build_pipeline,
    data_file,
    load_task_data,
    load_train_config,
    make_folds,
)
from ticketiq.models.tune import with_calibration

logger = logging.getLogger(__name__)
TOLERANCE = 0.01


def retrain(config: TrainConfig, name: str, dry_run: bool = False) -> dict:
    """Compare a freshly trained candidate with the current model on today's validation data.

    If the data changed since the current model was trained, the current model may have seen
    some of these validation rows, which favours keeping it. That errs on the safe side.
    """
    task = TASKS[name]
    current, metadata = load_model(config.artifacts_dir, name)
    settings = metadata["settings"]
    data_hash = sha256_of(data_file(config, task))
    if data_hash == metadata["data_sha256"]:
        return {"task": name, "action": "skipped", "reason": "training data unchanged"}

    data = load_task_data(config, task, settings["text_column"])
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    folds = make_folds(task, train, config.cv_folds, config.seed)
    method = None if settings["calibration"] == "none" else settings["calibration"]
    pipeline = build_pipeline(settings["model"], settings["seed"], settings["tfidf"],
                              settings["params"])  # fmt: skip
    candidate = with_calibration(pipeline, method, folds).fit(train["text"], train["label"])

    new = scores(val["label"], candidate.predict(val["text"]))["macro_f1"]
    old = scores(val["label"], current.predict(val["text"]))["macro_f1"]
    result = {"task": name, "candidate_macro_f1": round(new, 4), "current_macro_f1": round(old, 4)}
    if new < old - TOLERANCE:
        return {**result, "action": "rejected"}
    if dry_run:
        return {**result, "action": "would promote"}

    words = train["text"].str.split().str.len()
    predicted = candidate.predict(val["text"])
    labels, counts = np.unique(predicted, return_counts=True)
    version = save_model(
        config.artifacts_dir,
        name,
        candidate,
        {
            **{k: metadata[k] for k in ("stage", "settings", "track", "show_confidence")},
            "data_sha256": data_hash,
            # Test metrics belong to the previous model and must not be claimed for this one.
            "test": {"macro_f1": None, "note": "not tested; see validation_macro_f1"},
            "validation_macro_f1": new,
            "previous_version": metadata["version"],
            "reference": {
                "label_share": train["label"].value_counts(normalize=True).to_dict(),
                "predicted_share": {
                    str(k): float(v / len(predicted)) for k, v in zip(labels, counts, strict=True)
                },
                "words_quantiles": words.quantile([0.1 * i for i in range(1, 10)]).tolist(),
            },
        },
    )
    return {**result, "action": "promoted", "version": version}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.toml"))
    parser.add_argument("--task", choices=list(TASKS), action="append")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    config = load_train_config(args.config)
    with threadpool_limits(config.threads):
        for name in args.task or TASKS:
            print(json.dumps(retrain(config, name, args.dry_run)))


if __name__ == "__main__":
    main()
