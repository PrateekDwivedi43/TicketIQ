"""Phase 3: tune, select, calibrate, analyse errors, then score the test split once.

    python -m ticketiq.models.tune

Order of decisions (the test split plays no part in any of them):
1. classifier and hyperparameters  - cross-validation on train
2. text features                   - cross-validation on train
3. probability calibration         - validation split
"""

import argparse
import json
import logging
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from ticketiq.core.logging import configure_logging
from ticketiq.data.download import sha256_of
from ticketiq.data.report import table
from ticketiq.inference.explain import top_terms_per_class
from ticketiq.models.evaluate import (
    bootstrap_macro_f1,
    brier_score,
    confusion,
    cross_validate,
    expected_calibration_error,
    per_class,
    scores,
)
from ticketiq.models.registry import save_model
from ticketiq.models.specs import (
    TASKS,
    Task,
    TrainConfig,
    build_pipeline,
    data_file,
    load_task_data,
    load_train_config,
    make_folds,
)

logger = logging.getLogger(__name__)

CLASSIFIER_GRID = (
    [("naive_bayes", {"alpha": a}) for a in (0.01, 0.1, 0.3, 1.0)]
    + [
        ("logistic_regression", {"C": c, "class_weight": w})
        for c in (0.3, 1.0, 3.0, 10.0)
        for w in (None, "balanced")
    ]
    + [
        ("linear_svm", {"C": c, "class_weight": w})
        for c in (0.03, 0.1, 0.3, 1.0)
        for w in (None, "balanced")
    ]
)
FEATURE_GRID = [{"ngram_range": (1, 1)}, {"min_df": 1}, {"min_df": 5}]
# Character n-grams are far slower on long incident texts, so only support tasks try them.
CHAR_FEATURES = {"analyzer": "char_wb", "ngram_range": (3, 5)}
_FAMILY_RANK = {"naive_bayes": 0, "logistic_regression": 1, "linear_svm": 2}
MAX_F1_LOSS_FOR_CALIBRATION = 0.02
ECE_TARGET = 0.05


def _complexity(candidate: dict) -> tuple[int, int]:
    return (
        int(candidate["tfidf"].get("analyzer") == "char_wb"),
        _FAMILY_RANK[candidate["model"]],
    )


def select(candidates: list[dict]) -> dict:
    """Simplest candidate within one fold standard deviation of the best CV macro F1."""
    best = max(candidates, key=lambda c: c["macro_f1"])
    close = [c for c in candidates if c["macro_f1"] >= best["macro_f1"] - best["macro_f1_std"]]
    return min(close, key=lambda c: (_complexity(c), -c["macro_f1"]))


def search(config: TrainConfig, task: Task, train: pd.DataFrame, folds: list) -> list[dict]:
    def run_one(model: str, params: dict, tfidf: dict) -> dict:
        build = partial(build_pipeline, model, config.seed, tfidf=tfidf, params=params)
        result = cross_validate(build, train, folds)
        keep = ("macro_f1", "macro_f1_std", "accuracy", "fit_seconds")
        return {"model": model, "params": params, "tfidf": tfidf, **{k: result[k] for k in keep}}

    candidates = [run_one(model, params, {}) for model, params in CLASSIFIER_GRID]
    chosen = select(candidates)
    features = list(FEATURE_GRID)
    if task.track == "support":
        features.append(CHAR_FEATURES)
    candidates += [run_one(chosen["model"], chosen["params"], tfidf) for tfidf in features]
    return candidates


def with_calibration(pipeline: Pipeline, method: str | None, folds: list) -> Pipeline:
    """Wrap only the classifier, so the vocabulary and explanations stay shared."""
    if method is None:
        return pipeline
    classifier = pipeline.named_steps["clf"]
    calibrated = CalibratedClassifierCV(classifier, method=method, cv=folds)
    return Pipeline([("tfidf", pipeline.named_steps["tfidf"]), ("clf", calibrated)])


def probability_quality(model: Pipeline, texts, labels) -> dict:
    probabilities = model.predict_proba(texts)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    return {
        "ece": expected_calibration_error(probabilities.max(axis=1), predicted == labels),
        "brier": brier_score(probabilities, model.classes_, labels),
    }


def choose_calibration(options: dict[str, dict]) -> str:
    """Lowest validation ECE among options that do not cost much macro F1.

    Calibration pulls predictions back towards class frequencies, which can undo the
    minority-class recall that `class_weight="balanced"` bought.
    """
    reference = options["none"]["macro_f1"]
    eligible = {
        name: option
        for name, option in options.items()
        if "ece" in option and option["macro_f1"] >= reference - MAX_F1_LOSS_FOR_CALIBRATION
    }
    if not eligible:
        return "none"
    return min(eligible, key=lambda name: eligible[name]["ece"])


def reliability(confidence: np.ndarray, correct: np.ndarray) -> dict:
    bins = pd.cut(confidence, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
    grouped = pd.DataFrame({"bin": bins, "confidence": confidence, "correct": correct})
    summary = grouped.groupby("bin", observed=True).agg(
        tickets=("correct", "size"), mean_confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
    )  # fmt: skip
    return {str(k): v for k, v in summary.round(3).to_dict(orient="index").items()}


def error_analysis(data: pd.DataFrame, predicted: np.ndarray) -> dict:
    truth = data["label"].to_numpy()
    wrong = truth != predicted
    words = data["text"].str.split().str.len()
    quartile = pd.qcut(words, 4, duplicates="drop").astype(str)
    pairs = pd.Series(list(zip(truth[wrong], predicted[wrong], strict=True))).value_counts().head(5)
    return {
        "top_confusions": [
            {"true": str(t), "predicted": str(p), "count": int(n)} for (t, p), n in pairs.items()
        ],
        "error_rate_by_words": {
            str(k): round(float(v), 3)
            for k, v in pd.Series(wrong).groupby(quartile.to_numpy()).mean().items()
        },
    }


def tune_task(config: TrainConfig, task: Task) -> dict:
    started = time.perf_counter()
    data = load_task_data(config, task)
    train, val, test = (data[data["split"] == s] for s in ("train", "val", "test"))
    folds = make_folds(task, train, config.cv_folds, config.seed)
    candidates = search(config, task, train, folds)
    chosen = select(candidates)
    logger.info("selected", extra={"fields": {"task": task.name, **chosen}})

    def build(method: str | None) -> Pipeline:
        pipeline = build_pipeline(chosen["model"], config.seed, chosen["tfidf"], chosen["params"])
        return with_calibration(pipeline, method, folds).fit(train["text"], train["label"])

    options, fitted = {}, {}
    for name, method in (("none", None), ("sigmoid", "sigmoid"), ("isotonic", "isotonic")):
        fitted[name] = build(method)
        entry = {"macro_f1": scores(val["label"], fitted[name].predict(val["text"]))["macro_f1"]}
        if hasattr(fitted[name], "predict_proba"):
            entry |= probability_quality(fitted[name], val["text"], val["label"].to_numpy())
        options[name] = entry
    calibration = choose_calibration(options)
    model = fitted[calibration]

    # The single use of the test split.
    truth = test["label"].to_numpy().astype(str)
    predicted = model.predict(test["text"]).astype(str)
    majority = train["label"].mode()[0]
    result = {
        **scores(truth, predicted),
        "macro_f1_ci95": bootstrap_macro_f1(truth, predicted, test["group"], seed=config.seed),
        "majority_macro_f1": scores(truth, np.full(len(truth), majority))["macro_f1"],
        "per_class": per_class(truth, predicted),
        "confusion": confusion(truth, predicted),
        "errors": error_analysis(test, predicted),
    }
    show_confidence = False
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(test["text"])
        result |= probability_quality(model, test["text"], truth)
        result["reliability"] = reliability(probabilities.max(axis=1), predicted == truth)
        # Whether to show probabilities is decided on validation, not on test.
        show_confidence = options[calibration]["ece"] <= ECE_TARGET

    words = train["text"].str.split().str.len()
    metadata = {
        "stage": "final",
        "settings": {
            "model": chosen["model"],
            "params": chosen["params"],
            "tfidf": chosen["tfidf"],
            "calibration": calibration,
            "text_column": "text",
            "seed": config.seed,
        },  # fmt: skip
        "data_sha256": sha256_of(data_file(config, task)),
        "track": task.track,
        "show_confidence": show_confidence,
        "test": {k: result[k] for k in ("accuracy", "macro_f1", "weighted_f1", "macro_f1_ci95")},
        # Reference distributions for drift monitoring.
        "reference": {
            "label_share": train["label"].value_counts(normalize=True).to_dict(),
            "predicted_share": pd.Series(model.predict(val["text"]))
            .value_counts(normalize=True)
            .to_dict(),
            "words_quantiles": words.quantile([0.1 * i for i in range(1, 10)]).tolist(),
        },
    }
    version = save_model(config.artifacts_dir, task.name, model, metadata)
    return {
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "candidates": candidates,
        "chosen": chosen,
        "calibration_options": options,
        "calibration": calibration,
        "show_confidence": show_confidence,
        "test": result,
        "top_terms": top_terms_per_class(model),
        "version": version,
        "seconds": round(time.perf_counter() - started),
    }


def _describe(candidate: dict) -> str:
    return f"{candidate['model']} {candidate['params']} {candidate['tfidf'] or ''}".strip()


def _by_length(errors: dict) -> dict:
    """Order the "(low, high]" bin names numerically rather than alphabetically."""
    rates = errors["error_rate_by_words"]
    return {k: rates[k] for k in sorted(rates, key=lambda k: float(k[1:].split(",")[0]))}


def render(summary: dict) -> str:
    parts = [
        "# Phase 3 model report",
        "Generated by `python -m ticketiq.models.tune`. Selection used cross-validation on "
        "train and calibration used validation. Test numbers were computed after all choices.",
    ]
    overview = {
        name: {
            "model": task["chosen"]["model"],
            "calibration": task["calibration"],
            "test_macro_f1": f"{task['test']['macro_f1']:.3f}",
            "ci95": "{:.3f}-{:.3f}".format(*task["test"]["macro_f1_ci95"]),
            "majority": f"{task['test']['majority_macro_f1']:.3f}",
            "accuracy": f"{task['test']['accuracy']:.3f}",
            "ece": f"{task['test']['ece']:.3f}" if "ece" in task["test"] else "n/a",
            "show_confidence": task["show_confidence"],
        }
        for name, task in summary.items()
    }
    parts += ["## Summary (test split)", table(pd.DataFrame(overview).T, "task")]
    parts.append(f"Total tuning time: {sum(t['seconds'] for t in summary.values()) / 60:.0f} min.")
    for name, task in summary.items():
        top = sorted(task["candidates"], key=lambda c: -c["macro_f1"])[:6]
        candidates = pd.DataFrame(
            [
                {"cv_macro_f1": f"{c['macro_f1']:.3f}", "std": f"{c['macro_f1_std']:.3f}"}
                for c in top
            ],
            index=[_describe(c) for c in top],
        )
        options = pd.DataFrame(task["calibration_options"]).T.round(3).fillna("n/a")
        classes = pd.DataFrame(task["test"]["per_class"]).T.round(3)
        classes["support"] = classes["support"].astype(int)
        matrix = task["test"]["confusion"]
        parts += [
            f"## `{name}`",
            f"Artifact `{task['version']}`. Rows: {task['rows']}.",
            f"Selected: `{_describe(task['chosen'])}` (simplest within one fold std of the best).",
            table(candidates, "top candidates"),
            f"Calibration on validation, chosen **{task['calibration']}**:",
            table(options, "method"),
            "Test, per class:",
            table(classes, "class"),
            "Test confusion matrix (rows true):",
            table(
                pd.DataFrame(
                    matrix["matrix"],
                    index=matrix["labels"],
                    columns=[label[:12] for label in matrix["labels"]],
                ),
                "true",
            ),  # fmt: skip
            "Error rate by text length in words:",
            table(
                pd.Series(_by_length(task["test"]["errors"]), name="error_rate").to_frame(),
                "words",
            ),  # fmt: skip
        ]
        if "reliability" in task["test"]:
            parts += [
                "Test reliability (confidence against accuracy):",
                table(pd.DataFrame(task["test"]["reliability"]).T, "confidence"),
            ]
        parts += [
            "Highest-weighted terms per class:",
            "\n".join(f"- **{k}**: {', '.join(v)}" for k, v in task["top_terms"].items()),
        ]
    return "\n\n".join(parts) + "\n"


def run(config: TrainConfig) -> dict:
    with threadpool_limits(config.threads):
        summary = {name: tune_task(config, task) for name, task in TASKS.items()}
    reports = config.artifacts_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "final.json").write_text(json.dumps(summary, indent=2, default=str), "utf-8")
    document = config.docs_dir / "phase3" / "model_report.md"
    document.parent.mkdir(parents=True, exist_ok=True)
    document.write_text(render(summary), encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.toml"))
    args = parser.parse_args(argv)
    configure_logging()
    run(load_train_config(args.config))


if __name__ == "__main__":
    main()
