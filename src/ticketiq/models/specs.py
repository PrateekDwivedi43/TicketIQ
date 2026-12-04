"""Prediction tasks, their data, their cross-validation scheme and the candidate models."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, TimeSeriesSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ticketiq.data.prepare import read_processed

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    cv_folds: int
    threads: int
    processed_dir: Path
    artifacts_dir: Path
    docs_dir: Path
    gate_task: str
    gate_min_gain: float


def load_train_config(path: Path) -> TrainConfig:
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    for key in ("processed_dir", "artifacts_dir", "docs_dir"):
        raw[key] = path.parent.parent / raw[key]
    return TrainConfig(**raw)


@dataclass(frozen=True)
class Task:
    name: str
    track: str  # "support" or "incident"; the two are never pooled
    label: str
    time_ordered: bool = False


TASKS = {
    task.name: task
    for task in (
        Task("queue", "support", "queue"),
        Task("type", "support", "type"),
        Task("priority", "support", "priority"),
        Task("incident_priority", "incident", "priority", time_ordered=True),
    )
}


def data_file(config: TrainConfig, task: Task) -> Path:
    name = "support.csv" if task.track == "support" else "incidents.csv"
    return config.processed_dir / name


def load_task_data(config: TrainConfig, task: Task, text_column: str = "text") -> pd.DataFrame:
    """Columns: id, text, label, group, split. Time-ordered tasks are sorted by creation date."""
    frame = read_processed(data_file(config, task))
    if task.track == "incident":
        # Cassandra uses a different priority scale; later rows copying training text are cut.
        frame = frame[(frame["priority_scale"] == "jira") & ~frame["repeats_train_text"]]
        frame = frame.sort_values(["created", "ticket_id"])
        groups = np.arange(len(frame))
    else:
        groups = frame["group_id"].to_numpy()
    return pd.DataFrame(
        {
            "id": frame["ticket_id"].to_numpy(),
            "text": frame[text_column].to_numpy(),
            "label": frame[task.label].to_numpy(),
            "group": groups,
            "split": frame["split"].to_numpy(),
        }
    )


def make_folds(
    task: Task, train: pd.DataFrame, folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped stratified folds, or expanding-window folds for time-ordered tasks."""
    if task.time_ordered:
        splits: Iterator = TimeSeriesSplit(n_splits=folds).split(train)
    else:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = splitter.split(train["text"], train["label"], train["group"])
    return list(splits)


TFIDF_DEFAULTS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 100_000,
    "sublinear_tf": True,
    "strip_accents": "unicode",
}
MODEL_NAMES = ("dummy", "naive_bayes", "logistic_regression", "linear_svm")


def build_pipeline(
    model: str, seed: int, tfidf: dict | None = None, params: dict | None = None
) -> Pipeline:
    """Vectorizer and classifier as one object, so serving applies the same transformation."""
    params = dict(params or {})
    if model == "dummy":
        classifier = DummyClassifier(strategy="most_frequent")
    elif model == "naive_bayes":
        classifier = MultinomialNB(**params)
    elif model == "logistic_regression":
        classifier = LogisticRegression(max_iter=2000, random_state=seed, **params)
    elif model == "linear_svm":
        classifier = LinearSVC(random_state=seed, **params)
    else:
        raise ValueError(f"unknown model: {model}")
    vectorizer = TfidfVectorizer(**{**TFIDF_DEFAULTS, **(tfidf or {})})
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])
