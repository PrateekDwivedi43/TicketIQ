"""The saved evaluation reports, trimmed to what the web app shows.

Error examples are left out on purpose: they contain dataset ticket text.
"""

import json
from pathlib import Path

from ticketiq.inference.service import EXPERIMENTAL
from ticketiq.models.specs import TASKS

_TEST_KEYS = (
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_f1_ci95",
    "majority_macro_f1",
    "per_class",
    "confusion",
    "ece",
)


def _read(artifacts_dir: Path, name: str) -> dict | None:
    path = artifacts_dir / "reports" / f"{name}.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else None


def _tasks(final: dict) -> dict:
    return {
        name: {
            "track": TASKS[name].track,
            "experimental": name in EXPERIMENTAL,
            "model": report["chosen"]["model"],
            "rows": report["rows"],
            "calibration": report["calibration"],
            "shows_confidence": report["show_confidence"],
            "version": report.get("version"),
            "test": {k: report["test"][k] for k in _TEST_KEYS if k in report["test"]},
            "top_terms": report["top_terms"],
        }
        for name, report in final.items()
        if name in TASKS
    }


def _leakage(baseline: dict) -> list[dict]:
    """The same model scored with a random split and with near-duplicates kept together."""
    rows = []
    for model in ("logistic_regression", "linear_svm"):
        random = baseline["checks"].get(f"{model} | text | random")
        grouped = baseline["checks"].get(f"{model} | text | grouped")
        if random and grouped:
            rows.append(
                {"model": model, "random": random["macro_f1"], "grouped": grouped["macro_f1"]}
            )
    return rows


def load_evaluation(artifacts_dir: Path) -> dict:
    """Each section is None when its report has not been produced."""
    final = _read(artifacts_dir, "final")
    retrieval = _read(artifacts_dir, "retrieval")
    baseline = _read(artifacts_dir, "baseline")
    return {
        "tasks": _tasks(final) if final else None,
        "retrieval": (
            {k: retrieval[k] for k in ("chosen", "test", "queries", "pairs", "by_project")}
            if retrieval
            else None
        ),
        "leakage": _leakage(baseline) if baseline else None,
    }
