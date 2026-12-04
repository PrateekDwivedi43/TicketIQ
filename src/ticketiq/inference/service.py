"""Load the trained artifacts once and analyse tickets. No training happens here."""

import time
from pathlib import Path

from ticketiq.data import cleaning
from ticketiq.inference.explain import explain_prediction
from ticketiq.inference.sentiment import escalation_flags, sentiment
from ticketiq.models.registry import load_model
from ticketiq.models.specs import TASKS

TRACKS = ("support", "incident")
# Tasks whose evaluation showed they are not fit for decisions (docs/phase3/decisions.md).
EXPERIMENTAL = {"incident_priority"}
LIMITATION = (
    "Predictions come from simple text models with limited accuracy; support models were "
    "trained on synthetic data. Confidence is not a guarantee of correctness."
)


def model_text(track: str, subject: str, body: str) -> str:
    """Apply the same cleaning that produced the training data."""
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track}")
    clean = cleaning.clean_support_text if track == "support" else cleaning.clean_issue_text
    return cleaning.join_text(clean(subject), clean(body))


class ModelService:
    def __init__(self, artifacts_dir: Path, nltk_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.nltk_dir = nltk_dir
        self.models = {name: load_model(artifacts_dir, name) for name in TASKS}
        self.indexes = {track: load_model(artifacts_dir, f"search_{track}") for track in TRACKS}

    def warm_up(self) -> None:
        """Build the lazy caches at start-up so the first visitor does not wait for them."""
        for track in TRACKS:
            self.analyze(track, "warm up", "The service is not responding.", k=1)

    def describe(self) -> list[dict]:
        return [
            {
                "task": name,
                "track": TASKS[name].track,
                "version": meta["version"],
                "model": meta["settings"]["model"],
                "experimental": name in EXPERIMENTAL,
                "shows_confidence": meta["show_confidence"],
                "test_metrics": meta["test"],
            }
            for name, (_, meta) in self.models.items()
        ]

    def reference(self, task: str) -> dict:
        return self.models[task][1]["reference"]

    def search(
        self, track: str, subject: str, body: str, k: int = 5, project: str | None = None
    ) -> list[dict]:
        index, _ = self.indexes[track]
        query = model_text(track, subject, body)
        where = {"project": project} if project and track == "incident" else None
        return index.search(query, k=k, where=where)

    def predict(self, name: str, text: str, explain: bool = True) -> dict:
        model, meta = self.models[name]
        label = str(model.predict([text])[0])
        confidence = None
        if meta["show_confidence"]:
            confidence = round(float(model.predict_proba([text])[0].max()), 4)
        return {
            "task": name,
            "label": label,
            "confidence": confidence,
            "experimental": name in EXPERIMENTAL,
            "model_version": meta["version"],
            "explanation": explain_prediction(model, text, label) if explain else [],
        }

    def analyze(
        self, track: str, subject: str, body: str, k: int = 5, project: str | None = None
    ) -> dict:
        started = time.perf_counter()
        text = model_text(track, subject, body)
        predictions = [self.predict(n, text) for n, t in TASKS.items() if t.track == track]
        result = {
            "track": track,
            "predictions": predictions,
            # VADER was built for informal English, not Jira logs.
            "sentiment": sentiment(text, self.nltk_dir) if track == "support" else None,
            "escalation_flags": escalation_flags(text),
            "similar": self.search(track, subject, body, k, project),
            "word_count": len(text.split()),
            "limitations": LIMITATION,
        }
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result
