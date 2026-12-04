"""Summarise stored predictions and compare them with each model's training reference."""

from collections import Counter

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ticketiq.database.models import Ticket
from ticketiq.inference.service import ModelService, model_text
from ticketiq.models.specs import TASKS
from ticketiq.monitoring.drift import (
    MIN_SAMPLES,
    length_psi,
    level,
    psi,
    unknown_word_rate,
)


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": round(float(p50), 1), "p95": round(float(p95), 1)}


def _indicator(value: float, samples: int) -> dict:
    if samples < MIN_SAMPLES:
        return {"value": None, "level": f"needs {MIN_SAMPLES} tickets, has {samples}"}
    return {"value": round(value, 4), "level": level(value)}


def monitoring_report(
    db: Session, service: ModelService, window: int = 1000, owner: str | None = None
) -> dict:
    """Indicators over the owner's most recent `window` tickets."""
    tickets = db.scalars(
        select(Ticket)
        .where(Ticket.owner_id == owner)
        .options(selectinload(Ticket.predictions), selectinload(Ticket.feedback))
        .order_by(Ticket.id.desc())
        .limit(window)
    ).all()
    report = {
        "window": window,
        "tickets": len(tickets),
        "latency_ms": _quantiles([t.latency_ms for t in tickets]),
        "words": _quantiles([t.word_count for t in tickets]),
        "tasks": {},
    }
    for task, spec in TASKS.items():
        model, meta = service.models[task]
        own = [t for t in tickets if t.track == spec.track]
        pairs = [(t, p) for t in own for p in t.predictions if p.task == task]
        # Distributions are only comparable for the model version now being served.
        current = [(t, p) for t, p in pairs if p.model_version == meta["version"]]
        labels = Counter(p.label for _, p in current)
        confidences = [p.confidence for _, p in current if p.confidence is not None]
        reference = meta["reference"]

        # Human feedback is the only ground truth available in operation.
        agreed = judged = 0
        for ticket, prediction in pairs:
            human = [f.label for f in ticket.feedback if f.task == task]
            if human:
                judged += 1
                agreed += human[-1] == prediction.label

        entry = {
            "model_version": meta["version"],
            "versions_in_window": dict(Counter(p.model_version for _, p in pairs)),
            "predictions": len(current),
            "predicted_share": {k: round(v / len(current), 4) for k, v in labels.items()},
            "confidence": _quantiles([100 * c for c in confidences]),
            "test_metrics": meta["test"],
            "feedback": {
                "judged": judged,
                "agreement": round(agreed / judged, 4) if judged else None,
            },
        }
        if current:
            texts = [model_text(spec.track, t.subject, t.body) for t, _ in current]
            vectorizer = model.named_steps["tfidf"]
            entry["prediction_drift"] = _indicator(
                psi(reference["predicted_share"], dict(labels)), len(current)
            )
            entry["length_drift"] = _indicator(
                length_psi(reference["words_quantiles"], [len(t.split()) for t in texts]),
                len(current),
            )
            if vectorizer.analyzer == "word":
                entry["unknown_word_rate"] = round(
                    unknown_word_rate(
                        set(vectorizer.vocabulary_), texts, vectorizer.build_analyzer()
                    ),
                    4,
                )
        report["tasks"][task] = entry
    return report
