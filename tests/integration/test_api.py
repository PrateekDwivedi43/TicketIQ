"""API tests on tiny real models.

They run on SQLite. Set TICKETIQ_TEST_DATABASE_URL to also run them against PostgreSQL;
the database must be disposable, because its tables are dropped.
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from model_data import write_processed
from sqlalchemy import text

from ticketiq.api.app import create_app
from ticketiq.core.settings import Settings
from ticketiq.database.engine import make_engine
from ticketiq.database.models import Base
from ticketiq.inference.sentiment import ensure_lexicon
from ticketiq.inference.service import ModelService, model_text
from ticketiq.models import tune
from ticketiq.models.specs import load_train_config
from ticketiq.retrieval import evaluate

ROOT = Path(__file__).parents[2]
LEXICON = ROOT / "data" / "external" / "nltk_data"
POSTGRES = os.getenv("TICKETIQ_TEST_DATABASE_URL")
BACKENDS = ["sqlite", "postgresql"] if POSTGRES else ["sqlite"]


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> ModelService:
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    target = root / "configs" / "train.toml"
    target.write_text((ROOT / "configs" / "train.toml").read_text("utf-8"), encoding="utf-8")
    config = load_train_config(target)
    write_processed(config.processed_dir)
    tune.run(config)
    evaluate.run(config)
    ensure_lexicon(LEXICON)
    return ModelService(config.artifacts_dir, LEXICON)


@pytest.fixture(params=BACKENDS)
def client(request, service, tmp_path):
    url = POSTGRES if request.param == "postgresql" else f"sqlite:///{tmp_path / 't.db'}"
    libpq = os.getenv("TICKETIQ_LIBPQ_DIR")
    engine = make_engine(url, libpq)
    Base.metadata.drop_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    engine.dispose()
    settings = Settings(database_url=url, artifacts_dir=tmp_path, nltk_dir=LEXICON)
    with TestClient(create_app(settings, service)) as test_client:
        yield test_client


TICKET = {"track": "support", "subject": "Router", "body": "The router is down, connection timeout"}


def test_health_and_model_listing(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "models_loaded": True,
        "database": "ok",
    }
    listed = client.get("/models").json()
    assert {m["task"] for m in listed} == {"queue", "type", "priority", "incident_priority"}
    assert [m["experimental"] for m in listed if m["task"] == "incident_priority"] == [True]


def test_analyze_does_not_store(client):
    result = client.post("/analyze", json=TICKET).json()
    labels = {p["task"]: p["label"] for p in result["predictions"]}
    assert labels["queue"] == "Network" and set(labels) == {"queue", "type", "priority"}
    assert result["similar"] and result["sentiment"]["method"] == "VADER lexicon"
    assert result["escalation_flags"] == ["service down"] and result["latency_ms"] > 0
    assert client.get("/tickets").json() == []


def test_ticket_lifecycle_and_stats(client):
    created = client.post("/tickets", json=TICKET)
    assert created.status_code == 201
    ticket_id = created.json()["id"]
    feedback = client.post(
        f"/tickets/{ticket_id}/feedback", json={"task": "queue", "label": "Billing"}
    )
    assert feedback.status_code == 201

    stored = client.get(f"/tickets/{ticket_id}").json()
    # The human label is kept apart from the model's prediction.
    assert [f["label"] for f in stored["feedback"]] == ["Billing"]
    assert {p["task"]: p["label"] for p in stored["predictions"]}["queue"] == "Network"
    assert [t["id"] for t in client.get("/tickets?limit=1").json()] == [ticket_id]
    stats = client.get("/stats").json()
    assert stats["tickets"] == 1 and stats["predictions"]["queue"] == {"Network": 1}


def test_incident_track_is_separate(client):
    ticket = {"track": "incident", "body": "router offline connection", "project": "spark"}
    result = client.post("/analyze", json=ticket).json()
    assert [p["task"] for p in result["predictions"]] == ["incident_priority"]
    assert result["predictions"][0]["experimental"] is True
    assert result["sentiment"] is None
    assert all(hit["ticket_id"].startswith("spark:") for hit in result["similar"])


def test_search(client):
    response = client.post("/search", json={"body": "invoice refund payment", "k": 2})
    assert response.status_code == 200 and len(response.json()) == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"body": "   "},
        {"body": "x" * 20_001},
        {"body": "ok", "track": "sales"},
        {"body": "ok", "surprise": 1},
        {"subject": "no body"},
    ],
)
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/analyze", json=payload).status_code == 422


def test_not_found_and_wrong_task(client):
    assert client.get("/tickets/999").status_code == 404
    ticket_id = client.post("/tickets", json=TICKET).json()["id"]
    wrong = {"task": "incident_priority", "label": "Major"}
    assert client.post(f"/tickets/{ticket_id}/feedback", json=wrong).status_code == 422


def test_evaluation_is_trimmed_from_real_reports(service, tmp_path):
    service.warm_up()
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'e.db'}",
        artifacts_dir=service.artifacts_dir,
        nltk_dir=LEXICON,
    )
    with TestClient(create_app(settings, service)) as local:
        report = local.get("/evaluation").json()
    assert set(report["tasks"]) == {"queue", "type", "priority", "incident_priority"}
    queue = report["tasks"]["queue"]
    assert 0 <= queue["test"]["macro_f1"] <= 1 and queue["top_terms"]
    assert len(queue["test"]["confusion"]["matrix"]) == len(queue["test"]["confusion"]["labels"])
    # Error examples carry dataset ticket text and stay out of the response.
    assert "errors" not in queue["test"]
    assert report["retrieval"]["chosen"] in report["retrieval"]["test"]


def test_missing_models_degrade_cleanly(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'd.db'}", artifacts_dir=tmp_path, nltk_dir=LEXICON
    )
    with TestClient(create_app(settings)) as bare:
        assert bare.get("/health").json()["status"] == "degraded"
        assert bare.post("/analyze", json=TICKET).status_code == 503


def test_model_text_uses_training_cleaning():
    assert model_text("support", "", "mail a@b.co") == "mail <email>"
    assert model_text("incident", "T", "see SPARK-1") == "T\nsee <issue_key>"
    with pytest.raises(ValueError, match="unknown track"):
        model_text("sales", "", "x")
