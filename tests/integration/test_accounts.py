"""One signed-in user must never see or change another's data."""

import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from test_api import service  # noqa: F401  (fixture: tiny real models)

from ticketiq.api.app import create_app
from ticketiq.api.auth import InvalidToken, User
from ticketiq.core.settings import Settings
from ticketiq.database.engine import make_engine
from ticketiq.database.models import Base

POSTGRES = os.getenv("TICKETIQ_TEST_DATABASE_URL")
BACKENDS = ["sqlite", "postgresql"] if POSTGRES else ["sqlite"]
TICKET = {"track": "support", "subject": "Router", "body": "The router is down, connection timeout"}
ALICE = {"Authorization": "Bearer alice"}
BOB = {"Authorization": "Bearer bob"}
PRIVATE = [
    ("GET", "/me"),
    ("GET", "/tickets"),
    ("GET", "/tickets/1"),
    ("DELETE", "/tickets/1"),
    ("DELETE", "/tickets"),
    ("GET", "/stats"),
    ("GET", "/monitoring"),
]


class Verifier:
    """Token checking is tested on its own; here the token simply names the user."""

    def verify(self, token: str) -> User:
        if token not in {"alice", "bob"}:
            raise InvalidToken("unknown")
        return User(id=f"id-{token}")


@pytest.fixture(params=BACKENDS)
def make_client(request, service, tmp_path):  # noqa: F811
    url = POSTGRES if request.param == "postgresql" else f"sqlite:///{tmp_path / 'a.db'}"
    libpq = os.getenv("TICKETIQ_LIBPQ_DIR")
    engine = make_engine(url, libpq)
    Base.metadata.drop_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    engine.dispose()
    clients = []

    def make(**options) -> TestClient:
        settings = Settings(
            database_url=url,
            artifacts_dir=service.artifacts_dir,
            nltk_dir=service.nltk_dir,
            libpq_dir=libpq,
            supabase_url="https://ref.supabase.co",
            supabase_key="sb_publishable_test",
            **options,
        )
        client = TestClient(create_app(settings, service, Verifier()))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def save(client, who) -> int:
    response = client.post("/tickets", json=TICKET, headers=who)
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.mark.parametrize("demo", [False, True], ids=["local", "public"])
def test_private_endpoints_need_a_valid_token(make_client, demo):
    client = make_client(public_demo=demo)
    save(client, ALICE)
    for method, path in PRIVATE:
        assert client.request(method, path).status_code == 401, path
        wrong = {"Authorization": "Bearer mallory"}
        assert client.request(method, path, headers=wrong).status_code == 401, path
    assert client.post("/tickets", json=TICKET).status_code == 401
    feedback = {"task": "queue", "label": "Billing"}
    assert client.post("/tickets/1/feedback", json=feedback).status_code == 401
    # Nothing was changed by the refused requests, and analysis still needs no account.
    assert len(client.get("/tickets", headers=ALICE).json()) == 1
    assert client.post("/analyze", json=TICKET).status_code == 200


def test_users_cannot_reach_each_other(make_client):
    client = make_client(public_demo=True)
    mine = save(client, ALICE)
    feedback = {"task": "queue", "label": "Billing"}

    assert client.get("/tickets", headers=BOB).json() == []
    assert client.get(f"/tickets/{mine}", headers=BOB).status_code == 404
    assert client.post(f"/tickets/{mine}/feedback", json=feedback, headers=BOB).status_code == 404
    assert client.delete(f"/tickets/{mine}", headers=BOB).status_code == 404
    assert client.delete("/tickets", headers=BOB).json() == {"deleted": 0}
    assert client.get("/stats", headers=BOB).json() == {"tickets": 0, "predictions": {}}
    assert client.get("/monitoring", headers=BOB).json()["tickets"] == 0

    stored = client.get(f"/tickets/{mine}", headers=ALICE).json()
    assert stored["feedback"] == [] and stored["subject"] == "Router"
    assert client.get("/stats", headers=ALICE).json()["tickets"] == 1
    assert client.get("/monitoring", headers=ALICE).json()["tickets"] == 1


def test_users_can_delete_their_own_data(make_client):
    client = make_client()
    first, second = save(client, ALICE), save(client, ALICE)
    other = save(client, BOB)
    feedback = {"task": "queue", "label": "Billing"}
    assert client.post(f"/tickets/{first}/feedback", json=feedback, headers=ALICE).is_success
    assert client.delete(f"/tickets/{first}", headers=ALICE).status_code == 204
    assert [t["id"] for t in client.get("/tickets", headers=ALICE).json()] == [second]
    assert client.delete("/tickets", headers=ALICE).json() == {"deleted": 1}
    assert [t["id"] for t in client.get("/tickets", headers=BOB).json()] == [other]


def test_each_user_has_a_ticket_limit(make_client):
    client = make_client(max_tickets_per_user=1)
    save(client, ALICE)
    assert client.post("/tickets", json=TICKET, headers=ALICE).status_code == 409
    save(client, BOB)


def test_saving_is_rate_limited_in_the_public_demo(make_client):
    client = make_client(public_demo=True, rate_limit_per_minute=1)
    save(client, ALICE)
    assert client.post("/tickets", json=TICKET, headers=ALICE).status_code == 429


def test_responses_and_settings_for_the_browser(make_client):
    client = make_client(public_demo=True)
    assert client.get("/config").json() == {
        "public_demo": True,
        "accounts": {"url": "https://ref.supabase.co", "key": "sb_publishable_test"},
    }
    policy = client.get("/").headers["content-security-policy"]
    assert "connect-src 'self' https://ref.supabase.co" in policy
    assert client.get("/me", headers=ALICE).json() == {"id": "id-alice"}
    assert client.get("/tickets", headers=ALICE).headers["cache-control"] == "no-store"
    assert client.get("/health").json()["database"] == "not checked"
