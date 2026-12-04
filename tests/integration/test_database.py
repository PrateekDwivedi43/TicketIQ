"""Migrations, connection strings and behaviour when the database is unreachable."""

import os
from datetime import datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from ticketiq.api.app import create_app
from ticketiq.core.settings import Settings, load_env_file
from ticketiq.database.check import report
from ticketiq.database.engine import MIGRATIONS, Database, make_engine, migrate, normalize_url
from ticketiq.database.models import Base, Ticket

POSTGRES = os.getenv("TICKETIQ_TEST_DATABASE_URL")
BACKENDS = ["sqlite", "postgresql"] if POSTGRES else ["sqlite"]


def reset(engine) -> None:
    Base.metadata.drop_all(engine)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))


@pytest.fixture(params=BACKENDS)
def database(request, tmp_path):
    url = POSTGRES if request.param == "postgresql" else f"sqlite:///{tmp_path / 'm.db'}"
    db = Database(url, os.getenv("TICKETIQ_LIBPQ_DIR"))
    reset(db.engine)
    yield db
    db.dispose()


def ticket() -> Ticket:
    return Ticket(
        track="support", subject="s", body="b", word_count=1, latency_ms=1.0,
        created_at=datetime(2026, 1, 1),
    )  # fmt: skip


def test_migrations_build_exactly_the_models(database):
    migrate(database.engine)
    migrate(database.engine)  # a second start changes nothing
    with database.engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
        assert inspect(connection).has_table("alembic_version")


def test_database_from_before_migrations_keeps_its_rows(database):
    Base.metadata.create_all(database.engine)
    with Session(database.engine) as db:
        db.add(ticket())
        db.commit()
    database.ensure_ready()
    with Session(database.engine) as db:
        assert [t.subject for t in db.scalars(select(Ticket))] == ["s"]


def test_tickets_saved_before_accounts_survive_the_owner_migration(database):
    with database.engine.begin() as connection:
        config = Config()
        config.set_main_option("script_location", str(MIGRATIONS))
        config.attributes["connection"] = connection
        command.upgrade(config, "0002")
        connection.execute(
            text(
                "INSERT INTO tickets (track, subject, body, word_count, latency_ms, created_at) "
                "VALUES ('support', 'old', 'b', 1, 1.0, '2026-01-01 00:00:00')"
            )
        )
    database.ensure_ready()
    with Session(database.engine) as db:
        assert [(t.subject, t.owner_id) for t in db.scalars(select(Ticket))] == [("old", None)]


def test_every_table_has_row_level_security(database):
    lines = report(database)
    assert "schema revision: 0003" in lines and "  tickets: 0 rows" in lines
    if database.engine.dialect.name == "postgresql":
        assert "row level security: on for every table" in lines


def test_connection_strings():
    pooled = normalize_url("postgresql://postgres.ref:p%40ss@x.pooler.supabase.com:5432/postgres")
    assert pooled.startswith("postgresql+psycopg://postgres.ref:p%40ss@x.pooler.supabase.com")
    assert pooled.endswith("sslmode=require")
    assert normalize_url("postgres://u:p@localhost/db") == "postgresql+psycopg://u:p@localhost/db"
    assert normalize_url("sqlite:///a.db") == "sqlite:///a.db"
    kept = "postgresql+psycopg://u:p@x.supabase.co/db?sslmode=verify-full"
    assert normalize_url(kept) == kept


def test_env_file_does_not_override_the_environment(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# note\nA=1\nB="two words"\nC=x=y\n\nnot a setting\n', "utf-8")
    environ = {"A": "already"}
    load_env_file(path, environ)
    assert environ == {"A": "already", "B": "two words", "C": "x=y"}
    load_env_file(tmp_path / "absent", environ)


class FakeService:
    def analyze(self, *args):
        return {"similar": []}


def unreachable(tmp_path: Path, **options) -> Settings:
    # A folder cannot be opened as a SQLite file.
    return Settings(
        database_url=f"sqlite:///{tmp_path}", artifacts_dir=tmp_path, nltk_dir=tmp_path, **options
    )


def test_server_starts_and_analyses_without_a_database(tmp_path):
    with TestClient(create_app(unreachable(tmp_path), FakeService())) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "degraded",
            "models_loaded": True,
            "database": "unavailable",
        }
        assert client.post("/analyze", json={"body": "hello"}).status_code == 200
        assert client.get("/tickets").status_code == 503


def test_public_demo_does_not_touch_the_database(tmp_path):
    settings = unreachable(tmp_path, public_demo=True)
    with TestClient(create_app(settings, FakeService())) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "models_loaded": True,
            "database": "not used",
        }


def test_engine_creation_does_not_change_the_schema(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'e.db'}")
    assert inspect(engine).get_table_names() == []
    engine.dispose()
