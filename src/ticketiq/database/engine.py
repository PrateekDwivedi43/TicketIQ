"""Connections, and bringing the schema up to date.

SQLite is the default. PostgreSQL includes Supabase: paste its "Session pooler" string.
"""

import logging
import os
import threading
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).parent / "migrations"
_SUPABASE_HOSTS = (".supabase.com", ".supabase.co")


def normalize_url(url: str) -> str:
    """Accept the connection strings hosts hand out, and require TLS for Supabase."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg://" + url.removeprefix(prefix)
    if not url.startswith("postgresql"):
        return url
    parsed = make_url(url)
    if (parsed.host or "").endswith(_SUPABASE_HOSTS) and "sslmode" not in parsed.query:
        parsed = parsed.update_query_dict({"sslmode": "require"})
    return parsed.render_as_string(hide_password=False)


def make_engine(url: str, libpq_dir: str | None = None) -> Engine:
    """Create the engine. It does not connect or change the schema.

    `libpq_dir` is for Windows, where psycopg needs PostgreSQL's `bin` folder on PATH.
    """
    if libpq_dir:
        os.environ["PATH"] = libpq_dir + os.pathsep + os.environ.get("PATH", "")
    url = normalize_url(url)
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _foreign_keys(connection, _record) -> None:
            connection.execute("PRAGMA foreign_keys=ON")

        return engine
    # A paused or unreachable server must fail quickly, not hang requests.
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 10})


def migrate(engine: Engine) -> None:
    """Apply every pending migration."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


class Database:
    """An engine whose schema is brought up to date on first successful use.

    The server can then start, and analyse tickets, while the database is unreachable.
    """

    def __init__(self, url: str, libpq_dir: str | None = None) -> None:
        self.engine = make_engine(url, libpq_dir)
        self._migrated = False
        self._lock = threading.Lock()

    def ensure_ready(self) -> None:
        if self._migrated:
            return
        with self._lock:
            if not self._migrated:
                migrate(self.engine)
                self._migrated = True

    def available(self) -> bool:
        try:
            self.ensure_ready()
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except SQLAlchemyError as error:
            logger.warning("database unavailable: %s", type(error).__name__)
            return False
        return True

    def dispose(self) -> None:
        self.engine.dispose()
