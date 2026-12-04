"""Connect to the configured database, migrate it and report its state.

    python -m ticketiq.database.check

Reads `.env` in the current folder if present. The connection string is never printed.
"""

import os
import sys
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError

from ticketiq.core.settings import Settings, load_env_file
from ticketiq.database.engine import Database


def report(database: Database) -> list[str]:
    database.ensure_ready()
    engine = database.engine
    lines = [f"database: {engine.dialect.name} on {engine.url.host or 'a local file'}"]
    with engine.connect() as connection:
        revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
        lines.append(f"schema revision: {revision}")
        tables = sorted(set(inspect(connection).get_table_names()) - {"alembic_version"})
        for table in tables:
            count = connection.execute(text(f'SELECT count(*) FROM "{table}"')).scalar()
            lines.append(f"  {table}: {count} rows")
        if engine.dialect.name == "postgresql":
            unprotected = connection.execute(
                text(
                    "SELECT relname FROM pg_class WHERE relkind = 'r' AND NOT relrowsecurity "
                    "AND relnamespace = current_schema()::regnamespace"
                )
            ).scalars()
            names = sorted(unprotected)
            lines.append(
                f"row level security MISSING on: {', '.join(names)}"
                if names
                else "row level security: on for every table"
            )
    return lines


def main() -> None:
    load_env_file(Path(".env"), os.environ)
    settings = Settings.from_env()
    try:
        print("\n".join(report(Database(settings.database_url, settings.libpq_dir))))
    except (SQLAlchemyError, ImportError) as error:
        # The driver's message names the host and user, never the password.
        cause = getattr(error, "orig", error)
        sys.exit(f"could not use the database: {type(error).__name__}: {cause}")


if __name__ == "__main__":
    main()
