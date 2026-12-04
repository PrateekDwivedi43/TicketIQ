"""Turn on row level security for every table (PostgreSQL only).

Supabase publishes tables in the `public` schema through its own web API. With row level
security on and no policy, that API can read and write nothing. This application connects as
the tables' owner, which row level security does not restrict.

Every later migration that adds a table must do the same; a test checks it.
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TABLES = ("tickets", "predictions", "feedback", "alembic_version")


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
