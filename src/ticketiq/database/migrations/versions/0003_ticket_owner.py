"""Record which signed-in user a ticket belongs to. Empty for tickets saved without accounts."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A database created directly from the models already has the column.
    columns = [c["name"] for c in sa.inspect(op.get_bind()).get_columns("tickets")]
    if "owner_id" in columns:
        return
    op.add_column("tickets", sa.Column("owner_id", sa.String(36)))
    op.create_index("ix_tickets_owner_id", "tickets", ["owner_id"])


def downgrade() -> None:
    op.drop_index("ix_tickets_owner_id", "tickets")
    op.drop_column("tickets", "owner_id")
