"""Tables. Predictions and human labels are stored separately and never mixed."""

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import ForeignKey, String, Text, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(primary_key=True)
    track: Mapped[str] = mapped_column(String(16), index=True)
    subject: Mapped[str] = mapped_column(String(300))
    body: Mapped[str] = mapped_column(Text)
    word_count: Mapped[int]
    sentiment: Mapped[str | None] = mapped_column(String(16))
    latency_ms: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan"
    )
    feedback: Mapped[list["Feedback"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan"
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    task: Mapped[str] = mapped_column(String(40), index=True)
    label: Mapped[str] = mapped_column(String(80))
    confidence: Mapped[float | None]
    model_version: Mapped[str] = mapped_column(String(16))

    ticket: Mapped[Ticket] = relationship(back_populates="predictions")


class Feedback(Base):
    """A label supplied by a person. This is the only ground truth the system collects."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    task: Mapped[str] = mapped_column(String(40))
    label: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    ticket: Mapped[Ticket] = relationship(back_populates="feedback")


def make_engine(url: str, libpq_dir: str | None = None) -> Engine:
    """Create the engine and any missing tables.

    `libpq_dir` is for Windows, where psycopg needs PostgreSQL's `bin` folder on PATH.
    """
    if libpq_dir:
        os.environ["PATH"] = libpq_dir + os.pathsep + os.environ.get("PATH", "")
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _foreign_keys(connection, _record) -> None:
            connection.execute("PRAGMA foreign_keys=ON")

    else:
        engine = create_engine(url, pool_pre_ping=True)
    # Enough for a single-developer project; a changing schema would need Alembic.
    Base.metadata.create_all(engine)
    return engine
