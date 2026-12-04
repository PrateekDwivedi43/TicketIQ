"""Runtime settings from environment variables (see `.env.example`)."""

import os
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path


def load_env_file(path: Path, environ: MutableMapping[str, str]) -> None:
    """Add `NAME=value` lines from `path`. Variables already set are kept."""
    if not path.is_file():
        return
    for line in path.read_text("utf-8-sig").splitlines():
        name, separator, value = line.partition("=")
        name = name.strip()
        if separator and name.isidentifier():
            environ.setdefault(name, value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    database_url: str
    artifacts_dir: Path
    nltk_dir: Path
    libpq_dir: str | None = None
    similar_k: int = 5
    # For a deployment strangers can reach: nothing is stored or shown, and calls are limited.
    public_demo: bool = False
    rate_limit_per_minute: int = 60

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(os.getenv("TICKETIQ_ROOT", ".")).resolve()
        default_db = f"sqlite:///{(root / 'data' / 'ticketiq.db').as_posix()}"
        return cls(
            database_url=os.getenv("TICKETIQ_DATABASE_URL", default_db),
            artifacts_dir=Path(os.getenv("TICKETIQ_ARTIFACTS_DIR", root / "artifacts")),
            nltk_dir=Path(os.getenv("TICKETIQ_NLTK_DIR", root / "data" / "external" / "nltk_data")),
            libpq_dir=os.getenv("TICKETIQ_LIBPQ_DIR") or None,
            public_demo=os.getenv("TICKETIQ_PUBLIC_DEMO", "").lower() in {"1", "true", "yes"},
            rate_limit_per_minute=int(os.getenv("TICKETIQ_RATE_LIMIT_PER_MINUTE", "60")),
        )
