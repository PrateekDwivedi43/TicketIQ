"""A miniature, hand-written copy of both datasets for fast, offline tests."""

from pathlib import Path

import pandas as pd
import pytest

from ticketiq.core.config import DataConfig, load_config

REPO_CONFIG = Path(__file__).parents[1] / "configs" / "data.toml"

_WORDS = [
    "alpha", "bravo", "cobalt", "delta", "ember", "falcon", "garnet", "harbor", "indigo",
    "jasper", "kestrel", "lagoon", "meadow", "nectar", "onyx", "prairie", "quartz", "raven",
    "saffron", "tundra", "umber", "velvet", "willow", "xenon", "yarrow", "zephyr",
]  # fmt: skip


def distinct_text(i: int) -> str:
    """Texts for different `i` below 26*25 share almost no n-grams."""
    return " ".join(f"{_WORDS[(i + k) % 26]}{i}" for k in range(8))


def _support_rows() -> list[dict]:
    rows = []
    for i in range(80):
        rows.append(
            {
                "subject": f"Subject {i}",
                "body": f"Dear Customer Support Team,\\n\\n{distinct_text(i)}",
                "answer": "Thanks",
                "type": "Incident" if i % 2 else "Request",
                "queue": "Billing" if i % 4 else "Technical Support",
                "priority": ["low", "medium", "high"][i % 3],
                "language": "en",
                "version": "51",
            }
        )
    rows.append(dict(rows[0]))  # exact duplicate, same labels
    rows.append({**rows[1], "queue": "Other"})  # exact duplicate, conflicting labels
    rows.append({**rows[2], "body": ""})  # empty body
    rows.append({**rows[3], "language": "de"})
    return rows


def _issue_rows(project: str) -> list[dict]:
    priority = "Normal" if project == "cassandra" else "Major"
    return [
        {
            "Summary": f"Failure {distinct_text(i)}",
            "Issue id": str(100 + i),
            "Status": "Resolved",
            "Priority": priority,
            "Resolution": "Fixed",
            "Created": f"05/Mar/{year} 10:00",
            "Resolved": "",
            "Description": "{code:java}x{code} see SPARK-12, mail a.b@example.org",
        }
        for i, year in enumerate([20, 21, 22, 23, 24])
    ]


@pytest.fixture
def config(tmp_path: Path) -> DataConfig:
    (tmp_path / "configs").mkdir()
    target = tmp_path / "configs" / "data.toml"
    target.write_text(REPO_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_config(target)
    loaded.raw_dir.mkdir(parents=True)
    pd.DataFrame(_support_rows()).to_csv(loaded.raw_dir / loaded.support.local_file, index=False)
    for project in loaded.incidents.projects:
        pd.DataFrame(_issue_rows(project)).to_csv(
            loaded.raw_dir / f"{project}_bugs.csv", index=False
        )
        # The same link in both directions, plus a link to a ticket that does not exist.
        pd.DataFrame(
            {"Issue id": ["104", "100", "101"], "Duplicate id": ["100", "104", "999, 101"]}
        ).to_csv(loaded.raw_dir / f"{project}_bugs-combined.csv", index=False)
    return loaded
