"""Small learnable processed tables for training tests."""

from pathlib import Path

import numpy as np
import pandas as pd

from ticketiq.data.prepare import save

_TOPICS = {
    "Billing": "invoice refund payment charge",
    "Network": "router offline connection timeout",
    "Account": "password login locked profile",
}
_FILLER = ["today", "again", "since monday", "after update", "for our team", "urgently"]


def write_processed(folder: Path, rows: int = 240) -> None:
    rng = np.random.default_rng(0)
    folder.mkdir(parents=True, exist_ok=True)
    labels = np.array(list(_TOPICS))[rng.integers(0, 3, rows)]
    texts = [
        f"{' '.join(rng.permutation(_TOPICS[label].split())[:3])} {rng.choice(_FILLER)} {i}"
        for i, label in enumerate(labels)
    ]
    split = np.select([np.arange(rows) < rows * 0.7, np.arange(rows) < rows * 0.85],
                      ["train", "val"], "test")  # fmt: skip
    support = pd.DataFrame(
        {
            "ticket_id": [f"sup_{i}" for i in range(rows)],
            "subject": "s",
            "body": texts,
            "answer": [f"answer {i}" for i in range(rows)],
            "text": texts,
            "text_no_greeting": texts,
            "queue": labels,
            "type": np.where(labels == "Billing", "Request", "Incident"),
            "priority": np.where(labels == "Network", "high", "low"),
            "version": "1",
            "group_id": np.arange(rows),
            "split": split,
        }
    )
    save(support, folder / "support.csv")
    incidents = pd.DataFrame(
        {
            "ticket_id": [f"spark:{i}" for i in range(rows)],
            "project": "spark",
            "summary": texts,
            "description": "",
            "text": texts,
            "priority": np.where(labels == "Network", "Critical", "Major"),
            "priority_scale": "jira",
            "created": pd.date_range("2020-01-01", periods=rows, freq="D"),
            "has_code": False,
            "split": split,
            "repeats_train_text": False,
        }
    )
    save(incidents, folder / "incidents.csv")
    pairs = pd.DataFrame(
        {
            "project": "spark",
            "query_id": [f"spark:{i}" for i in range(200, 230)],
            "target_id": [f"spark:{i}" for i in range(30)],
            "query_year": 2020,
            "split": ["dev"] * 20 + ["test"] * 10,
        }
    )
    save(pairs, folder / "duplicate_pairs.csv")
