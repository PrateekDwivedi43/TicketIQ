"""Turn raw files into processed tables with split assignments."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ticketiq.core.config import DataConfig
from ticketiq.data import cleaning, schema
from ticketiq.data.grouping import group_ids, similar_pairs
from ticketiq.data.splits import group_stratified_split, time_split

SUPPORT_LABELS = ["type", "queue", "priority"]


def read_csv(path: Path) -> pd.DataFrame:
    """Read every column as text; empty cells become empty strings, not NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def save(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def read_processed(path: Path) -> pd.DataFrame:
    """Load a processed table, restoring the column types that CSV does not store."""
    types = {"group_id": "int64", "query_year": "int64", "has_code": "bool",
             "repeats_train_text": "bool"}  # fmt: skip
    columns = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(
        path,
        dtype={column: types.get(column, str) for column in columns if column != "created"},
        parse_dates=["created"] if "created" in columns else False,
        keep_default_na=False,
        encoding="utf-8",
    )


def label_agreement(
    labels: pd.DataFrame, pairs: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> pd.DataFrame:
    """Share of pairs with equal labels, per similarity band, next to the chance level.

    Agreement far above chance means pairs in that band are not independent examples.
    """
    rows, cols, values = pairs
    matrix = labels.to_numpy()
    chance = [round(float((labels[c].value_counts(normalize=True) ** 2).sum()), 2) for c in labels]
    table = {"random pair": ["-", *chance]}
    edges = [e for e in (0.4, 0.45, 0.5, 0.6, 0.7, 0.8) if e >= values.min(initial=1.0) - 0.05]
    for low, high in zip(edges, [*edges[1:], 1.01], strict=False):
        mask = (values >= low) & (values < high)
        if mask.any():
            same = (matrix[rows[mask]] == matrix[cols[mask]]).mean(axis=0)
            band = f"{low:.2f}-{min(high, 1.0):.2f}"
            table[band] = [int(mask.sum()), *np.round(same, 2).tolist()]
    return pd.DataFrame.from_dict(table, orient="index", columns=["pairs", *labels.columns])


@dataclass
class SupportResult:
    tickets: pd.DataFrame
    stats: dict


def prepare_support(config: DataConfig) -> SupportResult:
    settings = config.support
    raw = read_csv(config.raw_dir / settings.local_file)
    schema.validate_support(raw)
    stats = {"raw_rows": len(raw)}

    frame = raw[raw["language"] == settings.language].copy()
    stats["language_rows"] = len(frame)

    for column in ("subject", "body", "answer"):
        frame[column] = frame[column].map(cleaning.clean_support_text)
    frame = frame[frame["body"] != ""]
    stats["empty_body_removed"] = stats["language_rows"] - len(frame)

    frame["text"] = [
        cleaning.join_text(s, b) for s, b in zip(frame["subject"], frame["body"], strict=True)
    ]
    frame["text_no_greeting"] = [
        cleaning.join_text(s, cleaning.strip_greeting(b))
        for s, b in zip(frame["subject"], frame["body"], strict=True)
    ]

    # Exact duplicates: keep one copy if all labels agree, drop every copy if they conflict.
    frame["_key"] = frame["text"].map(cleaning.normalize_for_matching)
    variants = frame.groupby("_key")[SUPPORT_LABELS].nunique().max(axis=1)
    conflicting = frame["_key"].isin(variants[variants > 1].index)
    stats["conflicting_duplicates_removed"] = int(conflicting.sum())
    frame = frame[~conflicting]
    before = len(frame)
    frame = frame.drop_duplicates("_key")
    stats["exact_duplicates_removed"] = before - len(frame)

    frame["ticket_id"] = [
        "sup_" + hashlib.sha256(key.encode()).hexdigest()[:16] for key in frame["_key"]
    ]
    frame = frame.sort_values("ticket_id").reset_index(drop=True)

    # Group on greeting-stripped text so shared boilerplate does not inflate similarity.
    matching = frame["text_no_greeting"].map(cleaning.normalize_for_matching).tolist()
    thresholds = (*settings.report_thresholds, settings.near_duplicate_threshold)
    pairs = similar_pairs(matching, min(thresholds))
    sensitivity = {}
    for threshold in sorted(set(thresholds)):
        sizes = pd.Series(group_ids(len(frame), pairs, threshold)).value_counts()
        sensitivity[threshold] = {
            "groups": int(len(sizes)),
            "rows_in_multi_row_groups": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max()),
        }
    stats["sensitivity"] = sensitivity
    stats["label_agreement"] = label_agreement(frame[SUPPORT_LABELS], pairs)

    frame["group_id"] = group_ids(len(frame), pairs, settings.near_duplicate_threshold)
    # `queue` is the main classification target, so it drives stratification.
    frame["split"] = group_stratified_split(
        frame["queue"], frame["group_id"].to_numpy(), config.seed
    )

    rows, cols, values = pairs
    crossing = frame["split"].to_numpy()[rows] != frame["split"].to_numpy()[cols]
    stats["cross_split_pairs"] = {
        t: int((crossing & (values >= t - 1e-9)).sum()) for t in sorted(set(thresholds))
    }
    stats["final_rows"] = len(frame)

    columns = ["ticket_id", "subject", "body", "answer", "text", "text_no_greeting",
               *SUPPORT_LABELS, "version", "group_id", "split"]  # fmt: skip
    return SupportResult(frame[columns], stats)


@dataclass
class IncidentResult:
    tickets: pd.DataFrame
    pairs: pd.DataFrame
    stats: dict


def _load_project(config: DataConfig, project: str) -> pd.DataFrame:
    raw = read_csv(config.raw_dir / f"{project}_bugs.csv")
    schema.validate_issues(raw, project)
    created = pd.to_datetime(raw["Created"], format=schema.JIRA_DATE_FORMAT)
    summary = raw["Summary"].map(cleaning.clean_issue_text)
    description = raw["Description"].map(cleaning.clean_issue_text)
    # Status, Resolution and Resolved are only known after triage. They are deliberately
    # not carried into the processed table, so no model can use them by accident.
    return pd.DataFrame(
        {
            "ticket_id": project + ":" + raw["Issue id"],
            "project": project,
            "summary": summary,
            "description": description,
            "text": [cleaning.join_text(s, d) for s, d in zip(summary, description, strict=True)],
            "priority": raw["Priority"],
            "priority_scale": "cassandra" if project == "cassandra" else "jira",
            "created": created,
            "has_code": raw["Description"].map(cleaning.has_code),
        }
    )


def duplicate_pairs(
    raw_pairs: pd.DataFrame, tickets: pd.DataFrame, project: str, dev_until: int
) -> tuple[pd.DataFrame, dict]:
    """Unique unordered duplicate pairs, oriented as (later query -> earlier target)."""
    schema.validate_pairs(raw_pairs, project)
    created = dict(zip(tickets["ticket_id"], tickets["created"], strict=True))
    edges = [
        (f"{project}:{source}", f"{project}:{other}")
        for source, others in zip(raw_pairs["Issue id"], raw_pairs["Duplicate id"], strict=True)
        for other in re.findall(r"\d+", others)
    ]
    unique = {tuple(sorted(edge)) for edge in edges if edge[0] != edge[1]}
    resolvable = [pair for pair in unique if pair[0] in created and pair[1] in created]
    records = []
    for pair in resolvable:
        target, query = sorted(pair, key=lambda ticket: (created[ticket], ticket))
        year = created[query].year
        records.append(
            {
                "project": project,
                "query_id": query,
                "target_id": target,
                "query_year": year,
                "split": "dev" if year <= dev_until else "test",
            }
        )
    columns = ["project", "query_id", "target_id", "query_year", "split"]
    stats = {
        "directed_edges": len(edges),
        "unique_pairs": len(unique),
        "unresolvable_pairs": len(unique) - len(resolvable),
    }
    frame = pd.DataFrame(records, columns=columns).sort_values(["query_id", "target_id"])
    return frame.reset_index(drop=True), stats


def prepare_incidents(config: DataConfig) -> IncidentResult:
    settings = config.incidents
    tables, pair_tables, pair_stats = [], [], {}
    for project in settings.projects:
        tickets = _load_project(config, project)
        raw_pairs = read_csv(config.raw_dir / f"{project}_bugs-combined.csv")
        pairs, pair_stats[project] = duplicate_pairs(
            raw_pairs, tickets, project, settings.pairs_dev_until
        )
        tables.append(tickets)
        pair_tables.append(pairs)

    tickets = pd.concat(tables, ignore_index=True)
    tickets["split"] = time_split(
        tickets["created"].dt.year, settings.train_until, settings.val_year
    )
    key = tickets["text"].map(cleaning.normalize_for_matching)
    train_keys = set(key[tickets["split"] == "train"])
    repeated = key.isin(train_keys)
    # Later tickets that repeat training text verbatim would inflate scores. Flag them so
    # evaluation can report results with and without.
    tickets["repeats_train_text"] = repeated & (tickets["split"] != "train")
    stats = {
        "rows": len(tickets),
        "pairs": pair_stats,
        "repeats_train_text": int(tickets["repeats_train_text"].sum()),
    }
    return IncidentResult(tickets, pd.concat(pair_tables, ignore_index=True), stats)


def write_outputs(config: DataConfig, support: SupportResult, incidents: IncidentResult) -> None:
    """Processed tables (not versioned) and text-free split assignments (versioned)."""
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.splits_dir.mkdir(parents=True, exist_ok=True)
    save(support.tickets, config.processed_dir / "support.csv")
    save(incidents.tickets, config.processed_dir / "incidents.csv")
    save(incidents.pairs, config.processed_dir / "duplicate_pairs.csv")

    save(
        support.tickets[["ticket_id", "group_id", "split"]],
        config.splits_dir / "support_splits.csv",
    )
    save(incidents.tickets[["ticket_id", "split"]], config.splits_dir / "incident_splits.csv")
    save(incidents.pairs, config.splits_dir / "duplicate_pairs.csv")
