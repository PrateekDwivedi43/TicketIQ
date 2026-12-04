"""Schema validation of raw files. Fails loudly instead of silently coercing."""

import pandas as pd

SUPPORT_COLUMNS = ("subject", "body", "answer", "type", "queue", "priority", "language", "version")
SUPPORT_TYPES = {"Incident", "Request", "Problem", "Change"}
SUPPORT_PRIORITIES = {"low", "medium", "high"}

ISSUE_COLUMNS = (
    "Summary",
    "Issue id",
    "Status",
    "Priority",
    "Resolution",
    "Created",
    "Resolved",
    "Description",
)
JIRA_PRIORITIES = {"Blocker", "Critical", "Major", "Minor", "Trivial"}
CASSANDRA_PRIORITIES = {"Urgent", "High", "Normal", "Low"}
PAIR_COLUMNS = ("Issue id", "Duplicate id")
JIRA_DATE_FORMAT = "%d/%b/%y %H:%M"


class SchemaError(ValueError):
    """Raw data does not match the expected schema."""


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")
    if frame.empty:
        raise SchemaError(f"{name}: no rows")


def _require_values(series: pd.Series, allowed: set[str], name: str) -> None:
    unexpected = sorted(set(series.astype(str)) - allowed)
    if unexpected:
        raise SchemaError(f"{name}: unexpected values {unexpected[:5]}")


def validate_support(frame: pd.DataFrame) -> None:
    _require_columns(frame, SUPPORT_COLUMNS, "support")
    _require_values(frame["type"], SUPPORT_TYPES, "support.type")
    _require_values(frame["priority"], SUPPORT_PRIORITIES, "support.priority")
    if (frame["queue"].astype(str).str.strip() == "").any():
        raise SchemaError("support.queue: empty labels")


def validate_issues(frame: pd.DataFrame, project: str) -> None:
    _require_columns(frame, ISSUE_COLUMNS, project)
    allowed = CASSANDRA_PRIORITIES if project == "cassandra" else JIRA_PRIORITIES
    _require_values(frame["Priority"], allowed, f"{project}.Priority")
    if frame["Issue id"].duplicated().any():
        raise SchemaError(f"{project}: duplicated issue ids")
    dates = pd.to_datetime(frame["Created"], format=JIRA_DATE_FORMAT, errors="coerce")
    if dates.isna().any():
        raise SchemaError(f"{project}: {int(dates.isna().sum())} unparseable Created dates")


def validate_pairs(frame: pd.DataFrame, project: str) -> None:
    _require_columns(frame, PAIR_COLUMNS, f"{project} duplicates")
