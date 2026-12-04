"""Text cleaning. Pure functions, so training and serving can share them."""

import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_ISSUE_KEY = re.compile(r"\b(CASSANDRA|HADOOP|HDFS|YARN|MAPREDUCE|HBASE|SPARK)-\d+\b", re.I)
_JIRA_TAG = re.compile(r"\{(code|noformat|quote|color|panel)(:[^}\n]*)?\}", re.I)
_CODE_HINT = re.compile(r"\{code|\{noformat|\bat [\w.$]+\([\w$]+\.(java|scala):\d+\)", re.I)
_SALUTATION = re.compile(
    r"^\s*(dear|hello|hi|respected|greetings)\b[^,.:!\n]{0,60}[,.:!\n]\s*", re.I
)
_PLEASANTRY = re.compile(
    r"^\s*i hope (this (message|email) (finds|reaches) you|you are)[^.!\n]{0,60}[.!]\s*", re.I
)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces and blank lines; keep line breaks (useful in stack traces)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def clean_support_text(text: str) -> str:
    # The generator left literal backslash-n sequences in some bodies.
    text = text.replace("\\n", "\n")
    return normalize_whitespace(_EMAIL.sub("<email>", text))


def strip_greeting(text: str) -> str:
    """Remove a leading salutation and 'I hope this finds you well' boilerplate."""
    text = _SALUTATION.sub("", text, count=1)
    return _PLEASANTRY.sub("", text, count=1).strip()


def has_code(text: str) -> bool:
    return bool(_CODE_HINT.search(text))


def clean_issue_text(text: str) -> str:
    """Strip Jira markup tags (keeping their content) and redact emails and issue keys.

    Issue keys are redacted because a description that says "duplicate of SPARK-123"
    would hand the duplicate detector its answer.
    """
    text = _JIRA_TAG.sub(" ", text)
    text = _ISSUE_KEY.sub("<issue_key>", _EMAIL.sub("<email>", text))
    return normalize_whitespace(text)


def normalize_for_matching(text: str) -> str:
    """Lower-case words only; used to detect exact and near-duplicate text."""
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def join_text(title: str, body: str) -> str:
    return "\n".join(part for part in (title, body) if part)
