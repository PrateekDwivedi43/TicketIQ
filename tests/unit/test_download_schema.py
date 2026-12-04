import json
import logging

import pandas as pd
import pytest

from ticketiq.core.logging import JsonFormatter
from ticketiq.data import schema
from ticketiq.data.download import IntegrityError, download_all, fetch, sha256_of


def test_fetch_verifies_and_never_overwrites(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("a,b\n")
    digest = sha256_of(source)
    target = tmp_path / "raw" / "copy.csv"

    assert fetch(source.as_uri(), target, digest) is True
    assert fetch(source.as_uri(), target, digest) is False

    target.write_text("tampered")
    with pytest.raises(IntegrityError):
        fetch(source.as_uri(), target, digest)
    assert target.read_text() == "tampered"


def test_fetch_bad_hash_leaves_nothing_behind(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("a")
    target = tmp_path / "raw" / "copy.csv"
    with pytest.raises(IntegrityError):
        fetch(source.as_uri(), target, "0" * 64, attempts=2, delay=0)
    assert list(target.parent.iterdir()) == []


def test_download_all_requires_a_manifest_entry(config):
    config.manifest.parent.mkdir(parents=True)
    config.manifest.write_text("")
    with pytest.raises(IntegrityError, match="no entry"):
        download_all(config)


def _issues(**changes) -> pd.DataFrame:
    row = {column: "x" for column in schema.ISSUE_COLUMNS}
    row.update({"Issue id": "1", "Priority": "Major", "Created": "05/Mar/22 10:00"})
    return pd.DataFrame([{**row, **changes}])


def test_issue_schema():
    schema.validate_issues(_issues(), "spark")
    with pytest.raises(schema.SchemaError, match="Priority"):
        schema.validate_issues(_issues(Priority="P1"), "spark")
    with pytest.raises(schema.SchemaError, match="dates"):
        schema.validate_issues(_issues(Created="yesterday"), "spark")
    with pytest.raises(schema.SchemaError, match="missing columns"):
        schema.validate_issues(_issues().drop(columns="Summary"), "spark")
    with pytest.raises(schema.SchemaError, match="duplicated"):
        schema.validate_issues(pd.concat([_issues(), _issues()]), "spark")


def test_json_log_line():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello", None, None)
    record.fields = {"rows": 3}
    assert json.loads(JsonFormatter().format(record))["rows"] == 3
