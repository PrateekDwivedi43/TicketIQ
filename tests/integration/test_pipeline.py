from ticketiq.data.pipeline import main
from ticketiq.data.prepare import read_processed


def test_prepare_end_to_end(config):
    main(["prepare", "--config", str(config.raw_dir.parents[1] / "configs" / "data.toml")])

    support = read_processed(config.processed_dir / "support.csv")
    # 80 originals; ticket 1 has conflicting copies and is dropped entirely.
    assert len(support) == 79
    assert support["ticket_id"].is_unique
    assert set(support["split"]) == {"train", "val", "test"}
    assert (support.groupby("group_id")["split"].nunique() == 1).all()
    assert not support["text"].str.contains("\\n", regex=False).any()
    assert not support["text_no_greeting"].str.contains("Dear").any()

    incidents = read_processed(config.processed_dir / "incidents.csv")
    assert str(incidents["created"].dtype).startswith("datetime64")
    assert incidents["has_code"].dtype == bool
    assert not {"Status", "Resolution", "Resolved", "status", "resolution"} & set(incidents)
    assert not incidents["text"].str.contains("SPARK-12|@example", regex=True).any()
    assert incidents.groupby("split").size().to_dict() == {"test": 4, "train": 12, "val": 4}

    pairs = read_processed(config.processed_dir / "duplicate_pairs.csv")
    # One resolvable link per project, counted once, oriented later -> earlier.
    assert len(pairs) == 4
    assert (pairs["query_id"].str.endswith(":104")).all()
    assert (pairs["target_id"].str.endswith(":100")).all()
    assert (pairs["split"] == "test").all()

    assert (config.splits_dir / "support_splits.csv").exists()
    report = config.report_path.read_text(encoding="utf-8")
    assert "# Phase 1 data report" in report and "Duplicate pairs" in report


def test_prepare_is_reproducible(config):
    path = str(config.raw_dir.parents[1] / "configs" / "data.toml")
    main(["prepare", "--config", path])
    first = (config.splits_dir / "support_splits.csv").read_bytes()
    main(["prepare", "--config", path])
    assert (config.splits_dir / "support_splits.csv").read_bytes() == first
