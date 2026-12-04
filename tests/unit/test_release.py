import importlib.util
import json
from pathlib import Path

import pytest

from ticketiq.models.specs import TASKS

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location("build_release", ROOT / "scripts/build_release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def fake_project(root: Path) -> Path:
    def write(path: str, text: str = "x") -> None:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, "utf-8")

    for name in [*TASKS, "search_support", "search_incident"]:
        write(f"artifacts/models/{name}/latest.json", json.dumps({"version": "new"}))
        for version in ("old", "new"):
            write(f"artifacts/models/{name}/{version}/model.joblib")
    write("artifacts/reports/final.json", json.dumps({"queue": {"test": {"errors": ["secret"]}}}))
    write("artifacts/reports/retrieval.json", "{}")
    write("artifacts/reports/baseline.json", "{}")
    write("src/ticketiq/__init__.py")
    write("src/ticketiq/__pycache__/junk.pyc")
    write("data/external/nltk_data/sentiment/vader_lexicon.zip")
    write("data/processed/private.csv")
    for name in ("serve.py", "render.yaml", "README.md", "NOTICE.md"):
        write(f"deploy/{name}")
    write("requirements-serve.txt")
    return root


def test_release_holds_only_what_serving_needs(tmp_path):
    output = release.build(tmp_path / "out", fake_project(tmp_path / "project"))
    files = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
    assert {"serve.py", "requirements.txt", "render.yaml", "NOTICE.md", ".python-version"} <= files
    assert "artifacts/models/queue/new/model.joblib" in files
    assert not [f for f in files if "/old/" in f or "pycache" in f or "processed" in f]
    assert "secret" not in (output / "artifacts/reports/final.json").read_text("utf-8")


def test_rebuild_keeps_git_and_spares_other_folders(tmp_path):
    project = fake_project(tmp_path / "project")
    output = release.build(tmp_path / "out", project)
    (output / ".git").mkdir()
    (output / ".git" / "HEAD").write_text("ref", "utf-8")
    (output / "stale.txt").write_text("x", "utf-8")
    release.build(output, project)
    assert (output / ".git" / "HEAD").is_file() and not (output / "stale.txt").exists()

    other = tmp_path / "mine"
    other.mkdir()
    (other / "notes.txt").write_text("keep", "utf-8")
    with pytest.raises(SystemExit, match="not touching"):
        release.build(other, project)
    assert (other / "notes.txt").read_text("utf-8") == "keep"
