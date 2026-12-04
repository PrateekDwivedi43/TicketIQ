"""Versioned model artifacts on disk.

A joblib file is a pickle: loading it can run code. Only load artifacts this project
produced. The recorded hash catches corruption or an accidental swap, not a determined attacker.
"""

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy
import sklearn

from ticketiq.data.download import sha256_of


def save_model(artifacts_dir: Path, task: str, model: object, metadata: dict) -> str:
    """Write `models/<task>/<version>/` and point `latest.json` at it.

    The version is derived from what determines the model (training data, settings and
    library version), so retraining identical inputs yields the same version.
    """
    identity = {key: metadata[key] for key in ("data_sha256", "settings", "stage")}
    identity["task"] = task
    identity["sklearn"] = sklearn.__version__
    version = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode())
    version = version.hexdigest()[:12]
    folder = artifacts_dir / "models" / task / version
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib", compress=3)
    record = {
        **metadata,
        "task": task,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_sha256": sha256_of(folder / "model.joblib"),
        "libraries": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    (folder / "metadata.json").write_text(json.dumps(record, indent=2, default=str), "utf-8")
    (folder.parent / "latest.json").write_text(json.dumps({"version": version}), "utf-8")
    return version


def load_model(artifacts_dir: Path, task: str, version: str | None = None) -> tuple[object, dict]:
    folder = artifacts_dir / "models" / task
    if version is None:
        pointer = folder / "latest.json"
        if not pointer.exists():
            raise FileNotFoundError(f"no trained model for task '{task}' in {folder}")
        version = json.loads(pointer.read_text("utf-8"))["version"]
    metadata = json.loads((folder / version / "metadata.json").read_text("utf-8"))
    path = folder / version / "model.joblib"
    if sha256_of(path) != metadata["model_sha256"]:
        raise ValueError(f"{path} does not match its recorded hash")
    return joblib.load(path), metadata
