"""Typed configuration loaded from a TOML file."""

from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


@dataclass(frozen=True)
class SupportConfig:
    base_url: str
    remote_file: str
    local_file: str
    language: str
    near_duplicate_threshold: float
    report_thresholds: tuple[float, ...]


@dataclass(frozen=True)
class IncidentConfig:
    base_url: str
    projects: tuple[str, ...]
    train_until: int
    val_year: int
    pairs_dev_until: int


@dataclass(frozen=True)
class DataConfig:
    seed: int
    raw_dir: Path
    processed_dir: Path
    splits_dir: Path
    report_path: Path
    manifest: Path
    support: SupportConfig
    incidents: IncidentConfig


def load_config(path: Path) -> DataConfig:
    """Load `configs/data.toml`; relative paths resolve against the config's parent's parent."""
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    support = dict(raw["support"])
    support["report_thresholds"] = tuple(support["report_thresholds"])
    incidents = dict(raw["incidents"])
    incidents["projects"] = tuple(incidents["projects"])
    path_keys = ("raw_dir", "processed_dir", "splits_dir", "report_path", "manifest")
    return DataConfig(
        seed=raw["seed"],
        support=SupportConfig(**support),
        incidents=IncidentConfig(**incidents),
        **{key: root / raw[key] for key in path_keys},
    )
