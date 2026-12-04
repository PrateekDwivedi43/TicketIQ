"""Download raw files and verify them against a SHA-256 manifest."""

import hashlib
import logging
import shutil
import time
import urllib.request
from pathlib import Path

from ticketiq.core.config import DataConfig

logger = logging.getLogger(__name__)


class IntegrityError(RuntimeError):
    """A file does not match its expected hash."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    """Parse `sha256sum` output into {file name: hash}."""
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            entries[name.lstrip("*")] = digest
    return entries


def fetch(url: str, target: Path, expected: str, attempts: int = 5, delay: float = 3.0) -> bool:
    """Download `url` to `target`. Returns False if a verified copy already exists.

    Raw data is immutable: an existing file with the wrong hash is an error, never overwritten.
    The download goes to a temporary file first, so an interrupted run leaves no partial target.
    """
    if target.exists():
        if sha256_of(target) != expected:
            raise IntegrityError(f"{target} exists but its hash differs from the manifest")
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            actual = sha256_of(partial)
            if actual != expected:
                raise IntegrityError(f"{url}: expected {expected}, got {actual}")
            partial.replace(target)
            return True
        except (OSError, IntegrityError) as error:
            partial.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            logger.warning("download failed, retrying", extra={"fields": {"error": str(error)}})
            time.sleep(delay)
    raise ValueError("attempts must be at least 1")


def raw_sources(config: DataConfig) -> dict[str, str]:
    """{local file name: URL} for every raw file the pipeline needs."""
    support, incidents = config.support, config.incidents
    sources = {support.local_file: f"{support.base_url}/{support.remote_file}"}
    for project in incidents.projects:
        for name in (f"{project}_bugs.csv", f"{project}_bugs-combined.csv"):
            sources[name] = f"{incidents.base_url}/{project}/{name}"
    return sources


def download_all(config: DataConfig) -> None:
    manifest = read_manifest(config.manifest)
    for name, url in raw_sources(config).items():
        if name not in manifest:
            raise IntegrityError(f"{name} has no entry in {config.manifest}")
        downloaded = fetch(url, config.raw_dir / name, manifest[name])
        logger.info("downloaded" if downloaded else "verified", extra={"fields": {"file": name}})
