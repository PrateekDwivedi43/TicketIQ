"""Command line entry point: `ticketiq-data {download,prepare,all}`."""

import argparse
import logging
import time
from pathlib import Path

from ticketiq.core.config import DataConfig, load_config
from ticketiq.core.logging import configure_logging
from ticketiq.data.download import download_all
from ticketiq.data.prepare import prepare_incidents, prepare_support, write_outputs
from ticketiq.data.report import write_report

logger = logging.getLogger(__name__)


def prepare(config: DataConfig) -> None:
    started = time.perf_counter()
    support = prepare_support(config)
    incidents = prepare_incidents(config)
    write_outputs(config, support, incidents)
    write_report(config, support, incidents)
    logger.info(
        "prepared",
        extra={
            "fields": {
                "support_rows": len(support.tickets),
                "incident_rows": len(incidents.tickets),
                "duplicate_pairs": len(incidents.pairs),
                "seconds": round(time.perf_counter() - started, 1),
            }
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "prepare", "all"])
    parser.add_argument("--config", type=Path, default=Path("configs/data.toml"))
    args = parser.parse_args(argv)

    configure_logging()
    config = load_config(args.config)
    if args.command in ("download", "all"):
        download_all(config)
    if args.command in ("prepare", "all"):
        prepare(config)


if __name__ == "__main__":
    main()
