"""Command line: python -m vending_scanner {scan,publish,train,check}."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import load_config


def main() -> None:
    """Run one command."""
    parser = argparse.ArgumentParser(prog="vending_scanner", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="published dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan", help="scan open cells")
    scan.add_argument("--shard", type=int, default=0)
    scan.add_argument("--minutes", type=float)
    scan.add_argument("--output", type=Path, default=Path("results"))
    publish = commands.add_parser("publish", help="merge scan results into the dataset")
    publish.add_argument("--results", type=Path, default=Path("results"))
    commands.add_parser("train", help="refit the classifier with reviewed machines")
    check = commands.add_parser("check", help="show all photos and scores for known locations")
    check.add_argument("points", help='coordinates as "lat,lon; lat,lon"')
    check.add_argument("--output", type=Path, default=Path("location-check"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Request lines at INFO level would only bury the scan progress.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # The model libraries are heavy, so they are imported only by commands that use them.
    if args.command == "scan":
        from .scan import run_scan
        config = load_config()
        minutes = config.minutes_per_shard if args.minutes is None else args.minutes
        run_scan(config, args.data, args.output, args.shard, minutes)
    elif args.command == "publish":
        from .publish import run_publish
        run_publish(args.data, args.results)
    elif args.command == "check":
        from .location_check import parse_points, run_check
        run_check(load_config(), parse_points(args.points), args.output)
    else:
        from .train import run_train
        run_train(args.data)


if __name__ == "__main__":
    main()
