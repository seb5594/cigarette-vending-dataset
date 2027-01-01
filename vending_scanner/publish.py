"""Merge the results of all shards into the dataset."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from .config import ROOT, load_config
from .locate import Sighting
from .store import Dataset, read_progress, write_progress

_LOGGER = logging.getLogger(__name__)


def run_publish(data: Path, results: Path, review: Path = ROOT / "review") -> dict[str, int]:
    """Merge every result folder and rewrite the published files."""
    files = sorted(results.glob("**/sightings.jsonl"))
    if not files:
        raise FileNotFoundError("No scan results found: the dataset stays unchanged")
    dataset = Dataset(data)
    (data / "images").mkdir(parents=True, exist_ok=True)
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            dataset.add(Sighting(**json.loads(line)))
        for image in (file.parent / "images").glob("*.jpg"):
            shutil.copy2(image, data / "images" / image.name)
        for part in (file.parent / "progress").glob("*.csv"):
            target = data / "progress" / part.name
            write_progress(target, {**read_progress(target), **read_progress(part)})
    totals = dataset.write(
        read_ids(review / "confirmed.txt"), read_ids(review / "rejected.txt"), load_config().min_score)
    _LOGGER.info("Published: %s", totals)
    return totals


def read_ids(path: Path) -> set[str]:
    """Read one machine ID per line; text after # is a comment."""
    if not path.exists():
        return set()
    lines = (line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line}
