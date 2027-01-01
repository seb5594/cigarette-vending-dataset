"""Load the scan settings from config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    """Settings shared by all commands; see the README for their meaning."""

    countries: list[str]
    first_points: list[list[float]]
    first_places: list[str]
    providers: list[str]
    shards: int
    minutes_per_shard: int
    rescan_after_days: int
    max_photo_age_years: int
    max_photos_per_cell: int
    min_score: float
    review_score: float


def load_config(path: Path = ROOT / "config.json") -> Config:
    """Read the settings; an unknown or missing key is an error."""
    return Config(**json.loads(path.read_text(encoding="utf-8")))
