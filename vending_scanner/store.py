"""Files of the published dataset.

progress/<country>.csv     scanned cells
sightings/<area>.json      full evidence, source of truth
machines/<area>.json       compact derived files for clients
images/<photo>.jpg         location previews
REVIEW.md                  uncertain finds that need a human decision
index.json                 available areas and totals
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path

from .geo import distance_m
from .locate import Sighting, locate

AREA_DEGREES = 0.5
MERGE_RADIUS_M = 12.0
FORMAT_VERSION = 1
MAX_REVIEW_ENTRIES = 200


def area_key(lat: float, lon: float) -> str:
    """Name the half-degree area by its south-west corner."""
    south, west = (math.floor(value / AREA_DEGREES) * AREA_DEGREES for value in (lat, lon))
    return f"{south:.1f}_{west:.1f}"


def read_progress(path: Path) -> dict[str, date]:
    """Return the last scan date per cell."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {cell: date.fromisoformat(day) for cell, day in csv.reader(file)}


def write_progress(path: Path, progress: dict[str, date]) -> None:
    """Store the scan dates in a stable order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file, lineterminator="\n").writerows(
            (cell, day.isoformat()) for cell, day in sorted(progress.items()))


class Dataset:
    """Group sightings into machines and write the published files."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._machines: dict[str, list[Sighting]] = {}
        self._by_area: dict[str, set[str]] = defaultdict(set)
        for path in sorted((root / "sightings").glob("*.json")):
            for machine_id, records in json.loads(path.read_text(encoding="utf-8")).items():
                self._put(machine_id, [Sighting(**record) for record in records])

    def add(self, sighting: Sighting) -> None:
        """Attach a sighting to a known machine nearby or create a new one."""
        position = locate([sighting])
        machine_id = self._nearest(position, max(MERGE_RADIUS_M, 0.35 * sighting.distance))
        if machine_id is None:
            machine_id = f"{position[0]:.5f}_{position[1]:.5f}"
        known = self._machines.get(machine_id, [])
        same_photo = {(item.provider, item.photo_id) for item in known}
        if (sighting.provider, sighting.photo_id) not in same_photo:
            self._put(machine_id, [*known, sighting])

    def write(self, confirmed: set[str], rejected: set[str], min_score: float) -> dict[str, int]:
        """Write all files and return the totals; uncertain finds only reach the review list."""
        areas: dict[str, list[dict]] = defaultdict(list)
        evidence: dict[str, dict] = defaultdict(dict)
        uncertain: list[dict] = []
        for machine_id, sightings in sorted(self._machines.items()):
            lat, lon = locate(sightings)
            area = area_key(lat, lon)
            evidence[area][machine_id] = [item.as_dict() for item in sightings]
            if machine_id in rejected:
                continue
            clear = [item for item in sightings if item.score >= min_score]
            is_confirmed = machine_id in confirmed or len(clear) > 1
            summary = _summary(machine_id, sightings, (lat, lon), is_confirmed)
            if is_confirmed or clear:
                areas[area].append(summary)
            else:
                uncertain.append(summary)
        self._replace("sightings", evidence)
        self._replace("machines", areas)
        self._remove_unused_images()
        (self._root / "REVIEW.md").write_text(_review_page(uncertain), encoding="utf-8")
        totals = Counter(item["status"] for items in areas.values() for item in items)
        _write_json(self._root / "index.json", {
            "version": FORMAT_VERSION,
            "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "area_degrees": AREA_DEGREES,
            "totals": dict(totals),
            "areas": sorted(areas),
        })
        return dict(totals)

    def _put(self, machine_id: str, sightings: list[Sighting]) -> None:
        self._machines[machine_id] = sightings
        self._by_area[area_key(*locate(sightings))].add(machine_id)

    def _nearest(self, position: tuple[float, float], radius: float) -> str | None:
        """Search the surrounding areas, including those across an area border."""
        lat, lon = position
        keys = {area_key(lat + dy, lon + dx) for dy in (-0.001, 0.001) for dx in (-0.001, 0.001)}
        gaps = ((distance_m(position, locate(self._machines[machine_id])), machine_id)
                for key in keys for machine_id in self._by_area.get(key, ()))
        return min((gap for gap in gaps if gap[0] <= radius), default=(0, None))[1]

    def _replace(self, folder: str, content: dict) -> None:
        target = self._root / folder
        target.mkdir(parents=True, exist_ok=True)
        for path in target.glob("*.json"):
            if path.stem not in content:
                path.unlink()
        for area, data in content.items():
            _write_json(target / f"{area}.json", data)

    def _remove_unused_images(self) -> None:
        used = {item.preview for sightings in self._machines.values() for item in sightings}
        for path in (self._root / "images").glob("*.jpg"):
            if path.name not in used:
                path.unlink()


def _summary(machine_id: str, sightings: list[Sighting], position: tuple[float, float],
             is_confirmed: bool) -> dict:
    """Build the client record with the clearest photo."""
    best = max(sightings, key=lambda item: (item.score >= 0.8, -item.distance))
    return {
        "id": machine_id,
        "latitude": round(position[0], 6),
        "longitude": round(position[1], 6),
        "status": "confirmed" if is_confirmed else "candidate",
        "score": round(max(item.score for item in sightings), 3),
        "sightings": len(sightings),
        "last_seen": max(item.captured_at for item in sightings)[:10],
        "image": f"images/{best.preview}",
        "image_author": best.author,
        "image_license": best.license,
        "image_source": best.page_url,
    }


def _review_page(machines: list[dict]) -> str:
    """List uncertain finds with pictures, the most likely ones first."""
    lines = [
        "# Uncertain finds", "",
        "Add the ID to [confirmed.txt](../../edit/main/review/confirmed.txt) or"
        " [rejected.txt](../../edit/main/review/rejected.txt). The next scan applies it.", "",
    ]
    if not machines:
        lines.append("Nothing to review.")
    for item in sorted(machines, key=lambda entry: -entry["score"])[:MAX_REVIEW_ENTRIES]:
        lines += [
            f"## `{item['id']}`", "",
            f"{item['score']:.0%} · [photo]({item['image_source']}) by {item['image_author']},"
            f" {item['image_license']}", "", f"![]({item['image']})", "",
        ]
    return "\n".join(lines) + "\n"


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
