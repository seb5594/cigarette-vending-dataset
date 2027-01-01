"""Build the scan order: inhabited places first, largest towns at the front."""

from __future__ import annotations

import csv
import io
import math
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import requests

from .geo import Cell, distance_m, move

GEONAMES_URL = "https://download.geonames.org/export/dump/{country}.zip"
CACHE = Path(".cache")


class Place(NamedTuple):
    """A populated place from GeoNames."""

    name: str
    lat: float
    lon: float
    population: int

    @property
    def radius_m(self) -> float:
        """Estimate the built-up radius; villages without a population still get 600 m."""
        return min(20_000, 600 + 6.5 * math.sqrt(self.population))


def load_places(country: str) -> list[Place]:
    """Download the GeoNames extract once and return its populated places."""
    archive = CACHE / f"{country}.zip"
    if not archive.exists():
        response = requests.get(GEONAMES_URL.format(country=country), timeout=120)
        response.raise_for_status()
        CACHE.mkdir(exist_ok=True)
        archive.write_bytes(response.content)
    with zipfile.ZipFile(archive) as bundle:
        return parse_places(bundle.read(f"{country}.txt").decode("utf-8"))


def parse_places(text: str) -> list[Place]:
    """Keep rows of feature class P (city, town, village)."""
    rows = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    return [
        Place(row[1], float(row[4]), float(row[5]), int(row[14] or 0))
        for row in rows if row[6] == "P"
    ]


def scan_order(
    places: list[Place], first_places: list[str], first_points: Iterable[list[float]] = ()
) -> Iterator[Cell]:
    """Yield every inhabited cell once: chosen points, chosen places, then by population."""
    preferred = {name: rank for rank, name in enumerate(first_places)}
    ranked = sorted(places, key=lambda p: (preferred.get(p.name, len(preferred)), -p.population))
    points = [Place("", lat, lon, 0) for lat, lon in first_points]
    seen: set[Cell] = set()
    for place in points + ranked:
        for cell in _cells_around(place):
            if cell not in seen:
                seen.add(cell)
                yield cell


def _cells_around(place: Place) -> list[Cell]:
    """Return the cells within the radius of a place, from the center outwards."""
    center = (place.lat, place.lon)
    north_east = Cell.at(*move(center, place.radius_m, place.radius_m))
    south_west = Cell.at(*move(center, -place.radius_m, -place.radius_m))
    nearby = []
    for x in range(south_west.x, north_east.x + 1):
        for y in range(north_east.y, south_west.y + 1):
            west, south, east, north = Cell(x, y).bbox
            gap = distance_m(center, ((south + north) / 2, (west + east) / 2))
            if gap <= place.radius_m:
                nearby.append((gap, Cell(x, y)))
    return [cell for _, cell in sorted(nearby)]
