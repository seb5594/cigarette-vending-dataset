"""Small geometry helpers: map cells, distances and bearings."""

from __future__ import annotations

import math
from typing import NamedTuple

CELL_ZOOM = 16  # Roughly 380 m wide in Germany: a short, resumable unit of work.
METERS_PER_DEGREE = 111_320


class Cell(NamedTuple):
    """One Web Mercator tile used as the unit of scanning."""

    x: int
    y: int

    @classmethod
    def at(cls, lat: float, lon: float) -> Cell:
        """Return the cell that contains a coordinate."""
        size = 1 << CELL_ZOOM
        mercator = math.asinh(math.tan(math.radians(lat))) / math.pi
        return cls(int((lon + 180) / 360 * size), int((1 - mercator) / 2 * size))

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Return west, south, east, north."""
        west, north = _corner(self.x, self.y)
        east, south = _corner(self.x + 1, self.y + 1)
        return west, south, east, north

    @property
    def key(self) -> str:
        """Return a compact identifier for the progress file."""
        return f"{self.x}/{self.y}"


def _corner(x: int, y: int) -> tuple[float, float]:
    size = 1 << CELL_ZOOM
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / size))))
    return x / size * 360 - 180, lat


def offset_m(origin: tuple[float, float], point: tuple[float, float]) -> tuple[float, float]:
    """Return the east and north offset in meters between two (lat, lon) points."""
    east = (point[1] - origin[1]) * METERS_PER_DEGREE * math.cos(math.radians(origin[0]))
    return east, (point[0] - origin[0]) * METERS_PER_DEGREE


def move(origin: tuple[float, float], east: float, north: float) -> tuple[float, float]:
    """Shift a (lat, lon) point by meters."""
    lon_scale = METERS_PER_DEGREE * math.cos(math.radians(origin[0]))
    return origin[0] + north / METERS_PER_DEGREE, origin[1] + east / lon_scale


def distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Return the distance between two nearby points."""
    return math.hypot(*offset_m(a, b))
