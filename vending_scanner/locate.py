"""Estimate where a machine stands from one or more sightings."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .geo import move, offset_m

GPS_ERROR_M = 4.0
UNKNOWN_DIRECTION_ERROR_M = 10.0


@dataclass(frozen=True)
class Sighting:
    """One machine seen in one photo."""

    provider: str
    photo_id: str
    lat: float
    lon: float
    bearing: float | None
    distance: float
    score: float
    captured_at: str
    author: str
    license: str
    page_url: str
    preview: str
    box: tuple[float, float, float, float]

    def as_dict(self) -> dict:
        """Return a JSON-compatible record."""
        return asdict(self)


def locate(sightings: list[Sighting]) -> tuple[float, float]:
    """Fuse sightings by uncertainty: direction is accurate, distance is a rough estimate.

    Several viewpoints therefore behave like a triangulation.
    """
    origin = (sightings[0].lat, sightings[0].lon)
    information, weighted = np.zeros((2, 2)), np.zeros(2)
    for sighting in sightings:
        position, covariance = _estimate(origin, sighting)
        inverse = np.linalg.inv(covariance)
        information += inverse
        weighted += inverse @ position
    east, north = np.linalg.solve(information, weighted)
    return move(origin, float(east), float(north))


def _estimate(origin: tuple[float, float], sighting: Sighting) -> tuple[np.ndarray, np.ndarray]:
    camera = np.array(offset_m(origin, (sighting.lat, sighting.lon)))
    if sighting.bearing is None:
        return camera, np.eye(2) * UNKNOWN_DIRECTION_ERROR_M**2
    angle = math.radians(sighting.bearing)
    along = np.array([math.sin(angle), math.cos(angle)])
    across = np.array([along[1], -along[0]])
    along_error, across_error = 0.35 * sighting.distance, 0.06 * sighting.distance
    covariance = (np.outer(along, along) * along_error**2
                  + np.outer(across, across) * across_error**2
                  + np.eye(2) * GPS_ERROR_M**2)
    return camera + along * sighting.distance, covariance
