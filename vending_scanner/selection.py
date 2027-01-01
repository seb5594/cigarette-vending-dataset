"""Skip redundant photos: computing time is the scarcest resource."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from .geo import METERS_PER_DEGREE, move
from .providers import Photo

SPACING_M = 12
HEADING_SECTORS = 8


def select_photos(photos: list[Photo], max_age_years: int, limit: int) -> list[Photo]:
    """Keep the newest photo per position and viewing direction."""
    oldest = datetime.now(UTC) - timedelta(days=365 * max_age_years)
    newest: dict[tuple, Photo] = {}
    for photo in sorted(photos, key=lambda item: item.captured_at):
        if photo.captured_at >= oldest:
            newest[_viewpoint(photo)] = photo
    return sorted(newest.values(), key=lambda item: item.captured_at, reverse=True)[:limit]


def _viewpoint(photo: Photo) -> tuple:
    _, lon_step = move((photo.lat, 0.0), SPACING_M, 0)
    position = (round(photo.lat * METERS_PER_DEGREE / SPACING_M), round(photo.lon / lon_step))
    if photo.is_panorama:
        return (*position, "panorama")
    if photo.heading is None:
        return (*position, photo.id)  # Direction unknown: do not treat it as redundant.
    return (*position, int(photo.heading % 360 / (360 / HEADING_SECTORS)))
