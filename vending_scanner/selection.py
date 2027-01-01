"""Skip redundant photos: computing time is the scarcest resource."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta

from .geo import METERS_PER_DEGREE, move
from .providers import Photo

SPACING_M = 12
STREET_SECTION_M = 30
HEADING_SECTORS = 8


def select_photos(photos: list[Photo], max_age_years: int, limit: int) -> list[Photo]:
    """Keep the newest photo per viewpoint and spread the limit over all streets.

    Without spreading, the newest drive through a single street could use up the whole limit.
    """
    oldest = datetime.now(UTC) - timedelta(days=365 * max_age_years)
    newest: dict[tuple, Photo] = {}
    for photo in sorted(photos, key=lambda item: item.captured_at):
        if photo.captured_at >= oldest:
            newest[_viewpoint(photo)] = photo
    recent = sorted(newest.values(), key=lambda item: item.captured_at, reverse=True)
    taken: Counter[tuple] = Counter()
    ranked = []
    for photo in recent:
        section = _viewpoint(photo, STREET_SECTION_M)
        ranked.append((taken[section], photo))
        taken[section] += 1
    # Every street section and direction gets its first photo before any gets a second one.
    ranked.sort(key=lambda item: item[0])
    return [photo for _, photo in ranked[:limit]]


def _viewpoint(photo: Photo, spacing: float = SPACING_M) -> tuple:
    # The rounded latitude keeps the grid columns aligned within a cell.
    _, lon_step = move((round(photo.lat, 1), 0.0), spacing, 0)
    position = (round(photo.lat * METERS_PER_DEGREE / spacing), round(photo.lon / lon_step))
    if photo.is_panorama:
        return (*position, "panorama")
    if photo.heading is None:
        return (*position, photo.id)  # Direction unknown: do not treat it as redundant.
    return (*position, int(photo.heading % 360 / (360 / HEADING_SECTORS)))
