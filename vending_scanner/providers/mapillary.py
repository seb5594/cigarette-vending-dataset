"""Mapillary API v4 (photos: CC BY-SA 4.0)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from ..geo import Cell
from .base import Photo, Provider, ProviderError

API_URL = "https://graph.mapillary.com/images"
PAGE_LIMIT = 2000
MAX_SPLITS = 3
FIELDS = ",".join((
    "id", "captured_at", "is_pano", "width", "height", "creator", "camera_parameters",
    "geometry", "computed_geometry", "compass_angle", "computed_compass_angle", "thumb_2048_url",
))

Bbox = tuple[float, float, float, float]


class Mapillary(Provider):
    """Search photos by area; positions corrected by Mapillary are preferred."""

    def __init__(self, token: str) -> None:
        super().__init__()
        self._session.headers["Authorization"] = f"OAuth {token}"

    def photos(self, cell: Cell) -> list[Photo]:
        """Return all photos taken inside a cell."""
        found = {item["id"]: item for item in self._search(cell.bbox, MAX_SPLITS)}
        photos = (parse_photo(item) for item in found.values())
        return [photo for photo in photos if photo]

    def _search(self, bbox: Bbox, splits_left: int) -> list[dict]:
        """Query an area and split it when it is too dense for one response."""
        params = {"bbox": ",".join(f"{value:.7f}" for value in bbox),
                  "fields": FIELDS, "limit": PAGE_LIMIT}
        try:
            items = self._get_json(API_URL, params=params).get("data", [])
        except ProviderError:
            if not splits_left:
                raise
            items = None
        if items is not None and (len(items) < PAGE_LIMIT or not splits_left):
            return items
        return [item for part in _quarters(bbox) for item in self._search(part, splits_left - 1)]


def _quarters(bbox: Bbox) -> list[Bbox]:
    west, south, east, north = bbox
    middle_lon, middle_lat = (west + east) / 2, (south + north) / 2
    return [
        (west, south, middle_lon, middle_lat), (middle_lon, south, east, middle_lat),
        (west, middle_lat, middle_lon, north), (middle_lon, middle_lat, east, north),
    ]


def parse_photo(item: dict) -> Photo | None:
    """Translate an API record; incomplete records are ignored."""
    geometry = item.get("computed_geometry") or item.get("geometry")
    if not (geometry and item.get("thumb_2048_url") and item.get("captured_at")):
        return None
    lon, lat = geometry["coordinates"][:2]
    return Photo(
        provider="mapillary", id=str(item["id"]), lat=lat, lon=lon,
        heading=item.get("computed_compass_angle", item.get("compass_angle")),
        horizontal_fov=_horizontal_fov(item), is_panorama=bool(item.get("is_pano")),
        captured_at=datetime.fromtimestamp(item["captured_at"] / 1000, UTC),
        author=(item.get("creator") or {}).get("username", "Mapillary contributor"),
        license="CC-BY-SA-4.0",
        page_url=f"https://www.mapillary.com/app/?pKey={item['id']}",
        download_url=item["thumb_2048_url"],
    )


def _horizontal_fov(item: dict) -> float | None:
    """Derive the field of view; Mapillary normalizes the focal length by the longer side."""
    focal = (item.get("camera_parameters") or [0])[0]
    width, height = item.get("width"), item.get("height")
    if not (focal and width and height):
        return None
    return math.degrees(2 * math.atan(width / max(width, height) / 2 / focal))
