"""Panoramax meta catalog (open licenses stated per photo; no API key)."""

from __future__ import annotations

from datetime import UTC, datetime

from ..geo import Cell
from .base import Photo, Provider

API_URL = "https://api.panoramax.xyz/api/search"
PAGE_LIMIT = 1000


class Panoramax(Provider):
    """Search the public federation of Panoramax servers."""

    def photos(self, cell: Cell) -> list[Photo]:
        """Return all photos taken inside a cell."""
        params = {"bbox": ",".join(f"{value:.7f}" for value in cell.bbox), "limit": PAGE_LIMIT}
        items = self._get_json(API_URL, params=params).get("features", [])
        photos = (parse_photo(item) for item in items)
        return [photo for photo in photos if photo]


def parse_photo(item: dict) -> Photo | None:
    """Translate a STAC item; incomplete records are ignored."""
    properties, assets = item.get("properties", {}), item.get("assets", {})
    if "sd" not in assets or not properties.get("datetime") or not item.get("geometry"):
        return None
    lon, lat = item["geometry"]["coordinates"][:2]
    fov = (properties.get("pers:interior_orientation") or {}).get("field_of_view")
    captured_at = datetime.fromisoformat(properties["datetime"])
    if captured_at.tzinfo is None:
        captured_at = captured_at.replace(tzinfo=UTC)
    author = next((provider["name"] for provider in item.get("providers", [])
                   if "producer" in provider.get("roles", [])), "Panoramax contributor")
    return Photo(
        provider="panoramax", id=item["id"], lat=lat, lon=lon,
        heading=properties.get("view:azimuth"), horizontal_fov=None if fov == 360 else fov,
        is_panorama=fov == 360, captured_at=captured_at, author=author,
        license=properties.get("license", "see source"),
        page_url=f"https://api.panoramax.xyz/?focus=pic&pic={item['id']}",
        download_url=assets["sd"]["href"],
    )
