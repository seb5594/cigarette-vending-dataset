"""Show what the detector sees on all photos of a known location."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from PIL import Image, ImageDraw

from .config import Config
from .detector import Detection, Detector
from .geo import Cell, distance_m, move, offset_m
from .providers import Photo, Provider, ProviderError, create_providers
from .selection import select_photos
from .views import View, split_views

_LOGGER = logging.getLogger(__name__)

RADIUS_M = 35
MAX_PHOTOS = 40
DIRECTION_TOLERANCE = 10
TILE_SIZE = (480, 360)
COLUMNS = 4
CAPTION_HEIGHT = 24

Point = tuple[float, float]


def parse_points(text: str) -> list[Point]:
    """Read 'lat,lon; lat,lon'."""
    return [tuple(float(value) for value in part.split(",")) for part in text.split(";") if part.strip()]


def run_check(config: Config, points: list[Point], output: Path) -> None:
    """Write one contact sheet and one JSON report per location."""
    output.mkdir(parents=True, exist_ok=True)
    providers = create_providers(config.providers)
    detector = Detector(min_score=0)
    for point in points:
        name = f"{point[0]:.5f}_{point[1]:.5f}"
        report, tiles = [], []
        for provider in providers:
            for photo, is_selected in _photos_of(provider, point, config)[:MAX_PHOTOS]:
                try:
                    image = provider.download(photo)
                except ProviderError as error:
                    _LOGGER.warning("%s", error)
                    continue
                view = _facing_view(photo, image, point)
                detections = detector.detect(view.image)
                best = max((item.score for item in detections), default=0.0)
                report.append({
                    "photo": photo.page_url, "author": photo.author, "license": photo.license,
                    "captured_at": photo.captured_at.isoformat(), "scanned": is_selected,
                    "distance": round(distance_m(point, (photo.lat, photo.lon)), 1), "score": round(best, 3),
                })
                tiles.append(_draw(view, detections, f"{len(tiles) + 1}  {best:.2f}"
                                   f"  {photo.captured_at:%Y-%m}{'' if is_selected else '  not scanned'}"))
        (output / f"{name}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), "utf-8")
        if tiles:
            _contact_sheet(tiles).save(output / f"{name}.jpg", quality=85)
        _LOGGER.info("%s: %d photos, best score %.2f", name, len(report),
                     max((item["score"] for item in report), default=0))


def _photos_of(provider: Provider, point: Point, config: Config) -> list[tuple[Photo, bool]]:
    """Return photos that look at the point, nearest first, and whether a scan would use them."""
    corners = [move(point, east, north) for east in (-RADIUS_M, RADIUS_M) for north in (-RADIUS_M, RADIUS_M)]
    found = []
    for cell in {Cell.at(*corner) for corner in corners}:
        photos = provider.photos(cell)
        selected = {photo.id for photo in select_photos(
            photos, config.max_photo_age_years, config.max_photos_per_cell)}
        found += [(photo, photo.id in selected) for photo in photos if _looks_at(photo, point)]
    return sorted(found, key=lambda item: distance_m(point, (item[0].lat, item[0].lon)))


def _bearing(photo: Photo, point: Point) -> float:
    east, north = offset_m((photo.lat, photo.lon), point)
    return math.degrees(math.atan2(east, north)) % 360


def _angle_between(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def _looks_at(photo: Photo, point: Point) -> bool:
    if distance_m(point, (photo.lat, photo.lon)) > RADIUS_M:
        return False
    if photo.is_panorama or photo.heading is None:
        return True
    limit = (photo.horizontal_fov or 70) / 2 + DIRECTION_TOLERANCE
    return _angle_between(photo.heading, _bearing(photo, point)) <= limit


def _facing_view(photo: Photo, image: Image.Image, point: Point) -> View:
    views = list(split_views(photo, image))
    return min(views, key=lambda view: _angle_between(view.heading or 0, _bearing(photo, point)))


def _draw(view: View, detections: list[Detection], caption: str) -> Image.Image:
    image = view.image.copy()
    line = max(2, image.width // 300)
    draw = ImageDraw.Draw(image)
    for item in detections:
        if item.score >= 0.05:
            draw.rectangle(item.box, outline="red", width=line)
    image.thumbnail(TILE_SIZE)
    tile = Image.new("RGB", (TILE_SIZE[0], TILE_SIZE[1] + CAPTION_HEIGHT), "black")
    tile.paste(image, (0, CAPTION_HEIGHT))
    ImageDraw.Draw(tile).text((4, 3), caption, fill="white", font_size=16)
    return tile


def _contact_sheet(tiles: list[Image.Image]) -> Image.Image:
    width, height = tiles[0].size
    rows = math.ceil(len(tiles) / COLUMNS)
    sheet = Image.new("RGB", (COLUMNS * width, rows * height), "black")
    for number, tile in enumerate(tiles):
        sheet.paste(tile, (number % COLUMNS * width, number // COLUMNS * height))
    return sheet
