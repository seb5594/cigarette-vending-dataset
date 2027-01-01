"""Scan open cells until the time budget is used up."""

from __future__ import annotations

import json
import logging
import time
import zlib
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date, timedelta
from itertools import islice
from pathlib import Path

from PIL import Image

from .config import Config
from .detector import Detector, cut_out
from .geo import Cell
from .locate import Sighting
from .places import load_places, scan_order
from .providers import Photo, Provider, ProviderError, create_providers
from .selection import select_photos
from .store import read_progress, write_progress
from .views import View, split_views

_LOGGER = logging.getLogger(__name__)

DOWNLOAD_THREADS = 4
PREVIEW_MARGIN = 1.2
PREVIEW_SIZE = (640, 640)


class Scanner:
    """Process cells and collect sightings below an output folder."""

    def __init__(self, config: Config, output: Path) -> None:
        self._config = config
        self._output = output
        self._providers = create_providers(config.providers)
        self._detector = Detector(config.review_score)
        (output / "images").mkdir(parents=True, exist_ok=True)

    def scan_cell(self, cell: Cell) -> tuple[list[Sighting], int]:
        """Return the sightings in a cell and the number of analyzed photos."""
        sightings: list[Sighting] = []
        analyzed = failed = 0
        for provider in self._providers:
            photos = select_photos(provider.photos(cell), self._config.max_photo_age_years,
                                   self._config.max_photos_per_cell)
            for photo, image in _download_ahead(provider, photos):
                if image is None:
                    failed += 1
                    continue
                analyzed += 1
                sightings += self._inspect(photo, image)
        if failed > analyzed:
            raise ProviderError(f"{failed} of {failed + analyzed} photos could not be downloaded")
        return sightings, analyzed

    def _inspect(self, photo: Photo, image: Image.Image) -> list[Sighting]:
        found = []
        for view_number, view in enumerate(split_views(photo, image)):
            for number, detection in enumerate(self._detector.detect(view.image)):
                name = f"{photo.provider}_{photo.id}_{view_number}{number}.jpg"
                found.append(Sighting(
                    provider=photo.provider, photo_id=photo.id,
                    lat=round(photo.lat, 7), lon=round(photo.lon, 7),
                    bearing=_rounded(view.bearing(detection.box)),
                    distance=round(view.distance(detection.box), 1),
                    score=round(detection.score, 3),
                    captured_at=photo.captured_at.isoformat(timespec="seconds"),
                    author=photo.author, license=photo.license, page_url=photo.page_url,
                    preview=name, box=self._save_preview(view, detection.box, name),
                ))
        return found

    def _save_preview(self, view: View, box: tuple, name: str) -> tuple:
        """Save the machine with its surroundings; return its relative position in the preview."""
        preview, area = cut_out(view.image, box, PREVIEW_MARGIN)
        width, height = area[2] - area[0], area[3] - area[1]
        preview.thumbnail(PREVIEW_SIZE)
        preview.save(self._output / "images" / name, quality=80, optimize=True)
        return tuple(round(value, 4) for value in (
            (box[0] - area[0]) / width, (box[1] - area[1]) / height,
            (box[2] - area[0]) / width, (box[3] - area[1]) / height))


def run_scan(config: Config, data: Path, output: Path, shard: int, minutes: float) -> None:
    """Work through this shard's open cells and write results after every cell."""
    deadline = time.monotonic() + minutes * 60
    scanner = Scanner(config, output)
    photos = machines = 0
    with (output / "sightings.jsonl").open("w", encoding="utf-8") as file:
        for country in config.countries:
            finished: dict[str, date] = {}
            for cell in open_cells(config, data, country, shard):
                if time.monotonic() >= deadline:
                    break
                try:
                    sightings, analyzed = scanner.scan_cell(cell)
                except ProviderError as error:
                    _LOGGER.warning("Cell %s is retried later: %s", cell.key, error)
                    continue
                file.writelines(json.dumps(item.as_dict()) + "\n" for item in sightings)
                finished[cell.key] = date.today()
                photos += analyzed
                machines += len(sightings)
                if analyzed:
                    _LOGGER.info("Cell %s: %d photos, %d sightings", cell.key, analyzed, len(sightings))
            write_progress(output / "progress" / f"{country}.csv", finished)
    _LOGGER.info("Finished: %d photos, %d sightings", photos, machines)


def open_cells(config: Config, data: Path, country: str, shard: int) -> Iterator[Cell]:
    """Yield this shard's cells that were never scanned or are due again."""
    progress = read_progress(data / "progress" / f"{country}.csv")
    due = date.today() - timedelta(days=config.rescan_after_days)
    for cell in _cells(config, country):
        mine = zlib.crc32(cell.key.encode()) % config.shards == shard
        if mine and progress.get(cell.key, date.min) <= due:
            yield cell


def _cells(config: Config, country: str) -> Iterator[Cell]:
    # Points carry no country, so they are only valid for the first one.
    points = config.first_points if country == config.countries[0] else []
    return scan_order(load_places(country), config.first_places, points)


def _download_ahead(
    provider: Provider, photos: list[Photo]
) -> Iterator[tuple[Photo, Image.Image | None]]:
    """Download a few photos in advance so that the detector never waits."""
    queue = iter(photos)
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        def submit(photo: Photo) -> tuple[Photo, Future]:
            return photo, pool.submit(provider.download, photo)

        pending = [submit(photo) for photo in islice(queue, DOWNLOAD_THREADS * 2)]
        while pending:
            photo, future = pending.pop(0)
            pending += [submit(item) for item in islice(queue, 1)]
            try:
                yield photo, future.result()
            except ProviderError as error:
                _LOGGER.debug("%s", error)
                yield photo, None


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 1)
