"""Turn photos into flat views and pixel positions into compass bearings."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .providers import Photo

DEFAULT_FOV = 70.0
PANORAMA_FOV = 90.0
PANORAMA_VIEW_SIZE = 768
MACHINE_HEIGHT_M = 0.95  # Typical housing of a wall-mounted machine in Germany.


@dataclass(frozen=True)
class View:
    """A perspective image with its viewing direction."""

    image: Image.Image
    heading: float | None
    fov: float

    @property
    def focal_px(self) -> float:
        """Return the focal length in pixels."""
        return self.image.width / 2 / math.tan(math.radians(self.fov) / 2)

    def bearing(self, box: tuple[float, ...]) -> float | None:
        """Return the compass bearing to the center of a box."""
        if self.heading is None:
            return None
        offset = (box[0] + box[2]) / 2 - self.image.width / 2
        return (self.heading + math.degrees(math.atan(offset / self.focal_px))) % 360

    def distance(self, box: tuple[float, ...]) -> float:
        """Estimate the distance from the apparent height of a machine."""
        return MACHINE_HEIGHT_M * self.focal_px / max(1.0, box[3] - box[1])


def split_views(photo: Photo, image: Image.Image) -> Iterator[View]:
    """Yield the photo itself or four flat views of a panorama."""
    if not photo.is_panorama:
        yield View(image, photo.heading, photo.horizontal_fov or DEFAULT_FOV)
        return
    for yaw in range(0, 360, 90):
        heading = None if photo.heading is None else (photo.heading + yaw) % 360
        yield View(_flatten(image, yaw), heading, PANORAMA_FOV)


def _flatten(panorama: Image.Image, yaw: float) -> Image.Image:
    """Project a part of an equirectangular panorama onto a plane."""
    size, half = PANORAMA_VIEW_SIZE, PANORAMA_VIEW_SIZE / 2
    focal = half / math.tan(math.radians(PANORAMA_FOV) / 2)
    right, down = np.meshgrid(np.arange(size) - half, np.arange(size) - half)
    lon = np.arctan2(right, focal) + math.radians(yaw)
    lat = np.arctan2(-down, np.hypot(right, focal))
    x = ((lon / (2 * math.pi) + 0.5) * panorama.width).astype(int) % panorama.width
    y = np.clip((0.5 - lat / math.pi) * panorama.height, 0, panorama.height - 1).astype(int)
    return Image.fromarray(np.asarray(panorama)[y, x])
