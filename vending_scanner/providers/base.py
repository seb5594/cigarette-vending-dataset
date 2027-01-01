"""Common photo model and HTTP handling for all providers."""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from ..geo import Cell

USER_AGENT = "cigarette-vending-dataset (https://github.com/seb5594/cigarette-vending-dataset)"
MAX_HOST_FAILURES = 5


class ProviderError(Exception):
    """A provider could not answer; the cell stays open for a later run."""


@dataclass(frozen=True)
class Photo:
    """One geotagged photo, independent of its source."""

    provider: str
    id: str
    lat: float
    lon: float
    heading: float | None
    horizontal_fov: float | None
    is_panorama: bool
    captured_at: datetime
    author: str
    license: str
    page_url: str
    download_url: str


class Provider(ABC):
    """Interface of a photo source."""

    def __init__(self) -> None:
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT
        self._host_failures: Counter[str] = Counter()
        retries = Retry(total=3, connect=1, backoff_factor=2, status_forcelist=(429, 502, 503, 504))
        self._session.mount("https://", HTTPAdapter(max_retries=retries, pool_maxsize=8))

    @abstractmethod
    def photos(self, cell: Cell) -> list[Photo]:
        """Return all photos taken inside a cell."""

    def download(self, photo: Photo) -> Image.Image:
        """Download a photo; its URL may expire, so call this soon after photos()."""
        host = urlsplit(photo.download_url).netloc
        if self._host_failures[host] >= MAX_HOST_FAILURES:
            raise ProviderError(f"{host} is skipped for the rest of this run")
        try:
            response = self._session.get(photo.download_url, timeout=60)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content)).convert("RGB")
            self._host_failures[host] = 0
            return image
        except (requests.RequestException, OSError) as error:
            self._host_failures[host] += 1
            raise ProviderError(f"{photo.provider} photo {photo.id}: {type(error).__name__}") from error

    def _get_json(self, url: str, **kwargs) -> dict:
        try:
            response = self._session.get(url, timeout=60, **kwargs)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            # Do not include the error text: it can contain the full request URL.
            raise ProviderError(f"{type(self).__name__}: {type(error).__name__}") from error
