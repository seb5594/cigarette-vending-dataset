"""Sources of street-level photos whose licenses allow analysis and reuse."""

from __future__ import annotations

import os

from .base import Photo, Provider, ProviderError
from .mapillary import Mapillary
from .panoramax import Panoramax

__all__ = ["Photo", "Provider", "ProviderError", "create_providers"]


def create_providers(names: list[str]) -> list[Provider]:
    """Create the configured providers.

    A missing token is an error: cells scanned without Mapillary would count as finished.
    """
    providers: list[Provider] = []
    for name in names:
        if name == "panoramax":
            providers.append(Panoramax())
        elif name == "mapillary":
            token = os.environ.get("MAPILLARY_TOKEN")
            if not token:
                raise ValueError("MAPILLARY_TOKEN is missing; add it or remove mapillary from config.json")
            providers.append(Mapillary(token))
        else:
            raise ValueError(f"Unknown provider: {name}")
    if not providers:
        raise ValueError("No usable photo provider is configured")
    return providers
