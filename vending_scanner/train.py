"""Improve the classifier with reviewed machines."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import ROOT
from .detector import CLASSIFIER_PATH, MARGIN, Embedder, cut_out
from .publish import read_ids

_LOGGER = logging.getLogger(__name__)

EXAMPLES_PATH = ROOT / "training" / "examples.npz"
REGULARIZATION = 1 / 30


def run_train(data: Path, review: Path = ROOT / "review") -> None:
    """Combine the bundled examples with all reviewed sightings and fit the classifier."""
    bundled = np.load(EXAMPLES_PATH)
    vectors, labels = [bundled["vectors"].astype(np.float32)], [bundled["labels"]]
    embed = Embedder()
    for name, label in (("confirmed.txt", 1), ("rejected.txt", 0)):
        crops = list(_reviewed_crops(data, read_ids(review / name)))
        _LOGGER.info("%s: %d photos", name, len(crops))
        if crops:
            vectors.append(embed(crops))
            labels.append(np.full(len(crops), label))
    weights, bias = fit(np.concatenate(vectors), np.concatenate(labels))
    np.savez(CLASSIFIER_PATH, weights=weights, bias=bias)


def _reviewed_crops(data: Path, machine_ids: set[str]):
    for path in (data / "sightings").glob("*.json"):
        for machine_id, sightings in json.loads(path.read_text(encoding="utf-8")).items():
            if machine_id not in machine_ids:
                continue
            for sighting in sightings:
                with Image.open(data / "images" / sighting["preview"]) as file:
                    image = file.convert("RGB")
                size = (image.width, image.height) * 2
                box = tuple(value * length for value, length in zip(sighting["box"], size, strict=True))
                yield cut_out(image, box, MARGIN)[0]


def fit(vectors: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a class-balanced logistic regression."""
    inputs, targets = torch.tensor(vectors).double(), torch.tensor(labels).double()
    share = targets.mean()
    balance = torch.where(targets == 1, 0.5 / share, 0.5 / (1 - share))
    weights = torch.zeros(inputs.shape[1], dtype=torch.double, requires_grad=True)
    bias = torch.zeros((), dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=1000, line_search_fn="strong_wolfe")

    def loss() -> torch.Tensor:
        optimizer.zero_grad()
        errors = torch.nn.functional.binary_cross_entropy_with_logits(
            inputs @ weights + bias, targets, weight=balance, reduction="sum")
        total = errors + REGULARIZATION * weights.square().sum() / 2
        total.backward()
        return total

    optimizer.step(loss)
    return weights.detach().float().numpy(), float(bias)
