"""Two-stage detection: propose boxes, then classify each cut-out."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SiglipVisionModel,
)

from .config import ROOT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROPOSAL_MODEL = "omlab/omdet-turbo-swin-tiny-hf"
EMBEDDING_MODEL = "google/siglip2-base-patch16-224"
PROMPT = "cigarette vending machine"
MIN_PROPOSAL_SCORE = 0.1
MAX_PROPOSALS = 4
MARGIN = 0.1
TILE_MIN_WIDTH = 1200
TILE_SHARE = 0.56  # The overlap keeps machines in the middle of a photo in one piece.
DUPLICATE_OVERLAP = 0.5
CLASSIFIER_PATH = ROOT / "training" / "classifier.npz"

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    """A machine in pixel coordinates of its view."""

    box: Box
    score: float


def cut_out(image: Image.Image, box: Box, margin: float) -> tuple[Image.Image, Box]:
    """Crop a box with a relative margin and return the area actually used."""
    pad_x, pad_y = (box[2] - box[0]) * margin, (box[3] - box[1]) * margin
    area = (max(0, box[0] - pad_x), max(0, box[1] - pad_y),
            min(image.width, box[2] + pad_x), min(image.height, box[3] + pad_y))
    return image.crop(area), area


class Embedder:
    """Describe image cut-outs as normalized vectors."""

    def __init__(self) -> None:
        self._processor = AutoImageProcessor.from_pretrained(EMBEDDING_MODEL)
        self._model = SiglipVisionModel.from_pretrained(EMBEDDING_MODEL).to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """Return one row per image."""
        inputs = self._processor(images=images, return_tensors="pt").to(DEVICE)
        vectors = self._model(**inputs).pooler_output
        return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


class Detector:
    """Find cigarette vending machines in a flat view."""

    def __init__(self, min_score: float, classifier: Path = CLASSIFIER_PATH) -> None:
        self._min_score = min_score
        self._processor = AutoProcessor.from_pretrained(PROPOSAL_MODEL)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(PROPOSAL_MODEL)
        self._model = model.to(DEVICE).eval()
        self._embed = Embedder()
        weights = np.load(classifier)
        self._weights, self._bias = weights["weights"], float(weights["bias"])

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return all accepted machines; large photos are examined in two halves."""
        found = [
            Detection((box[0] + left, box[1], box[2] + left, box[3]), score)
            for tile, left in split_tiles(image)
            for box, score in self._classify(tile)
        ]
        return without_duplicates(found)

    def _classify(self, image: Image.Image) -> list[tuple[Box, float]]:
        boxes = self._propose(image)
        if not boxes:
            return []
        vectors = self._embed([cut_out(image, box, MARGIN)[0] for box in boxes])
        scores = 1 / (1 + np.exp(-(vectors @ self._weights + self._bias)))
        return [(box, float(score)) for box, score in zip(boxes, scores, strict=True)
                if score >= self._min_score]

    @torch.inference_mode()
    def _propose(self, image: Image.Image) -> list[Box]:
        labels = [[PROMPT]]
        inputs = self._processor(images=image, text=labels, return_tensors="pt").to(DEVICE)
        result = self._processor.post_process_grounded_object_detection(
            self._model(**inputs), text_labels=labels, target_sizes=[image.size[::-1]],
            threshold=MIN_PROPOSAL_SCORE, nms_threshold=0.5,
        )[0]
        order = result["scores"].argsort(descending=True)[:MAX_PROPOSALS]
        boxes = [tuple(box) for box in result["boxes"][order].tolist()]
        return [box for box in boxes if box[2] - box[0] >= 8 and box[3] - box[1] >= 8]


def split_tiles(image: Image.Image) -> list[tuple[Image.Image, int]]:
    """Return image parts with their left edge.

    The model shrinks its input to 640 pixels, so small machines would vanish in a large photo.
    """
    if image.width < TILE_MIN_WIDTH or image.width <= image.height:
        return [(image, 0)]
    width = round(image.width * TILE_SHARE)
    return [(image.crop((left, 0, left + width, image.height)), left)
            for left in (0, image.width - width)]


def without_duplicates(detections: list[Detection]) -> list[Detection]:
    """Keep the best detection where boxes cover each other, as in the tile overlap."""
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda item: item.score, reverse=True):
        if all(_overlap(candidate.box, other.box) < DUPLICATE_OVERLAP for other in kept):
            kept.append(candidate)
    return kept


def _overlap(a: Box, b: Box) -> float:
    """Return the shared area relative to the smaller box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b))
