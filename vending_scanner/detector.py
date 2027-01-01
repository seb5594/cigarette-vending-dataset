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

PROPOSAL_MODEL = "omlab/omdet-turbo-swin-tiny-hf"
EMBEDDING_MODEL = "google/siglip2-base-patch16-224"
PROMPT = "cigarette vending machine"
MIN_PROPOSAL_SCORE = 0.1
MAX_PROPOSALS = 4
MARGIN = 0.1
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
        self._model = SiglipVisionModel.from_pretrained(EMBEDDING_MODEL).eval()

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """Return one row per image."""
        vectors = self._model(**self._processor(images=images, return_tensors="pt")).pooler_output
        return torch.nn.functional.normalize(vectors, dim=-1).numpy()


class Detector:
    """Find cigarette vending machines in a flat view."""

    def __init__(self, min_score: float, classifier: Path = CLASSIFIER_PATH) -> None:
        self._min_score = min_score
        self._processor = AutoProcessor.from_pretrained(PROPOSAL_MODEL)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(PROPOSAL_MODEL).eval()
        self._embed = Embedder()
        weights = np.load(classifier)
        self._weights, self._bias = weights["weights"], float(weights["bias"])

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return all accepted machines."""
        boxes = self._propose(image)
        if not boxes:
            return []
        vectors = self._embed([cut_out(image, box, MARGIN)[0] for box in boxes])
        scores = 1 / (1 + np.exp(-(vectors @ self._weights + self._bias)))
        return [Detection(box, float(score)) for box, score in zip(boxes, scores, strict=True)
                if score >= self._min_score]

    @torch.inference_mode()
    def _propose(self, image: Image.Image) -> list[Box]:
        labels = [[PROMPT]]
        inputs = self._processor(images=image, text=labels, return_tensors="pt")
        result = self._processor.post_process_grounded_object_detection(
            self._model(**inputs), text_labels=labels, target_sizes=[image.size[::-1]],
            threshold=MIN_PROPOSAL_SCORE, nms_threshold=0.5,
        )[0]
        order = result["scores"].argsort(descending=True)[:MAX_PROPOSALS]
        boxes = [tuple(box) for box in result["boxes"][order].tolist()]
        return [box for box in boxes if box[2] - box[0] >= 8 and box[3] - box[1] >= 8]
