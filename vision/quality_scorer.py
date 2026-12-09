"""Technical quality and vertical-crop composition scoring.

Quality is measured from the actual pixels: sharpness (Laplacian variance),
exposure clipping, contrast and resolution. Composition estimates how well the
frame survives a 9:16 vertical crop and how centred its visual energy is.

Landscape media is not penalised for being landscape; it is penalised when a
vertical crop would destroy the content.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from core.exceptions import MediaValidationError

ANALYSIS_MAX_DIM = 512
TARGET_VERTICAL_RATIO = 9 / 16


@dataclass
class QualityAssessment:
    quality_score: float
    composition_score: float
    components: dict[str, float] = field(default_factory=dict)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _resize_for_analysis(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape[:2]
    longest = max(height, width)
    if longest <= ANALYSIS_MAX_DIM:
        return gray
    scale = ANALYSIS_MAX_DIM / longest
    return cv2.resize(
        gray,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def assess_array(image: np.ndarray) -> QualityAssessment:
    if image is None or image.size == 0:
        raise MediaValidationError("empty image for quality assessment")
    gray = _resize_for_analysis(_to_gray(image))
    height, width = gray.shape[:2]
    if height < 8 or width < 8:
        raise MediaValidationError("image is too small for quality assessment")

    # Sharpness: Laplacian variance, log-scaled onto 0..1.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(laplacian.var())
    sharpness = min(1.0, math.log1p(variance) / math.log1p(800.0))

    # Exposure: penalise clipping at both ends and heavily skewed brightness.
    mean = float(gray.mean())
    clipped = float((gray <= 2).mean() + (gray >= 253).mean())
    clipping_penalty = max(0.0, 1.0 - 3.0 * clipped)
    if mean < 45:
        balance = max(0.0, 1.0 - (45 - mean) / 45)
    elif mean > 210:
        balance = max(0.0, 1.0 - (mean - 210) / 45)
    else:
        balance = 1.0
    exposure = float(np.clip(clipping_penalty * (0.4 + 0.6 * balance), 0.0, 1.0))

    contrast = float(np.clip(float(gray.std()) / 60.0, 0.0, 1.0))
    resolution = float(np.clip(math.sqrt((width * height) / (1280 * 720)), 0.0, 1.0))

    quality = 0.40 * sharpness + 0.25 * exposure + 0.20 * contrast + 0.15 * resolution

    # Composition: edge-energy centroid + vertical crop retention.
    edges = cv2.Canny(gray, 50, 150).astype(np.float32)
    total_energy = float(edges.sum())
    if total_energy <= 0:
        centred = 0.5
        retention = 0.5
    else:
        ys, xs = np.nonzero(edges)
        weights = edges[ys, xs]
        cx = float((xs * weights).sum() / total_energy)
        cy = float((ys * weights).sum() / total_energy)
        centre_x, centre_y = width / 2.0, height / 2.0
        diagonal = math.hypot(width, height) / 2.0
        distance = math.hypot(cx - centre_x, cy - centre_y) / diagonal
        centred = float(np.clip(1.0 - distance, 0.0, 1.0))

        if width / height >= TARGET_VERTICAL_RATIO:
            crop_width = round(height * TARGET_VERTICAL_RATIO)
            left = max(0, (width - crop_width) // 2)
            crop_energy = float(edges[:, left : left + crop_width].sum())
        else:
            crop_height = round(width / TARGET_VERTICAL_RATIO)
            top = max(0, (height - crop_height) // 2)
            crop_energy = float(edges[top : top + crop_height, :].sum())
        retention = float(np.clip(crop_energy / total_energy, 0.0, 1.0))

    composition = 0.55 * centred + 0.45 * retention

    return QualityAssessment(
        quality_score=round(float(np.clip(quality, 0.0, 1.0)), 4),
        composition_score=round(float(np.clip(composition, 0.0, 1.0)), 4),
        components={
            "sharpness": round(sharpness, 4),
            "exposure": round(exposure, 4),
            "contrast": round(contrast, 4),
            "resolution": round(resolution, 4),
            "centredness": round(centred, 4),
            "vertical_crop_retention": round(retention, 4),
            "laplacian_variance": round(variance, 2),
        },
    )


def assess_image(path: Path | str) -> QualityAssessment:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise MediaValidationError(f"OpenCV could not decode {path}")
    return assess_array(image)
