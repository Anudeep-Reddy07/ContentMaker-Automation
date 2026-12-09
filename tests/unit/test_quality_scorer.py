"""Technical quality and vertical-crop composition tests."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from vision.quality_scorer import assess_array, assess_image


def test_sharp_image_scores_above_blurred(sharp_image, blurred_image):
    sharp = assess_image(sharp_image)
    blurred = assess_image(blurred_image)
    assert sharp.quality_score > blurred.quality_score
    assert sharp.components["sharpness"] > blurred.components["sharpness"]


def test_scores_are_within_unit_interval(sharp_image):
    assessment = assess_image(sharp_image)
    assert 0.0 <= assessment.quality_score <= 1.0
    assert 0.0 <= assessment.composition_score <= 1.0


def test_landscape_image_has_positive_crop_retention(sharp_image):
    assessment = assess_image(sharp_image)
    assert assessment.components["vertical_crop_retention"] > 0.1


def test_dark_image_penalised_on_exposure():
    dark = np.full((480, 640, 3), 2, dtype=np.uint8)
    assessment = assess_array(dark)
    assert assessment.components["exposure"] < 0.6


def test_flat_image_low_contrast():
    flat = np.full((480, 640, 3), 120, dtype=np.uint8)
    assessment = assess_array(flat)
    assert assessment.components["contrast"] < 0.1


def test_centred_subject_improves_composition(tmp_path):
    from PIL import ImageDraw

    centred = Image.new("RGB", (1280, 720), (20, 20, 20))
    draw = ImageDraw.Draw(centred)
    draw.ellipse([540, 260, 780, 460], fill=(240, 240, 240))
    centred_path = tmp_path / "centred.png"
    centred.save(centred_path)

    edge = Image.new("RGB", (1280, 720), (20, 20, 20))
    draw = ImageDraw.Draw(edge)
    draw.ellipse([20, 20, 140, 120], fill=(240, 240, 240))
    edge_path = tmp_path / "edge.png"
    edge.save(edge_path)

    assert (
        assess_image(centred_path).components["centredness"]
        > assess_image(edge_path).components["centredness"]
    )


def test_blurred_quality_is_not_sharp(config, blurred_image):
    assessment = assess_image(blurred_image)
    # Deterministic assertion: a fully blurred frame must not look sharp.
    assert assessment.components["sharpness"] < 0.5


def test_gaussian_blur_reduces_sharpness(tmp_path):
    image = Image.new("RGB", (800, 600), (90, 90, 90))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for x in range(0, 800, 25):
        draw.line([(x, 0), (x, 600)], fill=(250, 250, 250), width=6)
    original = tmp_path / "orig.png"
    image.save(original)
    blurred = tmp_path / "blur.png"
    image.filter(ImageFilter.GaussianBlur(radius=8)).save(blurred)

    assert (
        assess_image(original).components["sharpness"]
        > assess_image(blurred).components["sharpness"]
    )
