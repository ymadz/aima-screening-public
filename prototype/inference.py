"""Research inference on explicitly supplied renderings, masks and fitted models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np
from PIL import Image

from experiments.fusion.dual_site_optimization import modeling
from src.local_color_features import color_features, convert_srgb, dng_preview
from src.local_eyelid_validation import validate_arrays
from prototype import runtime  # resolves the historical renderer's sibling imports
from src.render_local_annotation_tiffs import render_heic


@dataclass(frozen=True)
class Rendering:
    stored: np.ndarray
    profile: bytes

    def managed(self) -> np.ndarray:
        return convert_srgb(Image.fromarray(self.stored), self.profile)


def decode_original(source: Path) -> Rendering:
    """Use the two acquisition formats present in the study, at native resolution."""
    suffix = source.suffix.lower()
    if suffix == ".dng":
        stored, profile = dng_preview(source)
        return Rendering(stored, profile)
    if suffix in {".heic", ".heif"}:
        with TemporaryDirectory(prefix="aima-heic-") as work:
            image, _ = render_heic(source, Path(work))
            with image:
                return Rendering(np.asarray(image).copy(), image.info["icc_profile"])
    raise ValueError("Use the unmodified iPhone DNG or HEIC original for this replay.")


def eyelid_features(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return color_features(rgb, mask)["robust"][None, :]


def nail_features(
    rgb_srgb: np.ndarray, plate: np.ndarray, central: np.ndarray,
    canvas: Callable, embed: Callable,
) -> np.ndarray:
    validate_arrays(rgb_srgb, plate)
    tissue = validate_arrays(rgb_srgb, central)
    if np.any(tissue & (plate == 0)):
        raise ValueError("The reviewed central region extends outside the nail plate.")
    image, _ = canvas(rgb_srgb, central)
    embedding = embed(image[None, ...])
    if embedding.shape != (1, 576) or not np.isfinite(embedding).all():
        raise ValueError("Expected 576 finite MobileNetV3-Small features.")
    return embedding


@dataclass(frozen=True)
class Result:
    score: float
    threshold: float
    positive: bool


def decision(score: float, threshold: float) -> Result:
    if not np.isfinite(threshold) or not 0 <= score <= 1:
        raise ValueError("The checkpoint returned an invalid score or cutoff.")
    return Result(float(score), float(threshold), bool(score >= threshold))


def standalone_eyelid(model, robust18: np.ndarray) -> Result:
    return decision(model.predict_proba(robust18)[0, 1], 0.5)


def standalone_nail(model: dict, embedding: np.ndarray, threshold: float) -> Result:
    standardized = model["embedding_scaler"].transform(embedding)
    components = model["pca"].transform(standardized)
    features = model["scaler"].transform(components)
    return decision(model["classifier"].predict_proba(features)[0, 1], threshold)


def paired_fusion(model: dict, robust18: np.ndarray, embedding: np.ndarray, threshold: float) -> Result:
    if model["spec"]["id"] != "prob__e4__nail__geometric__raw__0.5" or model["calibrators"]:
        raise ValueError("Expected the raw matched E4/nail geometric-mean checkpoint.")
    scores = modeling.predict(model, {"eye": robust18, "nail": embedding}, np.array([0]))
    return decision(scores[0], threshold)
