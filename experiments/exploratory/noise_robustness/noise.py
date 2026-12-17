"""Deterministic tissue-only RGB stressors; arrays in gamma-encoded [0, 1]."""
from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

LEVELS = {"gaussian": [0., .005, .01, .02], "blur": [0., .3, .5, .7],
          "jpeg": [None, 95, 90, 85]}


def validate(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2]
            or not np.issubdtype(rgb.dtype, np.floating)
            or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1))
            or not np.isin(mask, [0, 1, 255]).all()):
        raise ValueError("Expected finite floating RGB [0,1] and aligned binary mask")
    chosen = mask > 0
    if not chosen.any():
        raise ValueError("Empty tissue mask")
    return chosen


def apply(rgb: np.ndarray, mask: np.ndarray, kind: str, amount: float | int | None,
          seed: int | None = None) -> np.ndarray:
    """Keep shape, geometry, background and source array unchanged.

    Gaussian: independent zero-mean RGB sensor proxy with clipping.
    Blur: normalized Gaussian convolution excludes non-tissue support.
    JPEG: 4:4:4 codec with nearest valid tissue extension, then restore outside.
    Clean JPEG returns the original float values without a codec/uint8 roundtrip.
    ICC management is the caller's responsibility; no profile relabeling occurs.
    """
    chosen = validate(rgb, mask)
    if kind not in LEVELS:
        raise ValueError(f"Unknown transformation {kind}")
    result = rgb.copy()
    if amount is None and kind == "jpeg" or amount == 0 and kind != "jpeg":
        return result
    if kind == "gaussian":
        if amount is None or not np.isfinite(amount) or amount < 0:
            raise ValueError("Gaussian standard deviation must be nonnegative")
        delta = np.random.default_rng(seed).normal(0, amount, (chosen.sum(), 3))
        result[chosen] = np.clip(rgb[chosen] + delta, 0, 1)
    elif kind == "blur":
        if amount is None or not np.isfinite(amount) or amount <= 0:
            raise ValueError("Blur sigma must be positive")
        alpha = chosen.astype(np.float64)
        support = cv2.GaussianBlur(alpha, (0, 0), float(amount), borderType=cv2.BORDER_REFLECT_101)
        numerator = cv2.GaussianBlur(rgb.astype(np.float64) * alpha[:, :, None], (0, 0),
                                     float(amount), borderType=cv2.BORDER_REFLECT_101)
        result[chosen] = np.clip(numerator[chosen] / support[chosen, None], 0, 1)
    else:
        if not isinstance(amount, (int, np.integer)) or not 1 <= amount <= 100:
            raise ValueError("JPEG quality must be an integer in [1,100]")
        # Codec blocks and chroma must never see artificial masked RGB.
        if chosen.all():
            extended = rgb
        else:
            nearest = distance_transform_edt(~chosen, return_distances=False, return_indices=True)
            extended = rgb[tuple(nearest)]
        encoded = BytesIO()
        Image.fromarray(np.rint(extended * 255).astype(np.uint8)).save(
            encoded, format="JPEG", quality=int(amount), subsampling=0, optimize=False)
        encoded.seek(0)
        with Image.open(encoded) as image:
            decoded = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.
        result[chosen] = decoded[chosen]
    return result


def patient_seed(seed: int, subject: str, branch: str, kind: str) -> int:
    """Stable across ordering, Python hash randomization and process restarts."""
    import hashlib
    value = f"{seed}|{subject}|{branch}|{kind}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")
