"""Validated native color helpers reused verbatim for nail Hb E1.

Functions/constants below retain their original Exp3/Exp4 definitions. E1 uses
only color_features(...)["robust"] (18 values); other returned configurations
are historical helper compatibility and are never E1 predictors or ablations.
Origins and exact function equivalence are recorded before E1 training.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms

from .local_eyelid_classifier import FEATURES, extract_masked_lab
from .local_eyelid_validation import load_manual_pair, validate_arrays

def convert_srgb(image: Image.Image, profile: bytes | None) -> np.ndarray:
    """Apply an actual ICC transform when available, never merely relabel pixels."""
    rgb = image.convert("RGB")
    if profile:
        rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                       ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
    return np.asarray(rgb, dtype=np.uint8).copy()


def dng_preview(source: Path) -> tuple[np.ndarray, bytes]:
    with tifffile.TiffFile(source) as dng:
        page = dng.pages[0]
        if len(page.dataoffsets) != 1 or str(page.compression) != "COMPRESSION.JPEG":
            raise ValueError("DNG lacks validated single JPEG preview")
        offset, length = page.dataoffsets[0], page.databytecounts[0]
        orientation = int(page.tags["Orientation"].value)
    with source.open("rb") as handle:
        handle.seek(offset)
        jpeg = handle.read(length)
    with Image.open(io.BytesIO(jpeg)) as image:
        profile = image.info.get("icc_profile")
        if not profile or orientation not in {1, 3, 6, 8}:
            raise ValueError("DNG preview color/orientation unknown")
        rgb = image.convert("RGB")
        rotations = {3: Image.Transpose.ROTATE_180, 6: Image.Transpose.ROTATE_270, 8: Image.Transpose.ROTATE_90}
        if orientation in rotations:
            rgb = rgb.transpose(rotations[orientation])
        return np.asarray(rgb).copy(), profile


def local_pixels(root: Path, row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    image_path, mask_path = root / row["annotation_image_path"], root / row["mask_path"]
    pixels, mask = load_manual_pair(image_path, mask_path)
    with Image.open(image_path) as image:
        profile = image.info.get("icc_profile")
    if not profile:
        raise ValueError("Local annotation lacks recorded ICC profile")
    policy = "stored_annotation_icc_to_srgb"
    source = root / row["source_image_path"]
    if source.suffix.lower() == ".dng":
        preview, preview_profile = dng_preview(source)
        if np.array_equal(pixels, preview):
            profile = preview_profile
            policy = "pixel_identical_original_dng_preview_icc_to_srgb"
    description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))).strip()
    managed = convert_srgb(Image.fromarray(pixels), profile)
    return managed, mask, {"color_policy": policy, "input_profile": description,
                           "effective_profile_sha256": hashlib.sha256(profile).hexdigest(),
                           "color_changed_pixels": int(np.any(managed != pixels, axis=2).sum())}


ROBUST_NAMES = (*FEATURES, 'median_L', 'median_a', 'median_b', 'iqr_L', 'iqr_a', 'iqr_b',
                'p10_L', 'p10_a', 'p10_b', 'p90_a', 'median_log_red_green', 'iqr_log_red_green')


REGIONAL_NAMES = (*ROBUST_NAMES, 'right_minus_left_median_L', 'right_minus_left_median_a',
                  'right_minus_left_median_b')


FEATURE_SETS = {'original': FEATURES, 'robust': ROBUST_NAMES, 'regional': REGIONAL_NAMES}


PREPROCESSING = {
    'version': 'native_manual_mask_original_vs_icc_srgb_v1',
    'A': 'Identical Experiment 1 TIFF RGB uint8, stored values assumed sRGB; no ICC transform',
    'B': 'Pillow RGB decode and actual ICC-to-sRGB relative-colorimetric transform; verified identical DNG preview ICC overrides misleading TIFF tag; all other aligned TIFFs use their embedded ICC',
    'lab': 'OpenCV RGB2LAB uint8; L*=encoded_L*100/255; a*=encoded_a-128; b*=encoded_b-128; same quantization in both pipelines',
    'geometry': 'Native aligned TIFF raster and identical approved manual mask, no resizing/crop/interpolation/background pixels',
    'glare': 'All anatomical pixels retained; diagnostic proxies never used as exclusions',
    'enhancement': 'None; no histogram equalization, white balance, color normalization or augmentation',
    'calibration_limit': 'An ICC conversion is not camera calibration. Photos/Preview/unknown export tone curves cannot be retrospectively inverted. No color-chart evidence.',
    'unknown_profiles': 'Local TIFF without ICC blocks processing. Original DNG/HEIC metadata are audited; a source with differing rendered pixels does not override an export profile merely by filename.',
}


FEATURE_DEFINITIONS = {
    'original': 'Six mean/population std(ddof=0) full-resolution masked quantized CIELAB statistics in historical order.',
    'robust': 'Original six plus L/a/b medians and IQRs(q75-q25), L/a/b q10, a q90, median and IQR of log((R+1)/(G+1)). NumPy linear percentile interpolation. RGB is gamma-encoded uint8; +1 avoids zero; log is natural. Red/green is an uncalibrated tissue redness descriptor, not Hb.',
    'regional': 'Robust18 plus median L/a/b right-minus-left differences. Regions divide the occupied mask x-bounding range at (xmin+xmax)/2; equal weighting by region median. Empty side gives 0 and is recorded by geometry tests. Image-coordinate halves are not anatomically homologous across captures.',
    'motivation': 'Robust location/spread reduce dependence on extreme pixels without removing glare; tails describe color heterogeneity; three regional differences test a limited spatial extension. No Hb/sex/age/quality/source identifiers enter classification features.',
}


def color_features(rgb: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Return finite deterministic six/eighteen/twenty-one-value configurations."""
    selected = validate_arrays(rgb, mask)
    original = np.array(list(extract_masked_lab(rgb, mask).values()), dtype=np.float64)
    encoded = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    lab = encoded[selected].astype(np.float64)
    lab[:, 0] *= 100 / 255
    lab[:, 1:] -= 128
    q10, q25, q50, q75, q90 = np.percentile(lab, [10, 25, 50, 75, 90], axis=0, method='linear')
    pix = rgb[selected].astype(np.float64)
    redness = np.log((pix[:, 0] + 1) / (pix[:, 1] + 1))
    redq = np.percentile(redness, [25, 50, 75], method='linear')
    robust = np.r_[original, q50, q75-q25, q10, q90[1], redq[1], redq[2]-redq[0]]
    xx = np.where(selected)[1]
    left = xx <= (xx.min() + xx.max()) / 2
    delta = np.median(lab[~left], axis=0)-np.median(lab[left], axis=0) if left.any() and (~left).any() else np.zeros(3)
    result = {'original': original, 'robust': robust, 'regional': np.r_[robust, delta]}
    for name, values in result.items():
        if values.shape != (len(FEATURE_SETS[name]),) or not np.isfinite(values).all():
            raise ValueError('Nonfinite or incorrectly ordered color features')
    return result


def render_pair(source_root: Path, row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Reuse verified DNG preview handling while preserving annotation coordinates."""
    raw, mask = load_manual_pair(source_root / row['annotation_image_path'], source_root / row['mask_path'])
    managed, second_mask, audit = local_pixels(source_root, row)
    validate_arrays(managed, mask)
    np.testing.assert_array_equal(mask, second_mask)
    if raw.shape != managed.shape:
        raise ValueError('Color management changed mask alignment')
    return raw, managed, mask, {**audit, 'raw_decoded_sha256': hashlib.sha256(raw.tobytes()).hexdigest(),
                               'managed_decoded_sha256': hashlib.sha256(managed.tobytes()).hexdigest(),
                               'height': raw.shape[0], 'width': raw.shape[1], 'dtype': str(raw.dtype),
                               'mask_pixels': int(np.count_nonzero(mask)), 'alignment': 'same raster, identical mask'}
