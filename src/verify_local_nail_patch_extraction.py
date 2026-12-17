"""Read-only validation of unapproved central nail patch exports."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .local_nail_patch_extraction import DEFAULT_OUTPUT, ROOT, raster_polygon, roi_polygon, sha256


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    summary = json.loads((output / "summary.json").read_text())
    records = json.loads((output / "records.json").read_text())
    if len(records) != 135 or len({row["subject_id"] for row in records}) != 135:
        raise ValueError("Patch record count or subject uniqueness failed")
    if summary["approval_status"] != "none_auto_approved":
        raise ValueError("Unexpected approval state")
    if sha256(ROOT / "data/raw/local/annotations/manifests/anatomical_review_register.csv") != summary["register_sha256"]:
        raise ValueError("Approved register changed since extraction")
    flags = Counter()
    generated = 0
    for row in records:
        for path_key, hash_key in (("source_image_path", "source_image_sha256"),
                                   ("annotation_image_path", "annotation_image_sha256"),
                                   ("approved_roi_path", "approved_roi_sha256"),
                                   ("approved_mask_path", "approved_mask_sha256")):
            if sha256(ROOT / row[path_key]) != row[hash_key]:
                raise ValueError(f"Input changed: {row['subject_id']}/{path_key}")
        with Image.open(ROOT / row["approved_mask_path"]) as source:
            full = np.asarray(source, dtype=np.uint8)
            size = source.size
        if not np.array_equal(raster_polygon(roi_polygon((ROOT / row["approved_roi_path"]).read_bytes()), size), full):
            raise ValueError(f"Full nail ROI/mask mismatch: {row['subject_id']}")
        with Image.open(ROOT / row["annotation_image_path"]) as source:
            if source.size != size:
                raise ValueError(f"TIFF coordinate mismatch: {row['subject_id']}")
        flags.update(row["flags"])
        if row["status"] != "generated_unreviewed":
            if row["patch_roi_path"] or row["patch_mask_path"]:
                raise ValueError("A failed placement has exported files")
            continue
        generated += 1
        for path_key, hash_key in (("patch_roi_path", "patch_roi_sha256"),
                                   ("patch_mask_path", "patch_mask_sha256")):
            if sha256(ROOT / row[path_key]) != row[hash_key]:
                raise ValueError(f"Patch export changed: {row['subject_id']}/{path_key}")
        with Image.open(ROOT / row["patch_mask_path"]) as source:
            if source.mode != "L" or source.size != size or source.getextrema() != (0, 255):
                raise ValueError(f"Patch PNG format or dimensions invalid: {row['subject_id']}")
            patch = np.asarray(source, dtype=np.uint8)
        if not np.array_equal(raster_polygon(roi_polygon((ROOT / row["patch_roi_path"]).read_bytes()), size), patch):
            raise ValueError(f"Fiji ROI/PNG raster disagreement: {row['subject_id']}")
        if np.any((patch != 0) & (full == 0)):
            raise ValueError(f"Patch extends beyond approved nail: {row['subject_id']}")
        area_fraction = np.count_nonzero(patch) / np.count_nonzero(full)
        if not 0.09 <= area_fraction <= 0.11:
            raise ValueError(f"Patch area outside prespecified tolerance: {row['subject_id']}")
        distance = cv2.distanceTransform(cv2.copyMakeBorder(full, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                         cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        if float(distance[patch != 0].min()) + 1e-5 < row["required_margin_pixels"]:
            raise ValueError(f"Insufficient full-mask margin: {row['subject_id']}")
    if generated != summary["generated"] or len(records) - generated != summary["geometric_failures"]:
        raise ValueError("Summary counts differ from records")
    gallery = output / summary["gallery"]
    with Image.open(gallery) as source:
        if source.width != 1500 or source.height != 27 * 310:
            raise ValueError("Gallery coverage dimensions invalid")
    return {"status": "PASS", "approved_inputs_hash_verified": len(records),
            "source_tiff_roi_mask_alignment_verified": len(records),
            "generated_roi_png_pairs_verified": generated,
            "geometric_failures": len(records) - generated,
            "flag_counts": dict(flags), "gallery_tiles": len(records),
            "auto_approvals": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
