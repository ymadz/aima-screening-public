"""Audit corrected central nail ROIs and generate outcome-blind glare candidates.

Candidates remain unapproved. No annotation interface or classifier is run.
Only completed central ROI reviews enter this versioned image-only queue.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.central_nail_roi_review import (
    DEFAULT_OUTPUT as CENTRAL_OUTPUT, METADATA, METADATA_SHA256,
    latest_revision as latest_central_revision,
    load_manifest as load_central_manifest, project_path,
    sha256, verify as verify_central, verify_export,
    write_new, json_new,
)
from src.local_nail_patch_extraction import raster_polygon

ROOT = Path(__file__).resolve().parents[1]
E1_INPUTS = ROOT / "data/processed/local_nail_hb_e1_color_regression_2026-10-14_v2/eligible_subject_inputs.csv"
DIRECT_PREDICTIONS = ROOT / "data/processed/local_nail_patch_direct_classifier_2026-10-22_v1/subject_predictions.npz"
DEFAULT_OUTPUT = ROOT / "data/raw/local/annotations/reviews/nail_glare_central_60pct_2026-10-23_v2"
DETECTOR = {
    "version": "nail_local_achromatic_contrast_v2",
    "candidate_min_channel": 185,
    "candidate_max_hsv_saturation": 75,
    "seed_min_channel": 220,
    "seed_max_hsv_saturation": 45,
    "minimum_local_min_channel_contrast": 10,
    "minimum_local_edge_range": 8,
    "sigma_fraction_sqrt_roi_area": 0.02,
    "minimum_component_pixels": 8,
    "maximum_component_roi_fraction": 0.02,
    "review_removed_fraction": 0.02,
    "review_broad_bright_fraction": 0.06,
    "clipped_channel_value": 250,
    "purpose": "Conservative specular proposals for human review; never an accepted glare exclusion",
}


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Invalid CSV header: {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row: {path}")
    return rows


def mask_png(mask: np.ndarray) -> bytes:
    if mask.dtype != np.uint8 or mask.ndim != 2 or not np.isin(mask, (0, 255)).all():
        raise ValueError("Expected binary uint8 mask")
    buffer = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def polygons_mask(polygons: list[list[list[int]]], size: tuple[int, int]) -> np.ndarray:
    image = Image.new("L", size, 0)
    draw = ImageDraw.Draw(image)
    for points in polygons:
        draw.polygon([tuple(point) for point in points], fill=255)
    return np.asarray(image, dtype=np.uint8)


def audit_central() -> tuple[list[dict], dict]:
    """Check all central revisions, protected sources, cohort linkage and geometry."""
    if sha256(METADATA) != METADATA_SHA256:
        raise ValueError("Canonical metadata changed")
    existing = verify_central(CENTRAL_OUTPUT)
    source = load_central_manifest(CENTRAL_OUTPUT)
    e1 = csv_rows(E1_INPUTS)
    by_subject = {row["subject_id"]: row for row in e1}
    with np.load(DIRECT_PREDICTIONS, allow_pickle=False) as baseline:
        subjects = baseline["subjects"].tolist()
        labels = baseline["labels"].astype(int).tolist()
        folds = baseline["folds"].astype(int).tolist()
    if len(subjects) != 114 or len(set(subjects)) != 114 or len(by_subject) != 114:
        raise ValueError("Historical classifier cohort is not 114 unique subjects")
    if Counter(labels) != Counter({0: 95, 1: 19}) or set(folds) != {1, 2, 3, 4, 5}:
        raise ValueError("Historical direct-classifier labels or folds changed")
    if set(subjects) != {item["subject_id"] for item in source["items"]}:
        raise ValueError("Central review cohort differs from direct classifier")
    for subject, label, fold in zip(subjects, labels, folds):
        row = by_subject[subject]
        if (int(row["derived_anemia_label"]) != label
                or int(row["outer_fold"]) != fold
                or row["metadata_source_sha256"] != METADATA_SHA256):
            raise ValueError(f"Hb-label/fold provenance mismatch: {subject}")
    rows = []
    missing = []
    roi_hashes = []
    flags = []
    for item in source["items"]:
        subject = item["subject_id"]
        e1_row = by_subject[subject]
        for left, right in (("original_image_filename", "original_image_filename"),
                            ("source_image_sha256", "original_source_sha256"),
                            ("annotation_image_sha256", "annotation_image_sha256"),
                            ("full_nail_roi_sha256", "roi_sha256"),
                            ("full_nail_mask_sha256", "mask_sha256")):
            if item[left] != e1_row[right]:
                raise ValueError(f"E1 source linkage mismatch: {subject} {left}")
        revision, revision_hash = latest_central_revision(CENTRAL_OUTPUT, "reviewer_a", subject)
        if revision is None:
            missing.append({"subject_id": subject, "filename": item["original_image_filename"],
                            "reason": "central_60pct_review_not_started"})
            continue
        if revision["review"]["status"] not in {"accepted_unchanged", "corrected"}:
            missing.append({"subject_id": subject, "filename": item["original_image_filename"],
                            "reason": f"central_60pct_status_{revision['review']['status']}"})
            continue
        revision_files = sorted((CENTRAL_OUTPUT / "reviewer_a" / "revisions").glob(f"{subject}_*.json"))
        revision_path = next((path for path in revision_files if sha256(path) == revision_hash), None)
        if revision_path is None:
            raise ValueError(f"Latest revision path missing: {subject}")
        export = revision_path.with_suffix(".exports")
        roi_path = export / "reviewed.roi"
        mask_path = export / "reviewed_mask.png"
        verify_export(roi_path, mask_path, revision["review"]["points"], item["width"], item["height"])
        with Image.open(mask_path) as image, Image.open(project_path(item["full_nail_mask_path"])) as full_image:
            reviewed = np.asarray(image) == 255
            full = np.asarray(full_image) == 255
        area = int(reviewed.sum())
        if area == 0:
            raise ValueError(f"Empty corrected ROI: {subject}")
        if np.any(reviewed & ~full):
            raise ValueError(f"Corrected ROI escapes approved nail boundary: {subject}")
        yy, xx = np.nonzero(reviewed)
        fy, fx = np.nonzero(full)
        area_fraction = area / int(full.sum())
        displacement = float(np.hypot(xx.mean() - fx.mean(), yy.mean() - fy.mean()) / np.sqrt(full.sum()))
        geometry_flags = []
        if area_fraction < 0.20:
            geometry_flags.append("small_reviewed_roi_fraction_under_20pct_of_full_nail")
        if displacement > 0.20:
            geometry_flags.append("reviewed_roi_centroid_shift_over_0_20_sqrt_area")
        if geometry_flags:
            flags.append({"subject_id": subject, "flags": geometry_flags})
        roi_hashes.append(sha256(mask_path))
        rows.append({
            "subject_id": subject, "original_image_filename": item["original_image_filename"],
            "source_image_path": item["source_image_path"], "source_image_sha256": item["source_image_sha256"],
            "annotation_image_path": item["annotation_image_path"],
            "annotation_image_sha256": item["annotation_image_sha256"],
            "full_nail_mask_path": item["full_nail_mask_path"],
            "full_nail_mask_sha256": item["full_nail_mask_sha256"],
            "central_review_status": revision["review"]["status"],
            "central_revision_path": str(revision_path), "central_revision_sha256": revision_hash,
            "central_roi_path": str(roi_path), "central_roi_sha256": sha256(roi_path),
            "central_mask_path": str(mask_path), "central_mask_sha256": sha256(mask_path),
            "width": item["width"], "height": item["height"],
            "reviewed_roi_pixels": area, "full_nail_pixels": int(full.sum()),
            "reviewed_fraction_of_full_nail": area_fraction,
            "centroid_shift_sqrt_full_area": displacement,
            "audit_flags": geometry_flags,
        })
    if len(roi_hashes) != len(set(roi_hashes)):
        raise ValueError("Duplicate final reviewed ROI masks detected")
    summary = {
        "central_review_items": len(source["items"]), "completed_eligible": len(rows),
        "not_completed": missing, "status_counts": dict(Counter(row["central_review_status"] for row in rows)),
        "all_completed_inside_approved_full_nail": True,
        "all_completed_roi_png_fiji_parity": True,
        "all_completed_source_hashes_valid": True,
        "duplicate_final_masks": 0,
        "geometry_review_flags": flags,
        "historical_labels": {"anemia": 19, "non_anemia": 95},
        "historical_fold_count": 5,
        "cohort_label_fold_source_linkage": "PASS; labels checked only for audit, never passed to glare proposal generator",
        "source_central_verify": existing,
        "central_manifest_sha256": sha256(CENTRAL_OUTPUT / "candidate_manifest.json"),
        "direct_prediction_sha256": sha256(DIRECT_PREDICTIONS),
        "e1_inputs_sha256": sha256(E1_INPUTS),
        "reviewer_a_revision_count": existing["review_revisions_verified"],
    }
    return rows, summary


def propose_glare(rgb: np.ndarray, roi: np.ndarray) -> tuple[list[list[list[int]]], np.ndarray, dict]:
    """Flag compact, locally bright, low-saturation reflections inside ROI."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB TIFF pixels")
    if roi.shape != rgb.shape[:2] or roi.dtype != np.uint8 or not np.isin(roi, (0, 255)).all():
        raise ValueError("Expected same-size binary reviewed ROI")
    yy, xx = np.nonzero(roi)
    if len(xx) < 100:
        raise ValueError("Reviewed ROI too small for glare proposal")
    x0, x1, y0, y1 = int(xx.min()), int(xx.max()) + 1, int(yy.min()), int(yy.max()) + 1
    inside = roi[y0:y1, x0:x1] == 255
    pixels = rgb[y0:y1, x0:x1]
    minimum = pixels.min(axis=2).astype(np.float32)
    saturation = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)[:, :, 1]
    sigma = max(1.0, np.sqrt(len(xx)) * DETECTOR["sigma_fraction_sqrt_roi_area"])
    weight = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), sigma)
    neighborhood = cv2.GaussianBlur(minimum * inside, (0, 0), sigma) / np.maximum(weight, 1e-6)
    contrast = minimum - neighborhood
    edge = cv2.dilate(minimum, np.ones((3, 3), np.uint8)) - cv2.erode(minimum, np.ones((3, 3), np.uint8))
    bright = inside & (minimum >= DETECTOR["candidate_min_channel"]) & (saturation <= DETECTOR["candidate_max_hsv_saturation"])
    possible = bright & (contrast >= DETECTOR["minimum_local_min_channel_contrast"])
    seed = (possible & (minimum >= DETECTOR["seed_min_channel"])
            & (saturation <= DETECTOR["seed_max_hsv_saturation"])
            & (edge >= DETECTOR["minimum_local_edge_range"]))
    count, components, stats, _ = cv2.connectedComponentsWithStats(possible.astype(np.uint8), connectivity=8)
    accepted = np.zeros_like(inside)
    oversized = 0
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        region = components == component
        if area > DETECTOR["maximum_component_roi_fraction"] * len(xx):
            oversized += 1
        elif area >= DETECTOR["minimum_component_pixels"] and np.any(seed & region):
            accepted |= region
    contours, _ = cv2.findContours(accepted.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < 25:
            continue
        epsilon = 1.0
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        while len(simplified) > 300 and epsilon < 20:
            epsilon *= 1.5
            simplified = cv2.approxPolyDP(contour, epsilon, True)
        if not 3 <= len(simplified) <= 300:
            continue
        points = [[int(point[0][0]) + x0, int(point[0][1]) + y0] for point in simplified]
        if len(set(tuple(p) for p in points)) >= 3:
            polygons.append(points)
    polygons.sort(key=lambda points: (min(y for _, y in points), min(x for x, _ in points)))
    candidate = polygons_mask(polygons, (rgb.shape[1], rgb.shape[0]))
    # Contour filling can extend into holes/edge pixels; constrain geometry
    # by rejecting such polygons rather than silently clipping the export.
    valid_polygons = []
    for points in polygons:
        px = [p[0] for p in points]
        py = [p[1] for p in points]
        bx0, bx1, by0, by1 = min(px), max(px) + 1, min(py), max(py) + 1
        local = raster_polygon([(x - bx0, y - by0) for x, y in points], (bx1 - bx0, by1 - by0))
        if not np.any(local & (roi[by0:by1, bx0:bx1] == 0)):
            valid_polygons.append(points)
    if len(valid_polygons) != len(polygons):
        polygons = valid_polygons
        candidate = polygons_mask(polygons, (rgb.shape[1], rgb.shape[0]))
    fraction = float(np.count_nonzero(candidate) / len(xx))
    reasons = []
    if oversized:
        reasons.append("large_bright_component_not_proposed")
    if float(bright.sum() / len(xx)) > DETECTOR["review_broad_bright_fraction"]:
        reasons.append("broad_bright_low_saturation_tissue")
    if fraction > DETECTOR["review_removed_fraction"]:
        reasons.append("candidate_exceeds_2pct_of_roi")
    if possible.any() and not polygons:
        reasons.append("bright_contrast_without_safe_polygon")
    if not polygons:
        reasons.append("empty_candidate_does_not_prove_no_glare")
    clipped = np.count_nonzero(pixels >= DETECTOR["clipped_channel_value"], axis=2)
    detail = {"candidate_pixels": int(np.count_nonzero(candidate)),
              "roi_pixels": int(len(xx)), "candidate_fraction": fraction,
              "polygon_count": len(polygons), "bright_fraction": float(bright.sum() / len(xx)),
              "clipped_two_or_more_fraction": float(((clipped >= 2) & inside).sum() / len(xx)),
              "oversized_components": oversized, "flags": reasons,
              "review_status": "generated_unreviewed",
              "not_a_glare_accuracy_estimate": True}
    return polygons, candidate, detail


def gallery_pages(rows: list[dict], output: Path) -> list[str]:
    """Make crop-only visual QC pages; do not duplicate full-size TIFFs."""
    pages = []
    for page_index, start in enumerate(range(0, len(rows), 20), start=1):
        subset = rows[start:start + 20]
        canvas = Image.new("RGB", (4 * 330, 5 * 280 + 44), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), "AIMA nail glare candidates — cyan proposal / green reviewed ROI; unapproved", fill="black")
        for index, row in enumerate(subset):
            with Image.open(project_path(row["annotation_image_path"])) as source, Image.open(row["central_mask_path"]) as roi_image, Image.open(output / row["candidate_mask_path"]) as candidate_image:
                roi = np.asarray(roi_image) == 255
                candidate = np.asarray(candidate_image) == 255
                yy, xx = np.nonzero(roi)
                pad = int(max(xx.max() - xx.min(), yy.max() - yy.min()) * 0.15)
                box = (max(0, int(xx.min()) - pad), max(0, int(yy.min()) - pad),
                       min(source.width, int(xx.max()) + pad + 1), min(source.height, int(yy.max()) + pad + 1))
                rgb = np.asarray(source.crop(box).convert("RGB")).copy()
                rc = roi[box[1]:box[3], box[0]:box[2]]
                gc = candidate[box[1]:box[3], box[0]:box[2]]
            edge = rc & ~cv2.erode(rc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            rgb[edge] = (0, 220, 80)
            if gc.any():
                rgb[gc] = (0.25 * rgb[gc] + 0.75 * np.array([0, 220, 255])).astype(np.uint8)
            tile = ImageOps.contain(Image.fromarray(rgb), (318, 240))
            col, row_index = index % 4, index // 4
            x, y = col * 330, row_index * 280 + 44
            canvas.paste(tile, (x + (330 - tile.width) // 2, y + (240 - tile.height) // 2))
            draw.text((x + 7, y + 245), f"{row['subject_id']} | {row['candidate_fraction']:.2%} | {row['polygon_count']} regions", fill="black")
        name = f"gallery_page_{page_index:02d}.jpg"
        canvas.save(output / "gallery" / name, quality=88)
        pages.append(name)
    return pages


def prepare(output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite glare-review workspace: {output}")
    rows, audit = audit_central()
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.mkdir(mode=0o700)
    (output / "candidates").mkdir(mode=0o700)
    (output / "gallery").mkdir(mode=0o700)
    items = []
    for row in rows:
        with Image.open(project_path(row["annotation_image_path"])) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
        with Image.open(row["central_mask_path"]) as source:
            roi = np.asarray(source, dtype=np.uint8)
        polygons, proposal, detail = propose_glare(rgb, roi)
        subject = row["subject_id"]
        candidate_name = f"candidates/{subject}_candidate.png"
        candidate_path = output / candidate_name
        write_new(candidate_path, mask_png(proposal))
        items.append({**row, "candidate_polygons": polygons,
                      "candidate_mask_path": candidate_name,
                      "candidate_mask_sha256": sha256(candidate_path),
                      **detail})
    pages = gallery_pages(items, output)
    audit["candidate_count"] = len(items)
    audit["candidate_nonempty"] = sum(bool(item["candidate_pixels"]) for item in items)
    audit["candidate_empty"] = sum(not item["candidate_pixels"] for item in items)
    audit["candidate_flagged"] = sum(bool(item["flags"]) for item in items)
    audit["candidate_fraction_max"] = max(item["candidate_fraction"] for item in items)
    audit["candidate_fraction_median"] = float(np.median([item["candidate_fraction"] for item in items]))
    audit["gallery_pages"] = pages
    audit["detector"] = DETECTOR
    audit["candidate_source"] = "TIFF stored RGB values within reviewer-A central 60% mask; no Hb/label/prediction input"
    json_new(output / "audit.json", audit)
    json_new(output / "manifest.json", {"scope": "113 completed central ROI reviews only; one missing source review excluded",
                                        "status": "generated_unreviewed", "detector": DETECTOR,
                                        "central_manifest_sha256": audit["central_manifest_sha256"],
                                        "items": items})
    return {"eligible": len(items), "missing_central_reviews": len(audit["not_completed"]),
            "nonempty_candidates": audit["candidate_nonempty"],
            "empty_candidates": audit["candidate_empty"],
            "flagged_candidates": audit["candidate_flagged"], "output": str(output)}


def load_manifest(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    items = manifest["items"]
    if len(items) != 113 or len({item["subject_id"] for item in items}) != 113:
        raise ValueError("Glare-candidate manifest must contain 113 unique completed central ROIs")
    return manifest


def source_current(item: dict, output: Path) -> None:
    central, digest = latest_central_revision(CENTRAL_OUTPUT, "reviewer_a", item["subject_id"])
    if central is None or digest != item["central_revision_sha256"]:
        raise ValueError("Central ROI review has changed since glare candidates were prepared")
    for path_key, hash_key in (("source_image_path", "source_image_sha256"),
                               ("annotation_image_path", "annotation_image_sha256"),
                               ("full_nail_mask_path", "full_nail_mask_sha256"),
                               ("central_revision_path", "central_revision_sha256"),
                               ("central_roi_path", "central_roi_sha256"),
                               ("central_mask_path", "central_mask_sha256")):
        if sha256(project_path(item[path_key])) != item[hash_key]:
            raise ValueError(f"Protected source changed: {item['subject_id']} {path_key}")
    if sha256(output / item["candidate_mask_path"]) != item["candidate_mask_sha256"]:
        raise ValueError("Generated glare candidate changed")



def display_flags(item: dict) -> list[str]:
    flags = list(item["flags"])
    if item["candidate_pixels"] == 0 and item["clipped_two_or_more_fraction"] >= 0.02:
        flags.append("high_priority_unmarked_bright_region_check")
    flags.extend(item["audit_flags"])
    return flags

def priority_review(output: Path) -> dict:
    manifest = load_manifest(output)
    audit = json.loads((output / "audit.json").read_text())
    cases = []
    for item in manifest["items"]:
        reasons = []
        if item["candidate_pixels"] == 0 and item["clipped_two_or_more_fraction"] >= 0.02:
            reasons.append("two_or_more_RGB_channels_near_endpoint_at_least_2pct_but_no_candidate")
        reasons.extend(item["audit_flags"])
        if reasons:
            cases.append({"subject_id": item["subject_id"], "reasons": reasons})
    return {"source_manifest_sha256": sha256(output / "manifest.json"),
            "rule": "Image-only review priority; clipped channels and geometry are not glare truth or rejection criteria",
            "priority_cases": cases, "priority_count": len(cases),
            "blocked_source_reviews": audit["not_completed"],
            "all_eligible_cases_still_require_manual_glare_review": True}



def verify(output: Path) -> dict:
    items = load_manifest(output)["items"]
    for item in items:
        source_current(item, output)
        with Image.open(item["central_mask_path"]) as central_image, Image.open(output / item["candidate_mask_path"]) as candidate_image:
            if central_image.size != candidate_image.size or central_image.size != (item["width"], item["height"]):
                raise ValueError(f"Candidate dimensions differ: {item['subject_id']}")
            central = np.asarray(central_image)
            candidate = np.asarray(candidate_image)
        if not np.isin(candidate, (0, 255)).all() or np.any((candidate == 255) & (central == 0)):
            raise ValueError(f"Candidate mask invalid/outside corrected ROI: {item['subject_id']}")
        if not np.array_equal(candidate, polygons_mask(item["candidate_polygons"], (item["width"], item["height"]))):
            raise ValueError(f"Candidate polygon/mask raster differs: {item['subject_id']}")
    return {"candidates_verified": len(items), "review_status": "generated_unreviewed"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "prepare", "priority", "verify"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.action == "audit":
        _, summary = audit_central()
        print(json.dumps(summary, indent=2))
    elif args.action == "prepare":
        print(json.dumps(prepare(args.output), indent=2))
    elif args.action == "priority":
        result = priority_review(args.output)
        path = args.output / "priority_review.json"
        if not path.exists():
            json_new(path, result)
        elif json.loads(path.read_text()) != result:
            raise ValueError("Existing priority-review addendum differs; preserve it")
        print(json.dumps({"priority_count": result["priority_count"],
                          "blocked_source_reviews": result["blocked_source_reviews"],
                          "path": str(path)}, indent=2))
    else:
        print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
