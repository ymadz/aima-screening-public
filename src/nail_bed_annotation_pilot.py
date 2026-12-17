"""Outcome-blind, reviewer-separated attached nail-bed annotation pilot.

This module never reads Hb, anemia labels, or model predictions. It does not
write to the canonical annotation inventory, approved ROIs, or source images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import struct
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt


ROOT = Path(__file__).resolve().parents[1]
SOURCE_METADATA = ROOT / (
    "data/raw/local/metadata/frozen_2026-10-07/"
    "AIMA Patients Metadata - Sheet1 values.csv"
)
METADATA_SHA256 = "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d"
REGISTER = ROOT / "data/raw/local/annotations/manifests/anatomical_review_register.csv"
QUALITY = ROOT / "data/processed/local_nail_acquisition_audit_2026-10-16_v1/private_per_image_quality.csv"
DEFAULT_OUTPUT = ROOT / "data/raw/local/annotations/pilots/attached_bed_2026-10-22_v1"
UI_FILE = Path(__file__).with_name("nail_bed_annotation_pilot.html")
REVIEWERS = ("reviewer_a", "reviewer_b")
SEED = 20261022
SAMPLE_COUNT = 25
SELECTION_FIELDS = (
    "orientation_degrees", "mask_aspect", "mask_fill", "L_median", "a_median",
    "b_median", "bright_neutral_230_40_frac", "tile_deltaE76_max", "log_focus_proxy",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=False, mode=0o700)
    path.chmod(0o700)


def write_new(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def json_new(path: Path, value: object) -> None:
    write_new(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def project_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def mask_geometry(path: Path) -> tuple[int, int, tuple[int, int, int, int], float, float, float]:
    with Image.open(path) as source:
        if source.mode != "L" or set(source.getextrema()) - {0, 255}:
            raise ValueError(f"Expected 8-bit binary mask: {path}")
        width, height = source.size
        box = source.getbbox()
        if box is None:
            raise ValueError(f"Empty approved mask: {path}")
        crop = np.asarray(source.crop(box), dtype=np.uint8) == 255
    yy, xx = np.nonzero(crop)
    if len(xx) < 100:
        raise ValueError(f"Approved mask too small: {path}")
    covariance = np.cov(np.stack([xx, yy], axis=0))
    vector = np.linalg.eigh(covariance)[1][:, -1]
    if vector[1] < 0:
        vector = -vector
    angle = math.degrees(math.atan2(float(vector[0]), float(vector[1])))
    bbox_area = (box[2] - box[0]) * (box[3] - box[1])
    fill = float(len(xx) / bbox_area)
    aspect = float((box[2] - box[0]) / (box[3] - box[1]))
    return width, height, box, angle, aspect, fill


def focus_proxy(image_path: Path, mask_path: Path, box: tuple[int, int, int, int]) -> float:
    with Image.open(image_path) as source:
        rgb = np.asarray(source.crop(box).convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as source:
        mask = np.asarray(source.crop(box), dtype=np.uint8) == 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    longest = max(gray.shape)
    if longest > 600:
        ratio = 600 / longest
        size = (max(1, round(gray.shape[1] * ratio)), max(1, round(gray.shape[0] * ratio)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) != 0
    interior = binary_erosion(mask, iterations=2)
    values = cv2.Laplacian(gray, cv2.CV_32F)[interior]
    return float(np.log1p(np.var(values))) if len(values) else 0.0


def choose_representative(rows: list[dict], count: int) -> list[int]:
    matrix = np.array([[row[field] for field in SELECTION_FIELDS] for row in rows], dtype=float)
    if len(rows) < count or not np.isfinite(matrix).all():
        raise ValueError("Insufficient finite, image-only selection features")
    center = np.median(matrix, axis=0)
    q1, q3 = np.quantile(matrix, [0.25, 0.75], axis=0)
    scale = np.where(q3 - q1 > 1e-9, q3 - q1, 1.0)
    standardized = np.clip((matrix - center) / scale, -3.0, 3.0)
    first = int(np.argmin(np.sum(standardized**2, axis=1)))
    selected = [first]
    min_distance = np.sum((standardized - standardized[first]) ** 2, axis=1)
    while len(selected) < count:
        min_distance[selected] = -1
        index = int(np.argmax(min_distance))
        selected.append(index)
        candidate = np.sum((standardized - standardized[index]) ** 2, axis=1)
        min_distance = np.minimum(min_distance, candidate)
    return selected


def central_rectangle(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    crop_width, crop_height = max(1, int(width * 0.6)), max(1, int(height * 0.6))
    x0 = left + (width - crop_width) // 2
    y0 = top + (height - crop_height) // 2
    return x0, y0, x0 + crop_width, y0 + crop_height


def make_gallery(items: list[dict], output: Path) -> None:
    columns, tile_width, tile_height = 5, 270, 250
    rows = math.ceil(len(items) / columns)
    gallery = Image.new("RGB", (columns * tile_width, rows * tile_height + 42), "white")
    draw = ImageDraw.Draw(gallery)
    draw.text((12, 12), "Blinded nail-bed pilot gallery - image-only selection", fill="black")
    for index, item in enumerate(items):
        with Image.open(project_path(item["annotation_image_path"])) as source:
            left, top, right, bottom = item["mask_bbox"]
            pad = round(max(right - left, bottom - top) * 0.22)
            crop_box = (max(0, left - pad), max(0, top - pad),
                        min(source.width, right + pad), min(source.height, bottom + pad))
            crop = source.crop(crop_box).convert("RGB")
        thumb = ImageOps.contain(crop, (tile_width - 16, tile_height - 32))
        x = (index % columns) * tile_width
        y = (index // columns) * tile_height + 42
        gallery.paste(thumb, (x + (tile_width - thumb.width) // 2, y + 4))
        draw.text((x + 9, y + tile_height - 21), item["blind_id"], fill="black")
    buffer = io.BytesIO()
    gallery.save(buffer, format="JPEG", quality=90, optimize=True)
    write_new(output, buffer.getvalue())


def prepare(output: Path) -> None:
    if sha256(SOURCE_METADATA) != METADATA_SHA256:
        raise ValueError("Canonical metadata changed; stop before preparing the pilot")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pilot workspace: {output}")
    approved = [row for row in read_rows(REGISTER)
                if row["modality"] == "nail" and row["review_status"] == "approved"]
    if len(approved) != 135 or len({row["subject_id"] for row in approved}) != 135:
        raise ValueError("Expected 135 unique approved nail references")
    quality_fields = (
        "subject_id", "source_sha256", "mask_sha256", "L_median", "a_median", "b_median",
        "bright_neutral_230_40_frac", "tile_deltaE76_max",
    )
    quality = {row["subject_id"]: {field: row[field] for field in quality_fields}
               for row in read_rows(QUALITY)}
    if len(quality) != 135:
        raise ValueError("Expected 135 unique image-quality records")
    candidates: list[dict] = []
    for row in sorted(approved, key=lambda item: item["subject_id"]):
        subject = row["subject_id"]
        q = quality[subject]
        if row["metadata_source_sha256"] != METADATA_SHA256:
            raise ValueError("Approved ROI metadata lineage differs from canonical source")
        if q["source_sha256"] != row["source_image_sha256"] or q["mask_sha256"] != row["mask_sha256"]:
            raise ValueError("Image-only quality audit and approved register differ")
        mask_path = project_path(row["mask_path"])
        image_path = project_path(row["annotation_image_path"])
        width, height, box, angle, aspect, fill = mask_geometry(mask_path)
        with Image.open(image_path) as image:
            if image.size != (width, height):
                raise ValueError("Image and approved mask dimensions differ")
        candidate = {
            "subject_id": subject,
            "original_image_filename": row["original_image_filename"],
            "source_image_path": row["source_image_path"],
            "source_image_sha256": row["source_image_sha256"],
            "annotation_image_path": row["annotation_image_path"],
            "annotation_image_sha256": row["annotation_image_sha256"],
            "full_nail_roi_path": row["roi_path"],
            "full_nail_roi_sha256": row["roi_sha256"],
            "full_nail_mask_path": row["mask_path"],
            "full_nail_mask_sha256": row["mask_sha256"],
            "width": width, "height": height, "mask_bbox": list(box),
            "central_rectangle": list(central_rectangle(box)),
            "orientation_degrees": angle, "mask_aspect": aspect, "mask_fill": fill,
            "L_median": float(q["L_median"]), "a_median": float(q["a_median"]),
            "b_median": float(q["b_median"]),
            "bright_neutral_230_40_frac": float(q["bright_neutral_230_40_frac"]),
            "tile_deltaE76_max": float(q["tile_deltaE76_max"]),
            "log_focus_proxy": focus_proxy(image_path, mask_path, box),
        }
        candidates.append(candidate)
    selected = choose_representative(candidates, SAMPLE_COUNT)
    rng = np.random.default_rng(SEED)
    items = [candidates[index].copy() for index in rng.permutation(selected)]
    for number, item in enumerate(items, start=1):
        item["blind_id"] = f"N{number:02d}"
        for field, expected in [
            ("source_image_path", "source_image_sha256"),
            ("annotation_image_path", "annotation_image_sha256"),
            ("full_nail_roi_path", "full_nail_roi_sha256"),
            ("full_nail_mask_path", "full_nail_mask_sha256"),
        ]:
            if sha256(project_path(item[field])) != item[expected]:
                raise ValueError(f"Approved source/hash changed: {field}")
    summary = {
        "sample_size": SAMPLE_COUNT,
        "candidate_nails": len(candidates),
        "selection": "median seed followed by maximin coverage of nine image/mask-only features",
        "selection_fields": list(SELECTION_FIELDS),
        "selection_seed": SEED,
        "metadata_sha256": METADATA_SHA256,
        "approved_register_sha256": sha256(REGISTER),
        "image_quality_audit_sha256": sha256(QUALITY),
        "labels_or_predictions_loaded": False,
        "sampled_values": {},
    }
    for field in SELECTION_FIELDS:
        all_values = np.array([row[field] for row in candidates], dtype=float)
        chosen = np.array([row[field] for row in items], dtype=float)
        summary["sampled_values"][field] = {
            "all_min": float(all_values.min()), "all_median": float(np.median(all_values)),
            "all_max": float(all_values.max()), "pilot_min": float(chosen.min()),
            "pilot_median": float(np.median(chosen)), "pilot_max": float(chosen.max()),
        }
    orders = {}
    ids = [item["blind_id"] for item in items]
    for reviewer, seed in [("reviewer_a", SEED + 1), ("reviewer_b", SEED + 2)]:
        orders[reviewer] = list(np.random.default_rng(seed).permutation(ids))
    if not output.parent.exists():
        private_directory(output.parent)
    private_directory(output)
    try:
        for reviewer in REVIEWERS:
            private_directory(output / reviewer)
            private_directory(output / reviewer / "revisions")
        private_directory(output / "analysis_runs")
        json_new(output / "blind_manifest.json", {"items": items, "reviewer_orders": orders})
        json_new(output / "selection_summary.json", summary)
        make_gallery(items, output / "blinded_gallery.jpg")
    except BaseException:
        # Keep partial work for inspection; never delete an existing pilot workspace.
        raise
    print(json.dumps({"status": "prepared", "images": len(items), "output": str(output)}))


def load_manifest(output: Path) -> dict:
    manifest = json.loads((output / "blind_manifest.json").read_text())
    items = manifest["items"]
    if len(items) != SAMPLE_COUNT or len({item["blind_id"] for item in items}) != SAMPLE_COUNT:
        raise ValueError("Pilot manifest item set is invalid")
    return manifest


def latest_revision(output: Path, reviewer: str, blind_id: str) -> tuple[dict | None, str | None]:
    folder = output / reviewer / "revisions"
    paths = sorted(folder.glob(f"{blind_id}_*.json"))
    if not paths:
        return None, None
    path = paths[-1]
    return json.loads(path.read_text()), sha256(path)


def polygon_points(value: object, width: int, height: int, minimum: int) -> list[list[float]]:
    if not isinstance(value, list) or len(value) < minimum or len(value) > 300:
        raise ValueError(f"Expected {minimum}–300 points")
    points: list[list[float]] = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Each point must contain x and y")
        x, y = point
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            raise ValueError("Point coordinates must be numeric")
        if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x < width and 0 <= y < height):
            raise ValueError("Point lies outside the full-resolution image")
        points.append([round(float(x), 2), round(float(y), 2)])
    if minimum >= 3:
        area = abs(sum(points[i][0] * points[(i + 1) % len(points)][1]
                       - points[(i + 1) % len(points)][0] * points[i][1]
                       for i in range(len(points))) / 2)
        if area < 25:
            raise ValueError("Polygon area is too small")
        def crosses(first: list[float], second: list[float], third: list[float], fourth: list[float]) -> bool:
            def turn(a: list[float], b: list[float], c: list[float]) -> float:
                return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            return (turn(first, second, third) * turn(first, second, fourth) < 0
                    and turn(third, fourth, first) * turn(third, fourth, second) < 0)
        for first_index in range(len(points)):
            for second_index in range(first_index + 2, len(points)):
                if first_index == 0 and second_index == len(points) - 1:
                    continue
                if crosses(points[first_index], points[(first_index + 1) % len(points)],
                           points[second_index], points[(second_index + 1) % len(points)]):
                    raise ValueError("Polygon edges cross; redraw without self-intersection")
    return points


def checked_annotation(value: object, item: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Annotation must be an object")
    status = value.get("status")
    if status not in {"draft", "usable", "uncertain", "unusable"}:
        raise ValueError("Select draft, usable, uncertain, or unusable")
    reason = value.get("notes", "")
    if not isinstance(reason, str) or len(reason) > 1500:
        raise ValueError("Notes must be text of at most 1500 characters")
    flags = value.get("uncertain_flags", [])
    if not isinstance(flags, list) or not set(flags).issubset({"free_edge", "lunula", "glare", "focus", "other"}):
        raise ValueError("Invalid uncertainty flags")
    if status == "uncertain" and not flags and not reason.strip():
        raise ValueError("Uncertain images need an uncertainty flag or explanation")
    if status == "usable" and flags:
        raise ValueError("Use uncertain status when uncertainty flags are selected")
    width, height = item["width"], item["height"]
    bed_value = value.get("attached_bed", [])
    bed = polygon_points(bed_value, width, height, 3) if bed_value else []
    if status in {"usable", "uncertain"} and not bed:
        raise ValueError("A usable or uncertain image needs an attached-bed polygon")
    if status == "unusable" and not reason.strip():
        raise ValueError("Unusable images need a reason")
    glare_value = value.get("glare", [])
    if not isinstance(glare_value, list) or len(glare_value) > 20:
        raise ValueError("Expected at most 20 separate glare polygons")
    glare = [polygon_points(points, width, height, 3) for points in glare_value]
    patch_value = value.get("interior_patch", [])
    patch = polygon_points(patch_value, width, height, 3) if patch_value else []
    landmarks_value = value.get("landmarks", {})
    if not isinstance(landmarks_value, dict):
        raise ValueError("Landmarks must be an object")
    landmarks = {}
    for key in ("free_edge", "lunula"):
        entry = landmarks_value.get(key, {"visibility": "uncertain", "points": []})
        if not isinstance(entry, dict) or entry.get("visibility") not in {"visible", "not_visible", "uncertain"}:
            raise ValueError(f"Invalid {key} landmark status")
        points_value = entry.get("points", [])
        points = polygon_points(points_value, width, height, 2) if points_value else []
        if status in {"usable", "uncertain"} and entry["visibility"] == "visible" and not points:
            raise ValueError(f"Visible {key} boundary needs a line")
        if entry["visibility"] == "not_visible" and points:
            raise ValueError(f"Clear the {key} line before marking it not visible")
        landmarks[key] = {"visibility": entry["visibility"], "points": points}
    return {
        "status": status, "notes": reason, "uncertain_flags": sorted(set(flags)),
        "attached_bed": bed, "glare": glare, "interior_patch": patch,
        "landmarks": landmarks,
    }


def render_image(path: Path) -> bytes:
    with Image.open(path) as source:
        icc = source.info.get("icc_profile")
        image = source.convert("RGB")
        result = io.BytesIO()
        options = {"icc_profile": icc} if icc else {}
        image.save(result, format="PNG", compress_level=3, **options)
    return result.getvalue()


def render_mask_overlay(path: Path) -> bytes:
    with Image.open(path) as source:
        mask = np.asarray(source.convert("L"), dtype=np.uint8)
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    overlay[:, :, 0:3] = (0, 190, 220)
    overlay[:, :, 3] = np.where(mask == 255, 100, 0).astype(np.uint8)
    result = io.BytesIO()
    Image.fromarray(overlay, "RGBA").save(result, format="PNG", compress_level=3)
    return result.getvalue()


def geometry_warnings(annotation: dict, item: dict) -> list[str]:
    """Flag geometry for human review without modifying or approving a polygon."""
    if not annotation["attached_bed"]:
        return []
    width, height = item["width"], item["height"]
    bed = raster_polygon(annotation["attached_bed"], width, height)
    with Image.open(project_path(item["full_nail_mask_path"])) as source:
        full_nail = np.asarray(source, dtype=np.uint8) == 255
    warnings = []
    outside = float((bed & ~full_nail).sum() / bed.sum())
    if outside > 0.02:
        warnings.append(f"{outside:.1%} of attached-bed polygon lies outside the approved full-nail reference")
    if annotation["interior_patch"]:
        patch = raster_polygon(annotation["interior_patch"], width, height)
        outside_bed = float((patch & ~bed).sum() / patch.sum())
        if outside_bed > 0.02:
            warnings.append(f"{outside_bed:.1%} of optional patch lies outside attached bed")
        glare = np.zeros_like(bed)
        for polygon in annotation["glare"]:
            glare |= raster_polygon(polygon, width, height)
        overlap = float((patch & glare).sum() / patch.sum())
        if overlap > 0.02:
            warnings.append(f"{overlap:.1%} of optional patch overlaps marked glare")
    return warnings


def imagej_roi_bytes(points: list[list[float]], width: int, height: int,
                     roi_type: int = 0) -> tuple[bytes, list[list[int]]]:
    """Encode an ImageJ polygon (0) or polyline (5) in full-image coordinates.

    ImageJ's ordinary ROI coordinate arrays use unsigned 16-bit offsets. The
    web JSON retains its subpixel points; export rounds them to nearest pixels.
    """
    if roi_type not in (0, 5) or len(points) < (3 if roi_type == 0 else 2):
        raise ValueError("Unsupported or empty ImageJ ROI geometry")
    if width > 65535 or height > 65535:
        raise ValueError("ImageJ ROI export requires image dimensions <= 65535")
    rounded = [[min(width - 1, int(math.floor(x + 0.5))),
                min(height - 1, int(math.floor(y + 0.5)))] for x, y in points]
    left = min(point[0] for point in rounded)
    top = min(point[1] for point in rounded)
    right = max(point[0] for point in rounded) + 1
    bottom = max(point[1] for point in rounded) + 1
    header = bytearray(64)
    header[:4] = b"Iout"
    struct.pack_into(">H", header, 4, 227)
    header[6] = roi_type
    struct.pack_into(">HHHHH", header, 8, top, left, bottom, right, len(rounded))
    x_coordinates = struct.pack(f">{len(rounded)}H", *(x - left for x, _ in rounded))
    y_coordinates = struct.pack(f">{len(rounded)}H", *(y - top for _, y in rounded))
    return bytes(header) + x_coordinates + y_coordinates, rounded


def binary_png(points: list[list[int]], width: int, height: int) -> bytes:
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon([tuple(point) for point in points], fill=255)
    output = io.BytesIO()
    mask.save(output, format="PNG")
    return output.getvalue()


def export_annotation(annotation: dict, item: dict, directory: Path) -> dict:
    """Write reviewer-local Fiji ROIs and same-size 0/255 masks once."""
    width, height = item["width"], item["height"]
    layers: list[tuple[str, list[list[float]], int]] = []
    if annotation["attached_bed"]:
        layers.append(("attached_bed", annotation["attached_bed"], 0))
    for index, polygon in enumerate(annotation["glare"], start=1):
        layers.append((f"glare_{index:02d}", polygon, 0))
    if annotation["interior_patch"]:
        layers.append(("interior_patch", annotation["interior_patch"], 0))
    for name in ("free_edge", "lunula"):
        points = annotation["landmarks"][name]["points"]
        if points:
            layers.append((name, points, 5))
    # Generate and validate all geometry before creating a new output directory.
    encoded = [(name, roi_type, *imagej_roi_bytes(points, width, height, roi_type))
               for name, points, roi_type in layers]
    private_directory(directory)
    files = {}
    glare_points: list[list[list[int]]] = []
    for name, roi_type, roi, rounded in encoded:
        roi_name = f"{name}.roi"
        write_new(directory / roi_name, roi)
        files[roi_name] = hashlib.sha256(roi).hexdigest()
        if roi_type == 0:
            mask_name = f"{name}_mask.png"
            mask = binary_png(rounded, width, height)
            write_new(directory / mask_name, mask)
            files[mask_name] = hashlib.sha256(mask).hexdigest()
            if name.startswith("glare_"):
                glare_points.append(rounded)
    if glare_points:
        combined = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(combined)
        for points in glare_points:
            draw.polygon([tuple(point) for point in points], fill=255)
        output = io.BytesIO()
        combined.save(output, format="PNG")
        mask = output.getvalue()
        write_new(directory / "glare_combined_mask.png", mask)
        files["glare_combined_mask.png"] = hashlib.sha256(mask).hexdigest()
    manifest = {
        "format": "ImageJ ROI v227; integer full-resolution image coordinates",
        "coordinate_rounding": "nearest integer; source subpixel points remain in revision JSON",
        "image_size": [width, height],
        "approval_status": "unreviewed_pilot_annotation",
        "files_sha256": files,
    }
    json_new(directory / "manifest.json", manifest)
    return manifest


def export_saved_revisions(output: Path) -> dict[str, int]:
    """Add missing sidecars to older JSON revisions without changing their bytes."""
    items = {item["blind_id"]: item for item in load_manifest(output)["items"]}
    counts = {"created": 0, "already_present": 0}
    for reviewer in REVIEWERS:
        for path in sorted((output / reviewer / "revisions").glob("*.json")):
            record = json.loads(path.read_text())
            blind_id = record["blind_id"]
            item = items[blind_id]
            if record["reviewer"] != reviewer or not path.name.startswith(f"{blind_id}_"):
                raise ValueError(f"Reviewer/image linkage mismatch: {path}")
            if (record["annotation_image_sha256"] != item["annotation_image_sha256"]
                    or record["full_nail_mask_sha256"] != item["full_nail_mask_sha256"]
                    or [record["width"], record["height"]] != [item["width"], item["height"]]):
                raise ValueError(f"Image or mask provenance mismatch: {path}")
            directory = path.with_suffix(".exports")
            if directory.exists():
                manifest = json.loads((directory / "manifest.json").read_text())
                if manifest["image_size"] != [item["width"], item["height"]]:
                    raise ValueError(f"Export image size mismatch: {directory}")
                for name, digest in manifest["files_sha256"].items():
                    if sha256(directory / name) != digest:
                        raise ValueError(f"Export file changed: {directory / name}")
                counts["already_present"] += 1
                continue
            annotation = checked_annotation(record["annotation"], item)
            export_annotation(annotation, item, directory)
            counts["created"] += 1
    return counts


def serve(output: Path, reviewer: str, port: int) -> None:
    manifest = load_manifest(output)
    items = {item["blind_id"]: item for item in manifest["items"]}
    if reviewer not in REVIEWERS:
        raise ValueError("Unknown reviewer")

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, value: object) -> None:
            self.send_bytes(status, json.dumps(value).encode("utf-8"), "application/json; charset=utf-8")

        def valid_host(self) -> bool:
            return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self) -> None:  # noqa: N802
            if not self.valid_host():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            path = urlparse(self.path).path
            if path == "/":
                self.send_bytes(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
                return
            if path == "/gallery.jpg":
                self.send_bytes(200, (output / "blinded_gallery.jpg").read_bytes(), "image/jpeg")
                return
            if path == "/api/items":
                ordered = manifest["reviewer_orders"][reviewer]
                self.send_json(200, {"reviewer": reviewer, "items": [
                    {"blind_id": blind_id,
                     "status": (latest_revision(output, reviewer, blind_id)[0] or {}).get("annotation", {}).get("status", "not_started")}
                    for blind_id in ordered]})
                return
            parts = path.strip("/").split("/")
            if len(parts) >= 3 and parts[:2] == ["api", "item"] and parts[2] in items:
                blind_id = parts[2]
                item = items[blind_id]
                if len(parts) == 3:
                    revision, digest = latest_revision(output, reviewer, blind_id)
                    self.send_json(200, {
                        "blind_id": blind_id, "width": item["width"], "height": item["height"],
                        "central_rectangle": item["central_rectangle"],
                        "latest_annotation": revision["annotation"] if revision else None,
                        "latest_revision_sha256": digest,
                    })
                    return
                if len(parts) == 4 and parts[3] == "image.png":
                    self.send_bytes(200, render_image(project_path(item["annotation_image_path"])), "image/png")
                    return
                if len(parts) == 4 and parts[3] == "full_mask.png":
                    self.send_bytes(200, render_mask_overlay(project_path(item["full_nail_mask_path"])), "image/png")
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self.valid_host():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            origin = self.headers.get("Origin", "")
            if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            parts = urlparse(self.path).path.strip("/").split("/")
            if len(parts) != 4 or parts[:2] != ["api", "item"] or parts[2] not in items or parts[3] != "revision":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("Invalid request length")
                payload = json.loads(self.rfile.read(length))
                blind_id = parts[2]
                latest, digest = latest_revision(output, reviewer, blind_id)
                if payload.get("base_revision_sha256") != digest:
                    self.send_json(409, {"error": "A newer review revision exists; reload before saving"})
                    return
                annotation = checked_annotation(payload.get("annotation"), items[blind_id])
                warnings = geometry_warnings(annotation, items[blind_id])
                record = {
                    "blind_id": blind_id, "reviewer": reviewer,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "parent_revision_sha256": digest,
                    "approval_status": "unreviewed_pilot_annotation",
                    "annotation_image_sha256": items[blind_id]["annotation_image_sha256"],
                    "full_nail_mask_sha256": items[blind_id]["full_nail_mask_sha256"],
                    "width": items[blind_id]["width"], "height": items[blind_id]["height"],
                    "annotation": annotation,
                    "geometry_warnings": warnings,
                }
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                target = output / reviewer / "revisions" / f"{blind_id}_{stamp}_{uuid.uuid4().hex}.json"
                export_manifest = export_annotation(annotation, items[blind_id],
                                                    target.with_suffix(".exports"))
                record["exports"] = {
                    "directory": target.with_suffix(".exports").name,
                    "image_size": export_manifest["image_size"],
                    "files_sha256": export_manifest["files_sha256"],
                }
                json_new(target, record)
                self.send_json(201, {"saved": True, "revision_sha256": sha256(target),
                                     "geometry_warnings": warnings,
                                     "export_directory": record["exports"]["directory"]})
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"{reviewer} annotation UI: http://127.0.0.1:{port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def raster_polygon(points: list[list[float]], width: int, height: int) -> np.ndarray:
    image = Image.new("1", (width, height), 0)
    if points:
        ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.asarray(image, dtype=bool)


def raster_line(points: list[list[float]], width: int, height: int) -> np.ndarray:
    image = Image.new("1", (width, height), 0)
    if len(points) >= 2:
        ImageDraw.Draw(image).line([tuple(point) for point in points], fill=1, width=2)
    return np.asarray(image, dtype=bool)


def overlap_metrics(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    first_area, second_area = int(first.sum()), int(second.sum())
    intersection = int(np.logical_and(first, second).sum())
    union = first_area + second_area - intersection
    if not first_area or not second_area:
        raise ValueError("Both reviewers need nonempty polygons for overlap metrics")
    return {"dice": 2 * intersection / (first_area + second_area), "iou": intersection / union}


def boundary_distances(first: np.ndarray, second: np.ndarray, width_scale: float) -> dict[str, float]:
    first_edge = first & ~binary_erosion(first)
    second_edge = second & ~binary_erosion(second)
    if not first_edge.any() or not second_edge.any():
        raise ValueError("Cannot compare empty boundaries")
    yy, xx = np.nonzero(first_edge | second_edge)
    y0, y1 = max(0, int(yy.min()) - 5), min(first.shape[0], int(yy.max()) + 6)
    x0, x1 = max(0, int(xx.min()) - 5), min(first.shape[1], int(xx.max()) + 6)
    first_edge = first_edge[y0:y1, x0:x1]
    second_edge = second_edge[y0:y1, x0:x1]
    d1 = distance_transform_edt(~first_edge)[second_edge]
    d2 = distance_transform_edt(~second_edge)[first_edge]
    both = np.concatenate([d1, d2])
    return {
        "boundary_median_px": float(np.median(both)),
        "boundary_p95_px": float(np.quantile(both, 0.95)),
        "boundary_p95_nail_width": float(np.quantile(both, 0.95) / width_scale),
    }


def status(output: Path) -> dict:
    manifest = load_manifest(output)
    result: dict = {}
    for reviewer in REVIEWERS:
        counts: dict[str, int] = {}
        for item in manifest["items"]:
            revision, _ = latest_revision(output, reviewer, item["blind_id"])
            state = revision["annotation"]["status"] if revision else "not_started"
            counts[state] = counts.get(state, 0) + 1
        result[reviewer] = counts
    return result


def compare_landmark(first: dict, second: dict, width: int, height: int, nail_width: int) -> dict:
    result = {
        "first_visibility": first["visibility"], "second_visibility": second["visibility"],
        "visibility_agreement": first["visibility"] == second["visibility"],
    }
    if first["visibility"] == second["visibility"] == "visible":
        a = raster_line(first["points"], width, height)
        b = raster_line(second["points"], width, height)
        result.update(boundary_distances(a, b, nail_width))
    return result


def visual_comparison(items: list[dict], revisions_by_id: dict[str, tuple[dict, dict]]) -> bytes:
    """Render full mask, old crop, and both new independent ROIs side by side."""
    panel_width, panel_height, margin, heading = 245, 225, 9, 38
    board = Image.new("RGB", (4 * panel_width, heading + len(items) * panel_height), "white")
    board_draw = ImageDraw.Draw(board)
    titles = ("Approved full plate", "Prior central 60%", "Reviewer A bed / patch", "Reviewer B bed / patch")
    for column, title in enumerate(titles):
        board_draw.text((column * panel_width + margin, 10), title, fill="#173c46")
    for row_index, item in enumerate(items):
        with Image.open(project_path(item["annotation_image_path"])) as source:
            left, top, right, bottom = item["mask_bbox"]
            pad = round(max(right - left, bottom - top) * 0.15)
            crop_box = (max(0, left - pad), max(0, top - pad),
                        min(source.width, right + pad), min(source.height, bottom + pad))
            base = source.crop(crop_box).convert("RGB")
        with Image.open(project_path(item["full_nail_mask_path"])) as source:
            full_mask = source.crop(crop_box).convert("L")
        revisions = revisions_by_id[item["blind_id"]]
        for column in range(4):
            panel = base.copy()
            draw = ImageDraw.Draw(panel)
            if column == 0:
                tint = Image.new("RGB", panel.size, (35, 200, 210))
                panel.paste(Image.blend(panel, tint, 0.30), mask=full_mask)
                draw = ImageDraw.Draw(panel)
            elif column == 1:
                x0, y0, x1, y1 = item["central_rectangle"]
                draw.rectangle((x0 - crop_box[0], y0 - crop_box[1],
                                x1 - crop_box[0], y1 - crop_box[1]), outline="#db28ae", width=5)
            else:
                annotation = revisions[column - 2]["annotation"]
                for key, color in [("attached_bed", "#00a277"), ("interior_patch", "#e3ba00")]:
                    points = annotation[key]
                    if points:
                        draw.polygon([(x - crop_box[0], y - crop_box[1]) for x, y in points],
                                     outline=color, width=5)
                for polygon in annotation["glare"]:
                    draw.polygon([(x - crop_box[0], y - crop_box[1]) for x, y in polygon],
                                 outline="#d76b10", width=4)
            preview = ImageOps.contain(panel, (panel_width - 2 * margin, panel_height - 31))
            x = column * panel_width + (panel_width - preview.width) // 2
            y = heading + row_index * panel_height + 5
            board.paste(preview, (x, y))
            if column == 0:
                board_draw.text((margin, heading + row_index * panel_height + panel_height - 23),
                                item["blind_id"], fill="black")
        board_draw.line((0, heading + (row_index + 1) * panel_height - 1,
                         board.width, heading + (row_index + 1) * panel_height - 1),
                        fill="#c9d8da", width=1)
    result = io.BytesIO()
    board.save(result, format="JPEG", quality=90, optimize=True)
    return result.getvalue()


def summarize(output: Path) -> None:
    manifest = load_manifest(output)
    progress = status(output)
    for reviewer in REVIEWERS:
        completed = sum(progress[reviewer].get(value, 0) for value in ("usable", "uncertain", "unusable"))
        if completed != SAMPLE_COUNT:
            raise RuntimeError(f"Both independent reviews must finish first; {reviewer}: {completed}/{SAMPLE_COUNT}")
    details = []
    revisions_by_id: dict[str, tuple[dict, dict]] = {}
    for item in manifest["items"]:
        blind_id = item["blind_id"]
        first, first_sha = latest_revision(output, REVIEWERS[0], blind_id)
        second, second_sha = latest_revision(output, REVIEWERS[1], blind_id)
        revisions_by_id[blind_id] = (first, second)
        a, b = first["annotation"], second["annotation"]
        row: dict = {
            "blind_id": blind_id,
            "reviewer_a_revision_sha256": first_sha,
            "reviewer_b_revision_sha256": second_sha,
            "reviewer_a_status": a["status"], "reviewer_b_status": b["status"],
            "both_usable": a["status"] == b["status"] == "usable",
            "both_have_bed": bool(a["status"] in {"usable", "uncertain"}
                                  and b["status"] in {"usable", "uncertain"}
                                  and a["attached_bed"] and b["attached_bed"]),
        }
        if row["both_have_bed"]:
            first_mask = raster_polygon(a["attached_bed"], item["width"], item["height"])
            second_mask = raster_polygon(b["attached_bed"], item["width"], item["height"])
            row["reviewer_a_bed_area_px"] = int(first_mask.sum())
            row["reviewer_b_bed_area_px"] = int(second_mask.sum())
            nail_width = item["mask_bbox"][2] - item["mask_bbox"][0]
            row.update(overlap_metrics(first_mask, second_mask))
            row.update(boundary_distances(first_mask, second_mask, nail_width))
            row["free_edge"] = compare_landmark(a["landmarks"]["free_edge"], b["landmarks"]["free_edge"],
                                                item["width"], item["height"], nail_width)
            row["lunula"] = compare_landmark(a["landmarks"]["lunula"], b["landmarks"]["lunula"],
                                             item["width"], item["height"], nail_width)
            if a["interior_patch"]:
                patch_a = raster_polygon(a["interior_patch"], item["width"], item["height"])
                row["reviewer_a_patch_fraction_of_bed"] = float(patch_a.sum() / first_mask.sum())
            if b["interior_patch"]:
                patch_b = raster_polygon(b["interior_patch"], item["width"], item["height"])
                row["reviewer_b_patch_fraction_of_bed"] = float(patch_b.sum() / second_mask.sum())
            if a["interior_patch"] and b["interior_patch"]:
                row["patch"] = overlap_metrics(patch_a, patch_b)
            row["reviewer_a_patch_present"] = bool(a["interior_patch"])
            row["reviewer_b_patch_present"] = bool(b["interior_patch"])
        details.append(row)
    report = {
        "status": "reviewer_complete_not_approved",
        "images": SAMPLE_COUNT,
        "reviewer_a_usable_fraction": progress["reviewer_a"].get("usable", 0) / SAMPLE_COUNT,
        "reviewer_b_usable_fraction": progress["reviewer_b"].get("usable", 0) / SAMPLE_COUNT,
        "both_usable_fraction": sum(row["both_usable"] for row in details) / SAMPLE_COUNT,
        "both_polygon_count": sum(row["both_have_bed"] for row in details),
        "dice_median": float(np.median([row["dice"] for row in details if "dice" in row]))
                       if any("dice" in row for row in details) else None,
        "dice_median_both_usable": float(np.median([row["dice"] for row in details if row["both_usable"]]))
                                   if any(row["both_usable"] for row in details) else None,
        "iou_median": float(np.median([row["iou"] for row in details if "iou" in row]))
                      if any("iou" in row for row in details) else None,
        "boundary_p95_nail_width_median": float(np.median([
            row["boundary_p95_nail_width"] for row in details if "boundary_p95_nail_width" in row]))
                                            if any("boundary_p95_nail_width" in row for row in details) else None,
        "free_edge_visibility_disagreements": sum(
            not row["free_edge"]["visibility_agreement"] for row in details if "free_edge" in row),
        "lunula_visibility_disagreements": sum(
            not row["lunula"]["visibility_agreement"] for row in details if "lunula" in row),
        "free_edge_line_p95_nail_width_median": float(np.median([
            row["free_edge"]["boundary_p95_nail_width"] for row in details
            if "free_edge" in row and "boundary_p95_nail_width" in row["free_edge"]]))
                                            if any("free_edge" in row and "boundary_p95_nail_width" in row["free_edge"]
                                                   for row in details) else None,
        "lunula_line_p95_nail_width_median": float(np.median([
            row["lunula"]["boundary_p95_nail_width"] for row in details
            if "lunula" in row and "boundary_p95_nail_width" in row["lunula"]]))
                                         if any("lunula" in row and "boundary_p95_nail_width" in row["lunula"]
                                                for row in details) else None,
        "both_patch_count": sum("patch" in row for row in details),
        "reviewer_a_patch_count": sum(row.get("reviewer_a_patch_present", False) for row in details),
        "reviewer_b_patch_count": sum(row.get("reviewer_b_patch_present", False) for row in details),
        "reviewer_a_patch_fraction_of_bed_median": float(np.median([
            row["reviewer_a_patch_fraction_of_bed"] for row in details
            if "reviewer_a_patch_fraction_of_bed" in row]))
                                                   if any("reviewer_a_patch_fraction_of_bed" in row for row in details)
                                                   else None,
        "reviewer_b_patch_fraction_of_bed_median": float(np.median([
            row["reviewer_b_patch_fraction_of_bed"] for row in details
            if "reviewer_b_patch_fraction_of_bed" in row]))
                                                   if any("reviewer_b_patch_fraction_of_bed" in row for row in details)
                                                   else None,
        "patch_dice_median": float(np.median([row["patch"]["dice"] for row in details if "patch" in row]))
                             if any("patch" in row for row in details) else None,
        "interpretation": "Descriptive annotation reliability only; coordinator must review cases and decide full-cohort readiness",
        "per_image": details,
    }
    comparison = visual_comparison(manifest["items"], revisions_by_id)
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = output / "analysis_runs" / run_name
    private_directory(run_dir)
    write_new(run_dir / "visual_comparison.jpg", comparison)
    json_new(run_dir / "reliability.json", report)
    print(json.dumps({**{key: value for key, value in report.items() if key != "per_image"},
                      "output": str(run_dir)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "serve", "status", "summarize", "export-existing"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reviewer", choices=REVIEWERS)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    elif args.command == "serve":
        if not args.reviewer:
            parser.error("serve requires --reviewer")
        serve(args.output, args.reviewer, args.port)
    elif args.command == "status":
        print(json.dumps(status(args.output), indent=2))
    elif args.command == "summarize":
        summarize(args.output)
    elif args.command == "export-existing":
        print(json.dumps(export_saved_revisions(args.output), indent=2))


if __name__ == "__main__":
    main()
