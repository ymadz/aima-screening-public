"""Create unapproved, outcome-blind central nail patches from approved plate masks.

The patch is geometric, not an anatomical nail-bed annotation. No clinical
metadata, reviewer pilot annotations, color measurements, or model results are
read. Outputs are new private derivatives; approved assets are read-only.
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
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/raw/local/metadata/frozen_2026-10-07/AIMA Patients Metadata - Sheet1 values.csv"
METADATA_SHA256 = "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d"
REGISTER = ROOT / "data/raw/local/annotations/manifests/anatomical_review_register.csv"
DEFAULT_OUTPUT = ROOT / "data/raw/local/annotations/generated_patches/central_10pct_2026-10-22_v1"
AREA_FRACTION = 0.10
MARGIN_FRACTION_OF_WIDTH = 0.05
MIN_MARGIN_PIXELS = 5
VERTICES = 96


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def roi_polygon(data: bytes) -> list[tuple[int, int]]:
    """Decode ordinary ImageJ polygon coordinates; reject other ROI formats."""
    if len(data) < 64 or data[:4] != b"Iout" or data[6] != 0:
        raise ValueError("Expected an ImageJ polygon ROI")
    top, left, bottom, right, count = struct.unpack_from(">HHHHH", data, 8)
    if count < 3 or len(data) < 64 + 4 * count or right <= left or bottom <= top:
        raise ValueError("Invalid ImageJ polygon ROI geometry")
    xs = struct.unpack_from(f">{count}H", data, 64)
    ys = struct.unpack_from(f">{count}H", data, 64 + 2 * count)
    points = [(left + x, top + y) for x, y in zip(xs, ys)]
    # Fiji may store its final polygon vertex exactly on the right/bottom
    # coordinate even though the header box is otherwise half-open.
    if any(x > right or y > bottom for x, y in points):
        raise ValueError("ImageJ ROI point falls outside header bounds")
    return points


def encode_roi(points: list[tuple[int, int]], width: int, height: int) -> bytes:
    if width > 65535 or height > 65535 or len(points) < 3:
        raise ValueError("ImageJ ROI coordinate limits exceeded")
    if any(x < 0 or y < 0 or x >= width or y >= height for x, y in points):
        raise ValueError("ImageJ ROI point outside image")
    left, top = min(x for x, _ in points), min(y for _, y in points)
    right, bottom = max(x for x, _ in points) + 1, max(y for _, y in points) + 1
    header = bytearray(64)
    header[:4] = b"Iout"
    struct.pack_into(">H", header, 4, 227)
    header[6] = 0
    struct.pack_into(">HHHHH", header, 8, top, left, bottom, right, len(points))
    return (bytes(header)
            + struct.pack(f">{len(points)}H", *(x - left for x, _ in points))
            + struct.pack(f">{len(points)}H", *(y - top for _, y in points)))


def raster_polygon(points: list[tuple[int, int]], size: tuple[int, int]) -> np.ndarray:
    image = Image.new("L", size, 0)
    ImageDraw.Draw(image).polygon(points, fill=255)
    return np.asarray(image, dtype=np.uint8)


def _ellipse_points(center: np.ndarray, long_axis: np.ndarray, short_axis: np.ndarray,
                    long_radius: float, short_radius: float) -> list[tuple[int, int]]:
    points = []
    for angle in np.linspace(0, 2 * math.pi, VERTICES, endpoint=False):
        point = center + long_radius * math.cos(angle) * long_axis + short_radius * math.sin(angle) * short_axis
        points.append((int(math.floor(point[0] + 0.5)), int(math.floor(point[1] + 0.5))))
    return points


def place_patch(mask: np.ndarray) -> tuple[np.ndarray | None, list[tuple[int, int]], dict[str, object]]:
    """Place a 10% ellipse at the plate centroid with at most a 5% axis shift.

    Mask PCA estimates the unsigned long axis. Patch aspect follows the ratio
    of projected mask extents, clipped to [1, 2.5]. The target area is fixed;
    neither size nor location uses image color. Candidate offsets are searched
    in increasing geometric distance. No clipping or shrinking is allowed.
    """
    if mask.ndim != 2 or mask.dtype != np.uint8 or not np.isin(mask, (0, 255)).all():
        raise ValueError("Expected a full-resolution 8-bit binary mask")
    yy, xx = np.nonzero(mask)
    if len(xx) < 100:
        return None, [], {"reason": "mask_too_small"}
    coordinates = np.stack((xx, yy), axis=1).astype(np.float64)
    center = coordinates.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(coordinates.T))
    long_axis = eigenvectors[:, 1]
    if long_axis[1] < 0 or (long_axis[1] == 0 and long_axis[0] < 0):
        long_axis = -long_axis
    short_axis = np.array((-long_axis[1], long_axis[0]))
    long_projection = coordinates @ long_axis
    short_projection = coordinates @ short_axis
    length = float(np.ptp(long_projection))
    width = float(np.ptp(short_projection))
    aspect = float(np.clip(length / max(width, 1), 1, 2.5))
    target = AREA_FRACTION * len(xx)
    long_radius = math.sqrt(target * aspect / math.pi)
    short_radius = math.sqrt(target / (math.pi * aspect))
    margin = max(MIN_MARGIN_PIXELS, int(math.ceil(MARGIN_FRACTION_OF_WIDTH * width)))
    flags = ["anatomical_bed_boundary_unverified"]
    if eigenvalues[1] / max(eigenvalues[0], 1e-9) < 1.25:
        flags.append("longitudinal_axis_ambiguous")
    if length / max(width, 1) < 1.2:
        flags.append("short_or_wide_plate")

    # Crop distance calculation to the plate bounding box, with a zero border.
    x0, y0 = max(0, int(xx.min()) - margin - 2), max(0, int(yy.min()) - margin - 2)
    x1, y1 = min(mask.shape[1], int(xx.max()) + margin + 3), min(mask.shape[0], int(yy.max()) + margin + 3)
    local_mask = mask[y0:y1, x0:x1]
    distance = cv2.distanceTransform(cv2.copyMakeBorder(local_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    shifts = [(0.0, 0.0)]
    for radius in (0.025, 0.05):
        shifts.extend((radius * math.cos(theta), radius * math.sin(theta))
                      for theta in np.linspace(0, 2 * math.pi, 16, endpoint=False))
    selected = None
    for along, across in shifts:
        candidate_center = center + along * length * long_axis + across * width * short_axis
        points = _ellipse_points(candidate_center, long_axis, short_axis, long_radius, short_radius)
        if len(set(points)) < VERTICES // 2:
            continue
        local_points = [(x - x0, y - y0) for x, y in points]
        if any(x < 0 or y < 0 or x >= x1 - x0 or y >= y1 - y0 for x, y in local_points):
            continue
        patch_local = raster_polygon(local_points, (x1 - x0, y1 - y0))
        area = int(np.count_nonzero(patch_local))
        if area < 0.09 * len(xx) or area > 0.11 * len(xx):
            continue
        if float(distance[patch_local != 0].min()) < margin:
            continue
        selected = (points, patch_local, area, float(distance[patch_local != 0].min()), along, across)
        break
    detail: dict[str, object] = {
        "full_mask_pixels": int(len(xx)), "target_area_fraction": AREA_FRACTION,
        "axis_degrees_from_image_x": float(math.degrees(math.atan2(long_axis[1], long_axis[0]))),
        "projected_length_pixels": length, "projected_width_pixels": width,
        "patch_aspect": aspect, "required_margin_pixels": margin, "flags": flags,
    }
    if selected is None:
        detail["reason"] = "no_10pct_patch_with_required_margin_near_centroid"
        return None, [], detail
    points, patch_local, area, minimum_distance, along, across = selected
    patch = np.zeros_like(mask)
    patch[y0:y1, x0:x1] = patch_local
    detail.update({"patch_pixels": area, "area_fraction": area / len(xx),
                   "minimum_boundary_distance_pixels": minimum_distance,
                   "long_axis_shift_fraction": along, "short_axis_shift_fraction": across,
                   "reason": ""})
    if along or across:
        flags.append("centroid_shifted_for_margin")
    return patch, points, detail


def _write_new(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)


def _gallery_tile(image_path: Path, mask: np.ndarray, patch: np.ndarray | None,
                  label: str) -> Image.Image:
    yy, xx = np.nonzero(mask)
    pad = round(max(np.ptp(xx), np.ptp(yy)) * 0.18)
    box = (max(0, int(xx.min()) - pad), max(0, int(yy.min()) - pad),
           min(mask.shape[1], int(xx.max()) + pad + 1), min(mask.shape[0], int(yy.max()) + pad + 1))
    with Image.open(image_path) as source:
        crop = source.crop(box).convert("RGB")
    plate = mask[box[1]:box[3], box[0]:box[2]]
    patch_crop = None if patch is None else patch[box[1]:box[3], box[0]:box[2]]
    rgb = np.asarray(crop).copy()
    plate_edge = cv2.morphologyEx(plate, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) != 0
    rgb[plate_edge] = (0, 220, 60)
    if patch_crop is not None:
        patch_edge = cv2.morphologyEx(patch_crop, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) != 0
        rgb[patch_edge] = (255, 40, 210)
    tile = Image.new("RGB", (300, 310), "white")
    thumbnail = ImageOps.contain(Image.fromarray(rgb), (292, 280))
    tile.paste(thumbnail, ((300 - thumbnail.width) // 2, (280 - thumbnail.height) // 2))
    ImageDraw.Draw(tile).text((8, 286), label, fill="black")
    return tile


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing patch run: {output}")
    if sha256(METADATA) != METADATA_SHA256:
        raise ValueError("Canonical metadata hash differs from the frozen source")
    with REGISTER.open(newline="", encoding="utf-8-sig") as source:
        rows = [row for row in csv.DictReader(source) if row["modality"] == "nail"]
    if len(rows) != 135 or len({row["subject_id"] for row in rows}) != 135:
        raise ValueError("Expected 135 unique approved nail records")
    for row in rows:
        if row["review_status"] != "approved" or row["metadata_source_sha256"] != METADATA_SHA256:
            raise ValueError("Incomplete nail approval or metadata lineage")
        for path_field, hash_field in (("source_image_path", "source_image_sha256"),
                                       ("annotation_image_path", "annotation_image_sha256"),
                                       ("roi_path", "roi_sha256"), ("mask_path", "mask_sha256")):
            if sha256(project_path(row[path_field])) != row[hash_field]:
                raise ValueError(f"Approved input hash mismatch: {row['subject_id']}/{path_field}")
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    (output / "rois").mkdir(mode=0o700)
    (output / "masks").mkdir(mode=0o700)
    tiles = []
    records = []
    for row in sorted(rows, key=lambda item: item["subject_id"]):
        with Image.open(project_path(row["mask_path"])) as source:
            if source.mode != "L" or source.getextrema() != (0, 255):
                raise ValueError(f"Nonbinary approved mask: {row['subject_id']}")
            mask = np.asarray(source, dtype=np.uint8)
            size = source.size
        with Image.open(project_path(row["annotation_image_path"])) as source:
            if source.size != size:
                raise ValueError(f"TIFF/mask coordinate mismatch: {row['subject_id']}")
        full_roi = roi_polygon(project_path(row["roi_path"]).read_bytes())
        if not np.array_equal(raster_polygon(full_roi, size), mask):
            raise ValueError(f"Approved Fiji ROI/mask coordinate mismatch: {row['subject_id']}")
        patch, points, detail = place_patch(mask)
        record = {
            "subject_id": row["subject_id"], "original_image_filename": row["original_image_filename"],
            "source_image_path": row["source_image_path"], "source_image_sha256": row["source_image_sha256"],
            "annotation_image_path": row["annotation_image_path"],
            "annotation_image_sha256": row["annotation_image_sha256"],
            "approved_roi_path": row["roi_path"], "approved_roi_sha256": row["roi_sha256"],
            "approved_mask_path": row["mask_path"], "approved_mask_sha256": row["mask_sha256"],
            "status": "generated_unreviewed" if patch is not None else "needs_geometric_review",
            **detail,
        }
        if patch is not None:
            if np.any((patch != 0) & (mask == 0)):
                raise AssertionError("Patch extends beyond the approved mask")
            roi_bytes = encode_roi(points, *size)
            if roi_polygon(roi_bytes) != points or not np.array_equal(raster_polygon(roi_polygon(roi_bytes), size), patch):
                raise AssertionError("Exported Fiji ROI does not round-trip to patch PNG geometry")
            base = Path(row["original_image_filename"]).stem
            roi_path = output / "rois" / f"{base}_central_10pct.roi"
            mask_path = output / "masks" / f"{base}_central_10pct.png"
            buffer = io.BytesIO()
            Image.fromarray(patch).save(buffer, format="PNG")
            _write_new(roi_path, roi_bytes)
            _write_new(mask_path, buffer.getvalue())
            record.update({"patch_roi_path": str(roi_path.relative_to(ROOT)), "patch_roi_sha256": sha256(roi_path),
                           "patch_mask_path": str(mask_path.relative_to(ROOT)), "patch_mask_sha256": sha256(mask_path)})
        else:
            record.update({"patch_roi_path": "", "patch_roi_sha256": "", "patch_mask_path": "", "patch_mask_sha256": ""})
        tiles.append(_gallery_tile(project_path(row["annotation_image_path"]), mask, patch,
                                   f"{len(tiles) + 1:03d} {record['status']}"))
        records.append(record)
    columns = 5
    gallery = Image.new("RGB", (columns * 300, math.ceil(len(tiles) / columns) * 310), "white")
    for index, tile in enumerate(tiles):
        gallery.paste(tile, ((index % columns) * 300, (index // columns) * 310))
    gallery.save(output / "all_overlays.jpg", quality=89, optimize=True)
    flagged = sum(bool(record["flags"]) or record["status"] != "generated_unreviewed" for record in records)
    summary = {"input_nails": len(records), "generated": sum(record["status"] == "generated_unreviewed" for record in records),
               "flagged_for_anatomical_or_geometric_review": flagged,
               "geometric_failures": sum(record["status"] != "generated_unreviewed" for record in records),
               "approval_status": "none_auto_approved", "area_fraction_target": AREA_FRACTION,
               "margin_fraction_of_projected_width": MARGIN_FRACTION_OF_WIDTH,
               "minimum_margin_pixels": MIN_MARGIN_PIXELS, "metadata_sha256": METADATA_SHA256,
               "register_sha256": sha256(REGISTER), "gallery": "all_overlays.jpg"}
    _write_new(output / "records.json", (json.dumps(records, indent=2) + "\n").encode())
    _write_new(output / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
