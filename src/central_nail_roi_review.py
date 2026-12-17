"""Local review of historical central-60% nail rectangles; no model inputs change.

The historical experiment saved per-subject geometry but no Fiji ROI or PNG.
``prepare`` reconstructs those exact 114 rectangles in an ignored workspace.
Human review revisions are separate, immutable files and are never promoted to
approved anatomical annotations or experiment results by this tool.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from src.local_nail_central_roi_experiment import central_rectangle
from src.local_nail_patch_extraction import roi_polygon, raster_polygon
from src.nail_bed_annotation_pilot import (
    binary_png, imagej_roi_bytes, polygon_points, render_image,
)

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/raw/local/metadata/frozen_2026-10-07/AIMA Patients Metadata - Sheet1 values.csv"
METADATA_SHA256 = "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d"
REGISTER = ROOT / "data/raw/local/annotations/manifests/anatomical_review_register.csv"
GEOMETRY = ROOT / "data/processed/local_nail_central_roi_2026-10-22_v1/roi_geometry.csv"
DEFAULT_OUTPUT = ROOT / "data/raw/local/annotations/reviews/central_60pct_2026-10-22_v1"
UI_FILE = Path(__file__).with_name("central_nail_roi_review.html")
REVIEWERS = ("reviewer_a", "reviewer_b")
STATUSES = ("not_started", "accepted_unchanged", "corrected", "unusable", "deferred")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Invalid CSV header: {path}")
        data = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in data):
        raise ValueError(f"Malformed CSV row: {path}")
    return data


def write_new(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(payload)


def json_new(path: Path, value: object) -> None:
    write_new(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def rectangle_points(rectangle: np.ndarray) -> list[list[int]]:
    yy, xx = np.nonzero(rectangle)
    return [[int(xx.min()), int(yy.min())], [int(xx.max()), int(yy.min())],
            [int(xx.max()), int(yy.max())], [int(xx.min()), int(yy.max())]]


def roi_and_mask(points: list[list[int]], width: int, height: int) -> tuple[bytes, bytes]:
    roi, rounded = imagej_roi_bytes(points, width, height)
    if roi_polygon(roi) != [tuple(point) for point in rounded]:
        raise ValueError("Fiji ROI round-trip changed polygon coordinates")
    png = binary_png(rounded, width, height)
    with Image.open(io.BytesIO(png)) as source:
        if source.size != (width, height) or source.mode != "L":
            raise ValueError("Export mask geometry changed")
        actual = np.asarray(source)
    expected = raster_polygon([tuple(point) for point in rounded], (width, height))
    if not np.array_equal(actual, expected):
        raise ValueError("Exported mask differs from saved Fiji polygon")
    return roi, png


def prepare(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"Review workspace already exists: {output}")
    if sha256(METADATA) != METADATA_SHA256:
        raise ValueError("Canonical metadata hash changed; stop")
    registered = [row for row in rows(REGISTER) if row["modality"] == "nail"
                  and row["review_status"] == "approved"]
    by_subject = {row["subject_id"]: row for row in registered}
    historical = rows(GEOMETRY)
    if len(registered) != 135 or len(by_subject) != 135:
        raise ValueError("Expected 135 unique approved nail annotations")
    if len(historical) != 114 or len({row["subject_id"] for row in historical}) != 114:
        raise ValueError("Expected 114 unique historical central-ROI geometry rows")
    if set(row["subject_id"] for row in historical) - by_subject.keys():
        raise ValueError("Historical geometry has no approved nail linkage")
    items: list[dict] = []
    candidates: list[tuple[str, bytes, bytes]] = []
    for historical_row in sorted(historical, key=lambda row: row["subject_id"]):
        subject = historical_row["subject_id"]
        row = by_subject[subject]
        if row["metadata_source_sha256"] != METADATA_SHA256:
            raise ValueError(f"Metadata provenance changed for {subject}")
        for path_key, hash_key in (("source_image_path", "source_image_sha256"),
                                   ("annotation_image_path", "annotation_image_sha256"),
                                   ("roi_path", "roi_sha256"), ("mask_path", "mask_sha256")):
            if sha256(project_path(row[path_key])) != row[hash_key]:
                raise ValueError(f"Source hash mismatch for {subject}: {path_key}")
        image_path = project_path(row["annotation_image_path"])
        mask_path = project_path(row["mask_path"])
        with Image.open(image_path) as image, Image.open(mask_path) as mask_image:
            if image.format != "TIFF" or mask_image.mode != "L" or image.size != mask_image.size:
                raise ValueError(f"TIFF/mask geometry mismatch for {subject}")
            width, height = image.size
            mask = np.asarray(mask_image)
        if not np.isin(mask, (0, 255)).all():
            raise ValueError(f"Full-nail mask is not binary for {subject}")
        rectangle = central_rectangle(mask, 0.6)
        points = rectangle_points(rectangle)
        if int(np.count_nonzero(mask)) != int(historical_row["full_mask_pixels"]):
            raise ValueError(f"Historical full-mask area changed for {subject}")
        if int(np.count_nonzero(rectangle)) != int(historical_row["rectangle_pixels"]):
            raise ValueError(f"Historical central rectangle changed for {subject}")
        if int(np.count_nonzero((rectangle != 0) & (mask != 0))) != int(historical_row["intersection_pixels"]):
            raise ValueError(f"Historical rectangle intersection changed for {subject}")
        roi, png = roi_and_mask(points, width, height)
        with Image.open(io.BytesIO(png)) as candidate_image:
            if not np.array_equal(np.asarray(candidate_image), rectangle):
                raise ValueError(f"Candidate ROI/mask differs from historical rectangle for {subject}")
        candidates.append((subject, roi, png))
        items.append({
            "subject_id": subject, "original_image_filename": row["original_image_filename"],
            "source_image_path": row["source_image_path"],
            "source_image_sha256": row["source_image_sha256"],
            "annotation_image_path": row["annotation_image_path"],
            "annotation_image_sha256": row["annotation_image_sha256"],
            "full_nail_roi_path": row["roi_path"], "full_nail_roi_sha256": row["roi_sha256"],
            "full_nail_mask_path": row["mask_path"], "full_nail_mask_sha256": row["mask_sha256"],
            "width": width, "height": height, "candidate_points": points,
            "candidate_roi": f"candidates/{subject}.roi",
            "candidate_mask": f"candidates/{subject}_mask.png",
            "candidate_roi_sha256": hashlib.sha256(roi).hexdigest(),
            "candidate_mask_sha256": hashlib.sha256(png).hexdigest(),
            "historical_outer_fold": int(historical_row["outer_fold"]),
            "historical_geometry_row": historical_row,
        })
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.mkdir(mode=0o700)
    (output / "candidates").mkdir(mode=0o700)
    for reviewer in REVIEWERS:
        (output / reviewer / "revisions").mkdir(parents=True, mode=0o700)
    for subject, roi, png in candidates:
        write_new(output / "candidates" / f"{subject}.roi", roi)
        write_new(output / "candidates" / f"{subject}_mask.png", png)
    manifest = {
        "status": "unreviewed_geometric_candidates",
        "scope": "114 subjects in historical central-60% experiment; not the 21 additional approved nails",
        "method": "exact src.local_nail_central_roi_experiment.central_rectangle(mask, 0.6); axis-aligned approved-mask bounding-box crop",
        "metadata_path": str(METADATA), "metadata_sha256": METADATA_SHA256,
        "register_path": str(REGISTER), "register_sha256": sha256(REGISTER),
        "historical_geometry_path": str(GEOMETRY), "historical_geometry_sha256": sha256(GEOMETRY),
        "items": items,
    }
    json_new(output / "candidate_manifest.json", manifest)
    return {"loaded": len(items), "output": str(output)}


def load_manifest(output: Path) -> dict:
    manifest = json.loads((output / "candidate_manifest.json").read_text())
    items = manifest["items"]
    if len(items) != 114 or len({item["subject_id"] for item in items}) != 114:
        raise ValueError("Review candidate manifest is invalid")
    return manifest


def latest_revision(output: Path, reviewer: str, subject: str) -> tuple[dict | None, str | None]:
    files = sorted((output / reviewer / "revisions").glob(f"{subject}_*.json"))
    if not files:
        return None, None
    path = files[-1]
    return json.loads(path.read_text()), sha256(path)


def check_revision(value: object, item: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Review must be a JSON object")
    status = value.get("status")
    if status not in STATUSES[1:]:
        raise ValueError("Choose accepted unchanged, corrected, unusable, or deferred")
    notes = value.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 1500:
        raise ValueError("Notes must be text of at most 1500 characters")
    if status in {"unusable", "deferred"} and not notes.strip():
        raise ValueError("Unusable and deferred reviews require a reason")
    points = polygon_points(value.get("points"), item["width"], item["height"], 3)
    if any(not float(coordinate).is_integer() for point in points for coordinate in point):
        raise ValueError("Review vertices must have exact integer source-image coordinates")
    points = [[int(x), int(y)] for x, y in points]
    unchanged = points == item["candidate_points"]
    if status == "accepted_unchanged" and not unchanged:
        raise ValueError("Accept unchanged requires the original candidate; reset or choose corrected")
    if status == "corrected" and unchanged:
        raise ValueError("Corrected requires a polygon edit; choose accepted unchanged")
    return {"status": status, "notes": notes.strip(), "points": points}


def save_revision(output: Path, reviewer: str, item: dict, value: object,
                  base_revision_sha256: str | None) -> dict:
    if reviewer not in REVIEWERS:
        raise ValueError("Unknown reviewer")
    subject = item["subject_id"]
    latest, current_hash = latest_revision(output, reviewer, subject)
    if base_revision_sha256 != current_hash:
        raise RuntimeError("A newer revision exists; reload before saving")
    review = check_revision(value, item)
    roi, png = roi_and_mask(review["points"], item["width"], item["height"])
    # Source and candidate checks prevent a saved review from silently drifting.
    for path_key, hash_key in (("source_image_path", "source_image_sha256"),
                               ("annotation_image_path", "annotation_image_sha256"),
                               ("full_nail_roi_path", "full_nail_roi_sha256"),
                               ("full_nail_mask_path", "full_nail_mask_sha256")):
        if sha256(project_path(item[path_key])) != item[hash_key]:
            raise ValueError(f"Approved source changed: {path_key}")
    if sha256(output / item["candidate_roi"]) != item["candidate_roi_sha256"] or sha256(output / item["candidate_mask"]) != item["candidate_mask_sha256"]:
        raise ValueError("Generated candidate changed")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stem = f"{subject}_{stamp}_{uuid.uuid4().hex}"
    folder = output / reviewer / "revisions"
    export_dir = folder / f"{stem}.exports"
    export_dir.mkdir(mode=0o700)
    roi_name, mask_name = "reviewed.roi", "reviewed_mask.png"
    write_new(export_dir / roi_name, roi)
    write_new(export_dir / mask_name, png)
    record = {
        "subject_id": subject, "reviewer": reviewer,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parent_revision_sha256": current_hash,
        "source_image_sha256": item["source_image_sha256"],
        "annotation_image_sha256": item["annotation_image_sha256"],
        "full_nail_roi_sha256": item["full_nail_roi_sha256"],
        "full_nail_mask_sha256": item["full_nail_mask_sha256"],
        "candidate_roi_sha256": item["candidate_roi_sha256"],
        "candidate_mask_sha256": item["candidate_mask_sha256"],
        "image_size": [item["width"], item["height"]],
        "approval_scope": "reviewed_geometric_central_60pct_variant_only",
        "review": review,
        "exports": {"directory": export_dir.name,
                    roi_name: hashlib.sha256(roi).hexdigest(),
                    mask_name: hashlib.sha256(png).hexdigest()},
    }
    path = folder / f"{stem}.json"
    json_new(path, record)
    return {"saved": True, "revision_sha256": sha256(path),
            "revision_path": str(path), "export_dir": str(export_dir)}


def status(output: Path, reviewer: str) -> dict[str, int]:
    if reviewer not in REVIEWERS:
        raise ValueError("Unknown reviewer")
    counts = {name: 0 for name in STATUSES}
    for item in load_manifest(output)["items"]:
        revision, _ = latest_revision(output, reviewer, item["subject_id"])
        counts[revision["review"]["status"] if revision else "not_started"] += 1
    return counts


def verify(output: Path) -> dict[str, int]:
    items = load_manifest(output)["items"]
    checked = 0
    revisions = 0
    for item in items:
        subject = item["subject_id"]
        for key, hash_key in (("source_image_path", "source_image_sha256"),
                              ("annotation_image_path", "annotation_image_sha256"),
                              ("full_nail_roi_path", "full_nail_roi_sha256"),
                              ("full_nail_mask_path", "full_nail_mask_sha256")):
            if sha256(project_path(item[key])) != item[hash_key]:
                raise ValueError(f"Source integrity mismatch: {subject} {key}")
        with Image.open(project_path(item["annotation_image_path"])) as image, Image.open(project_path(item["full_nail_mask_path"])) as full_mask:
            if image.size != full_mask.size or image.size != (item["width"], item["height"]):
                raise ValueError(f"TIFF/full-mask size changed: {subject}")
        for roi_path, mask_path, points in [
            (output / item["candidate_roi"], output / item["candidate_mask"], item["candidate_points"]),
        ]:
            verify_export(roi_path, mask_path, points, item["width"], item["height"])
        for reviewer in REVIEWERS:
            for path in (output / reviewer / "revisions").glob(f"{subject}_*.json"):
                record = json.loads(path.read_text())
                if record["subject_id"] != subject or record["reviewer"] != reviewer:
                    raise ValueError(f"Revision linkage changed: {path}")
                for key in ("source_image_sha256", "annotation_image_sha256", "full_nail_roi_sha256",
                            "full_nail_mask_sha256", "candidate_roi_sha256", "candidate_mask_sha256"):
                    if record[key] != item[key]:
                        raise ValueError(f"Revision source hash changed: {path} {key}")
                if record["image_size"] != [item["width"], item["height"]]:
                    raise ValueError(f"Revision image size changed: {path}")
                check_revision(record["review"], item)
                directory = path.with_suffix(".exports")
                if record["exports"]["directory"] != directory.name:
                    raise ValueError(f"Revision export linkage changed: {path}")
                for name in ("reviewed.roi", "reviewed_mask.png"):
                    if sha256(directory / name) != record["exports"][name]:
                        raise ValueError(f"Revision export hash changed: {directory / name}")
                verify_export(directory / "reviewed.roi", directory / "reviewed_mask.png",
                              record["review"]["points"], item["width"], item["height"])
                revisions += 1
        checked += 1
    return {"candidates_verified": checked, "review_revisions_verified": revisions}


def verify_export(roi_path: Path, mask_path: Path, points: list[list[int]], width: int, height: int) -> None:
    roi = roi_path.read_bytes()
    if roi_polygon(roi) != [tuple(point) for point in points]:
        raise ValueError(f"Fiji ROI coordinates mismatch: {roi_path}")
    with Image.open(mask_path) as source:
        if source.mode != "L" or source.size != (width, height):
            raise ValueError(f"Binary mask dimensions/mode mismatch: {mask_path}")
        mask = np.asarray(source)
    if not np.array_equal(mask, raster_polygon([tuple(point) for point in points], (width, height))):
        raise ValueError(f"ROI raster differs from PNG: {mask_path}")


def serve(output: Path, reviewer: str, port: int) -> None:
    if reviewer not in REVIEWERS:
        raise ValueError("Unknown reviewer")
    manifest = load_manifest(output)
    items = {item["subject_id"]: item for item in manifest["items"]}

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, code: int, payload: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, code: int, value: object) -> None:
            self.send_bytes(code, json.dumps(value).encode(), "application/json; charset=utf-8")

        def valid_host(self) -> bool:
            return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self) -> None:  # noqa: N802
            if not self.valid_host():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            parts = urlparse(self.path).path.strip("/").split("/")
            if parts == [""]:
                self.send_bytes(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif parts == ["api", "items"]:
                self.send_json(200, {"reviewer": reviewer, "items": [
                    {"subject_id": item["subject_id"], "original_image_filename": item["original_image_filename"],
                     "status": (latest_revision(output, reviewer, item["subject_id"])[0] or {}).get("review", {}).get("status", "not_started")}
                    for item in manifest["items"]], "counts": status(output, reviewer)})
            elif len(parts) in (3, 4) and parts[:2] == ["api", "item"] and parts[2] in items:
                item = items[parts[2]]
                if len(parts) == 3:
                    revision, digest = latest_revision(output, reviewer, parts[2])
                    self.send_json(200, {"subject_id": parts[2], "filename": item["original_image_filename"],
                                         "width": item["width"], "height": item["height"],
                                         "candidate_points": item["candidate_points"],
                                         "review": revision["review"] if revision else None,
                                         "revision_sha256": digest})
                elif parts[3] == "image.png":
                    self.send_bytes(200, render_image(project_path(item["annotation_image_path"])), "image/png")
                elif parts[3] == "full_mask.png":
                    self.send_bytes(200, (project_path(item["full_nail_mask_path"])).read_bytes(), "image/png")
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            else:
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
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 100_000:
                    raise ValueError("Invalid request length")
                payload = json.loads(self.rfile.read(size))
                result = save_revision(output, reviewer, items[parts[2]], payload.get("review"),
                                       payload.get("base_revision_sha256"))
                self.send_json(201, result)
            except RuntimeError as error:
                self.send_json(409, {"error": str(error)})
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Central 60% review ({reviewer}): http://127.0.0.1:{port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "serve", "status", "verify"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reviewer", choices=REVIEWERS, default="reviewer_a")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.output), indent=2))
    elif args.action == "serve":
        serve(args.output, args.reviewer, args.port)
    elif args.action == "status":
        print(json.dumps(status(args.output, args.reviewer), indent=2))
    else:
        print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
