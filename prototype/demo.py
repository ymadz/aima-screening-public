"""Resolve only the two panel-cleared tissue regions from the private figure receipt."""
import csv
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from prototype.runtime import ROOT, Gate, augmentation_file
from src.local_color_features import local_pixels
from src.local_eyelid_validation import load_manual_pair
from src.local_nail_patch_extraction import raster_polygon, roi_polygon


@lru_cache(maxsize=1)
def load_demo() -> dict:
    gate = Gate()
    report = gate(ROOT / "thesis-consolidation/scientific-clarity-2026-11-29/04-Workflow-demonstration.md",
                  "500d742de4b97a6ca1b96cdac31327bb65c19b84ac50267f3b567e4b5459e77d")
    paths = dict(re.findall(r"--(eyelid|nail)-image (data/[^\s]+\.tiff)", report.read_text()))
    with gate(ROOT / "data/raw/local/annotations/manifests/annotation_manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    pair = {}
    subjects = set()
    for site in ("eyelid", "nail"):
        row, = [r for r in rows if r["modality"] == site and r["annotation_image_path"] == paths[site]]
        if row["annotation_status"] != "approved" or row["reviewed_status"] != "approved":
            raise ValueError("Figure pair approval changed.")
        subjects.add(row["subject_id"])
        for file, digest in (("source_image_path","original_source_sha256"), ("annotation_image_path","annotation_image_sha256"),
                             ("roi_path","roi_sha256"), ("mask_path","mask_sha256")):
            gate(ROOT / row[file], row[digest])
        rgb, mask = load_manual_pair(ROOT / paths[site], ROOT / row["mask_path"])
        points = np.array(roi_polygon((ROOT / row["roi_path"]).read_bytes()))
        h, w = mask.shape
        np.testing.assert_array_equal(raster_polygon(list(map(tuple, points.tolist())), (w,h)), mask)
        central = None
        if site == "nail":
            rgb, _, _ = local_pixels(ROOT, row)
            inventory = json.loads(augmentation_file(gate,"audit/input_source_inventory.json").read_text())
            records = {Path(item["path"]): item["sha256"] for item in inventory}
            central_path, = [p for p in records if p.name == "reviewed.roi" and p.parent.name.startswith(row["subject_id"]+"_")]
            central = np.array(roi_polygon(gate(central_path,records[central_path]).read_bytes()))
            mask_path = central_path.with_name("reviewed_mask.png")
            with Image.open(gate(mask_path, records[mask_path])) as im:
                checked = np.asarray(im)
                np.testing.assert_array_equal(raster_polygon(list(map(tuple, central.tolist())), (w,h)), checked)
                if np.any((checked > 0) & (mask == 0)):
                    raise ValueError("Central review extends beyond the plate.")
        # Bound the display to the approved tissue example and its immediate margin.
        margin = int(max(np.ptp(points, axis=0)) * .12) + 4
        left, top = np.maximum(points.min(axis=0)-margin, 0)
        right, bottom = np.minimum(points.max(axis=0)+margin+1, [w,h])
        origin = [left,top]
        pair[site] = {"rgb": rgb[top:bottom,left:right].copy(), "points": (points-origin).tolist(),
                      "central": (central-origin).tolist() if central is not None else []}
    if len(subjects) != 1:
        raise ValueError("Figure examples are from different participants.")
    gate.unchanged()
    return pair
