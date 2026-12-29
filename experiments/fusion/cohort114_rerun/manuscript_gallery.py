"""Central-region thumbnails for the one participant reviewed after the 113-person analyses.

Placement is derived from that participant's existing plate thumbnail so the new images align
with it. Writes two images into the ignored generated folder; prints checks only.
"""
from __future__ import annotations

import importlib.util
import io
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "generated/manuscript-114-2026-12-16"


def main() -> None:
    os.umask(0o077)
    spec = importlib.util.spec_from_file_location("refit114", HERE / "run.py")
    refit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refit)
    import csv
    reviewed = {i["subject_id"]: i for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"]}
    with np.load(refit.AUG / "nail_inputs_private.npz", allow_pickle=False) as a:
        added = sorted(set(reviewed) - set(a["subjects"].tolist()))
    if len(added) != 1:
        raise ValueError("Expected one added participant")
    subject = added[0]
    code = (OUT / "plate_thumb.code").read_text().strip()
    print("table row code matches the added record:", code.lower() in subject.lower())
    with (refit.ANNOTATIONS / "annotation_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        row = next(r for r in csv.DictReader(handle) if r["modality"] == "nail" and r["subject_id"] == subject)
    rgb, plate, _ = refit.local_pixels(ROOT, row)
    item = reviewed[subject]
    revision, _ = refit.review.latest_revision(refit.review.DEFAULT_OUTPUT, "reviewer_a", subject)
    _, png = refit.review.roi_and_mask(revision["review"]["points"], item["width"], item["height"])
    central = np.asarray(Image.open(io.BytesIO(png))).copy()

    thumb = np.asarray(Image.open(OUT / "plate_thumb.png").convert("L"))
    height, width = thumb.shape

    def box(mask):
        ys, xs = np.where(mask > 0)
        return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

    tx0, ty0, tx1, ty1 = box(thumb > 127)
    x0, y0, x1, y1 = box(plate)
    scale_x, scale_y = (tx1 - tx0) / (x1 - x0), (ty1 - ty0) / (y1 - y0)

    def place(image, resample):
        return image.transform((width, height), Image.AFFINE,
                               (1 / scale_x, 0, x0 - tx0 / scale_x, 0, 1 / scale_y, y0 - ty0 / scale_y),
                               resample=resample)

    smooth = Image.fromarray((plate > 0).astype("uint8") * 255).resize(
        (max(1, round(plate.shape[1] * scale_x)), max(1, round(plate.shape[0] * scale_y))), Image.LANCZOS)
    del smooth
    mask_small = place(Image.fromarray((central > 0).astype("uint8") * 255), Image.NEAREST)
    check = np.asarray(place(Image.fromarray((plate > 0).astype("uint8") * 255), Image.NEAREST)) > 127
    agreement = float((check == (thumb > 127)).mean())
    print("plate placement agrees with existing thumbnail:", round(agreement, 4))
    if agreement < .97:
        raise ValueError("Could not align thumbnails")
    colour = place(Image.fromarray(rgb), Image.BICUBIC).convert("RGBA")
    colour.putalpha(mask_small)
    mask_small.save(OUT / "central_mask_thumb.png")
    colour.save(OUT / "central_roi_thumb.png")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
