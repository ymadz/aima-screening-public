"""Identify byte-exact development uploads without indexing or retaining new files."""
import csv
from functools import lru_cache
from hashlib import sha256

from prototype.runtime import ROOT, Gate
from src.local_color_features import local_pixels
from src.local_eyelid_validation import load_manual_pair

MANIFEST = ROOT / "data/raw/local/annotations/manifests/annotation_manifest.csv"
MANIFEST_SHA = "4833239e36f8f6d8c1f4c013dc4a81914276f11c659aa8a41fcf120d7ae77f9c"


@lru_cache(maxsize=1)
def index():
    gate = Gate()
    by_hash = {}
    with gate(MANIFEST, MANIFEST_SHA).open() as stream:
        for row in csv.DictReader(stream):
            if row["annotation_status"] != "approved" or row["reviewed_status"] != "approved":
                continue
            for key in ("original_source_sha256", "annotation_image_sha256"):
                by_hash.setdefault(row[key], []).append(row)
    return by_hash


def registered_render(payload, site):
    matches = index().get(sha256(payload).hexdigest())
    if matches is None:
        return None
    if len(matches) != 1 or matches[0]["modality"] != site:
        raise ValueError("The registered photograph does not uniquely match the selected site.")
    row = matches[0]
    gate = Gate()
    for key, digest in (("source_image_path","original_source_sha256"),("annotation_image_path","annotation_image_sha256"),
                        ("mask_path","mask_sha256")):
        gate(ROOT / row[key], row[digest])
    if site == "eyelid":
        rgb, _ = load_manual_pair(ROOT / row["annotation_image_path"], ROOT / row["mask_path"])
    else:
        rgb, _, _ = local_pixels(ROOT, row)
    gate.unchanged()
    return rgb, "Byte-matched development image · archived native research raster", row["subject_id"]
