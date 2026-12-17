"""Load selected development segmenters and propose editable native outlines."""
import json
from pathlib import Path

from experiments.segmentation.local_editable_roi.development import (
    AMENDMENT, load_checkpoint, outline, predict_canvas,
)
from experiments.segmentation.local_editable_roi.geometry import Letterbox
from experiments.segmentation.local_editable_roi.identity_review import DATASET_SHA
from experiments.segmentation.local_editable_roi.prepare import PRIVATE, ROOT, snapshot
from experiments.segmentation.local_editable_roi.protocol import read_verified_protocol
from src.local_eyelid_validation import sha256


class Segmenter:
    def __init__(self, bundle):
        bundle = Path(bundle).resolve()
        if not bundle.is_relative_to(PRIVATE.resolve()):
            raise ValueError("Use a private segmentation deployment receipt.")
        self.protocol, digest = read_verified_protocol(DATASET_SHA)
        record = json.loads(bundle.read_text())
        if (record["protocol_sha256"] != digest or record["amendment_sha256"] != sha256(AMENDMENT)
                or record["role"] != "development_prototype_segmentation_full_cohort"):
            raise ValueError("The segmentation receipt has unexpected study provenance.")
        self.recipe = self.protocol["recipe"]
        self.models = {}
        for site in ("eyelid", "nail"):
            entry = record["models"][site]
            checkpoint = ROOT / entry["checkpoint_path"]
            if not checkpoint.resolve().is_relative_to(bundle.parent.resolve()):
                raise ValueError("The segmentation checkpoint must belong to the development run.")
            snapshot(checkpoint, entry["sha256"])
            arm = entry["arm"]
            self.models[site] = (arm, load_checkpoint(checkpoint, arm, self.recipe, "cpu"))

    def __call__(self, rgb, site):
        arm, model = self.models[site]
        size = self.recipe["preprocessing"]["canvas_by_site"][site]
        box = Letterbox.from_shape(*rgb.shape[:2], size)
        probability = predict_canvas(model, arm, self.recipe, box.encode(rgb), box, "cpu")
        restored = box.restore(probability) >= self.recipe["evaluation"]["probability_cutoff_after_native_restoration"]
        points, _, reason = outline(rgb, restored, self.protocol["evaluation"])
        return {"points": points, "manual_fallback": reason, "architecture": arm}
