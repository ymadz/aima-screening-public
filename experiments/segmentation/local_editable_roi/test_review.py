"""Synthetic tests for reviewer provenance, training gate and native polygons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .evaluate import measure
from .identity_review import ASSET_PINS, history, review_status, save_decision
from .smoke import check_identity, contour_roundtrip


def fixture_pair():
    return (*[{"subject_id": f"fixture-{i}", "modality": "nail", "outer_fold": i,
               **{k: f"fake-{i}-{k}" for k in ASSET_PINS},
               "source_image_path": "fixture.dng", "annotation_image_path": "fixture.tiff",
               "roi_path": "fixture.roi", "mask_path": "fixture.png"} for i in (1, 2)], 4)


class ReviewTests(unittest.TestCase):
    def test_revision_and_identity_gate(self):
        pair = fixture_pair()
        pairs = {"pair-01": pair}
        request = {"decision": "different", "evidence": "coding_register", "notes": "Synthetic receipt.",
                   "authorized": True, "previous_sha256": None}
        with TemporaryDirectory() as path, patch(
            "experiments.segmentation.local_editable_roi.identity_review.snapshot"
        ):
            directory = Path(path)
            with self.assertRaisesRegex(ValueError, "blocks fitting"):
                check_identity(pairs, directory)
            with self.assertRaisesRegex(ValueError, "documentary"):
                save_decision(directory, "pair-01", pair, "fixture", {**request, "evidence": "pending"})
            first = save_decision(directory, "pair-01", pair, "fixture", request)
            self.assertEqual(check_identity(pairs, directory), {"pair-01": first["sha256"]})
            self.assertEqual(review_status(pairs, directory), {"different": 1})
            with self.assertRaisesRegex(ValueError, "Another decision"):
                save_decision(directory, "pair-01", pair, "fixture", request)
            second = save_decision(directory, "pair-01", pair, "fixture", {
                **request, "decision": "linkage", "previous_sha256": first["sha256"]})
            self.assertEqual(len(history(directory, "pair-01", pair)), 2)
            self.assertEqual(second["previous_sha256"], first["sha256"])
            with self.assertRaisesRegex(ValueError, "blocks fitting"):
                check_identity(pairs, directory)
            latest = sorted(directory.glob("pair-01_*.json"))[-1]
            fake = json.loads(latest.read_text())
            fake["pair"][0]["mask_sha256"] = "wrong"
            latest.write_text(json.dumps(fake))
            with self.assertRaisesRegex(ValueError, "provenance"):
                history(directory, "pair-01", pair)

    def test_polygon_fidelity_and_fallback(self):
        settings = {"polygon_vertex_limit": 300, "contour_epsilon_native_px": [.5, 1, 2],
                    "polygon_mask_fidelity_dice": .98}
        rgb = np.zeros((160, 240, 3), np.uint8)
        target = np.zeros(rgb.shape[:2], bool)
        target[32:91, 50:138] = True
        polygon, result = contour_roundtrip(rgb, target, settings)
        self.assertEqual(result["status"], "proposal")
        self.assertEqual(measure(target, polygon)["dice"], 1)
        target[43:53, 65:75] = False
        self.assertIsNone(contour_roundtrip(rgb, target, settings)[0])


if __name__ == "__main__":
    unittest.main()
