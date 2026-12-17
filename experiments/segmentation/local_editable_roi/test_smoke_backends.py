"""Optional synthetic CPU/MPS rehearsal for all six model and site combinations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from .evaluate import measure
from .geometry import preprocess
from .identity_review import DATASET_SHA
from .protocol import read_verified_protocol
from .smoke import ARMS, contour_roundtrip, neural, trees


@unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple MPS")
class SmokeBackendTests(unittest.TestCase):
    def test_fit_roundtrip(self):
        torch.set_num_threads(2)
        lock, _ = read_verified_protocol(DATASET_SHA)
        config = lock["recipe"]
        rng = np.random.default_rng(15)
        for site, size in config["preprocessing"]["canvas_by_site"].items():
            examples = []
            for i in range(5):
                height, width = 450 + i * 3, 620 + i * 5
                rgb = rng.integers(10, 130, (height, width, 3), dtype=np.uint8)
                mask = np.zeros((height, width), np.uint8)
                mask[120 + i:198 + i, 180:355] = 255
                rgb[mask > 0, 1] = 177
                examples.append((rgb, mask > 0, *preprocess(rgb, mask, size)))
            for arm in ARMS:
                with self.subTest(site=site, arm=arm), TemporaryDirectory() as path:
                    base = Path(path)
                    training, evaluation = examples[:-1], examples[-1]
                    if arm == "extra_trees":
                        p, _ = trees(config, training, evaluation, base / "model.joblib", 20261204)
                    else:
                        p, result = neural(config, arm, training, evaluation, base / "model.pt", 20261204, "mps")
                        self.assertTrue(all(np.isfinite(result["losses"])))
                        self.assertTrue(all(g > 0 for g in result["gradient_norms"]))
                    rgb, truth, _, _, _, box = evaluation
                    native = box.restore(p) >= .5
                    self.assertEqual(native.shape, truth.shape)
                    oracle, geometry = contour_roundtrip(rgb, truth, lock["evaluation"])
                    self.assertEqual(geometry["status"], "proposal")
                    self.assertEqual(measure(truth, oracle)["dice"], 1)
                    self.assertGreaterEqual(measure(truth, native)["dice"], 0)
