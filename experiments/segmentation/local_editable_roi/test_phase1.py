"""Focused synthetic checks for the frozen Phase 1 contracts."""
import copy
import unittest

import numpy as np
import torch

from .evaluate import held_out_predictions, measure
from .geometry import Letterbox, augment, preprocess
from .models import StandardUNet, masked_dice_bce
from .scopes import make_scopes, verify_scopes


class GeometryTests(unittest.TestCase):
    def test_landscape_and_portrait_native_alignment(self):
        for shape in ((801, 1177), (1177, 801), (619, 619)):
            for size in (256, 384, 512):
                with self.subTest(shape=shape, size=size):
                    mask = np.zeros(shape, np.uint8)
                    mask[143:286, 202:380] = 255
                    rgb = np.repeat(mask[..., None], 3, axis=2)
                    square, target, valid, box = preprocess(rgb, mask, size)
                    self.assertTrue(np.isin(square, range(256)).all())
                    self.assertFalse((target & ~valid).any())
                    self.assertEqual(int(valid.sum()), box.height * box.width)
                    pixels = np.array([[0, 0], [shape[1]-1, shape[0]-1], [202, 143]])
                    np.testing.assert_allclose(box.to_native(box.to_canvas(pixels)), pixels, atol=1e-10)
                    probability = np.where(valid, target, True).astype(np.float32)
                    restored = box.restore(probability) >= .5
                    result = measure(mask > 0, restored)
                    self.assertGreater(result["dice"], .97)

    def test_training_flip_preserves_alignment_and_pad(self):
        rgb = np.zeros((64, 64, 3), np.uint8)
        target = np.zeros((64, 64), bool)
        target[20:29, 5:16] = True
        rgb[target] = 255
        valid = np.zeros_like(target)
        valid[3:61, 1:63] = True
        settings = {"rotation_degrees_uniform": [0, 0], "scale_uniform": [1, 1],
                    "horizontal_flip_probability": 1, "brightness_multiplier_uniform": [1, 1]}
        image, mask, support = augment(rgb, target, valid, np.random.default_rng(7), settings)
        np.testing.assert_array_equal(mask, target[:, ::-1])
        np.testing.assert_array_equal(image[..., 0] > 0, mask)
        np.testing.assert_array_equal(support, valid[:, ::-1])

    def test_reject_wrong_shape_and_nonfinite_probability(self):
        box = Letterbox.from_shape(200, 400, 256)
        with self.assertRaises(ValueError):
            box.encode(np.zeros((400, 200)))
        with self.assertRaises(ValueError):
            box.restore(np.full((256, 256), np.nan))

    def test_surface_metrics_and_missing_proposal(self):
        truth = np.zeros((100, 150), bool)
        truth[20:39, 30:55] = True
        same = measure(truth, truth)
        self.assertEqual((same["dice"], same["surface_dice"], same["hd95_fraction"]), (1, 1, 0))
        missing = measure(truth, np.zeros_like(truth))
        self.assertEqual(missing["dice"], 0)
        self.assertTrue(missing["empty"])
        self.assertIsNone(missing["hd95_fraction"])


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.anchor = {str(i): i // 2 + 1 for i in range(10)}
        self.labels = {s: int(s) % 2 for s in self.anchor}
        keys = ("original_source_sha256", "annotation_image_sha256", "mask_sha256", "roi_sha256")
        self.cases = [{"subject_id": s, "outer_fold": f, "modality": site,
                       **{k: f"{s}-{site}-{k}" for k in keys}}
                      for s, f in self.anchor.items() for site in ("nail", "eyelid")]
        self.scopes = make_scopes(self.cases, self.anchor, self.labels, 20261204)

    def test_reject_inner_leakage(self):
        wrong = copy.deepcopy(self.scopes)
        wrong["1"]["inner"][0]["train"].append(wrong["1"]["test"][0])
        with self.assertRaises(ValueError):
            verify_scopes(self.cases, wrong)

    def test_reject_cross_modality_and_asset_identity_conflicts(self):
        wrong = copy.deepcopy(self.cases)
        wrong[0]["outer_fold"] = 2
        with self.assertRaises(ValueError):
            verify_scopes(wrong, self.scopes)
        wrong = copy.deepcopy(self.cases)
        wrong[0]["mask_sha256"] = wrong[-1]["mask_sha256"]
        with self.assertRaises(ValueError):
            verify_scopes(wrong, self.scopes)

    def test_evaluation_rejects_leaked_fit_and_dropped_abstention(self):
        ledger = {"freeze_sha256": "fixture", "fits": [], "predictions": []}
        for f, scope in self.scopes.items():
            for site in ("nail", "eyelid"):
                fit_id = f"{f}-{site}"
                ledger["fits"].append({"fit_id": fit_id, "modality": site, "outer_fold": int(f),
                                       "train_subjects": scope["train"], "selection_subjects": []})
                ledger["predictions"].extend({"subject_id": s, "modality": site, "fit_id": fit_id,
                                              "status": "abstained"} for s in scope["test"])
        self.assertEqual(len(held_out_predictions(self.cases, self.scopes, ledger, "fixture")), 20)
        wrong = copy.deepcopy(ledger)
        wrong["fits"][0]["selection_subjects"] = ["0"]
        with self.assertRaises(ValueError):
            held_out_predictions(self.cases, self.scopes, wrong, "fixture")
        ledger["predictions"].pop()
        with self.assertRaises(ValueError):
            held_out_predictions(self.cases, self.scopes, ledger, "fixture")


class ModelTests(unittest.TestCase):
    def test_unet_shape_and_pad_masked_gradient(self):
        model = StandardUNet(base_channels=8)
        logits = model(torch.zeros((2, 3, 64, 64))).detach().requires_grad_()
        self.assertEqual(logits.shape, (2, 1, 64, 64))
        target = torch.zeros_like(logits)
        valid = torch.ones_like(logits)
        valid[..., :4, :] = 0
        masked_dice_bce(logits, target, valid).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[..., :4, :].abs().sum().item(), 0)
