"""Failure and invariance tests for patient scopes and nested fusion selection."""
from pathlib import Path
import sys
import unittest
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.fusion.dual_site_optimization import modeling as m
from experiments.fusion.dual_site_optimization.run import select


class NestedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threadpool_limits(1)
        rng = np.random.default_rng(531)
        n = 90
        cls.data = {"subjects": np.asarray([str(i) for i in range(n)]),
                    "y": (np.arange(n) % 5 == 0).astype(int),
                    "eye": rng.normal(size=(n, 594)), "nail": rng.normal(size=(n, 576)),
                    "rgb": rng.normal(size=(n, 21)), "rgb_corrected": rng.normal(size=(n, 21)),
                    "nail_lab": rng.normal(size=(n, 3))}

    def test_weights_preserve_total_patient_loss(self):
        for scheme in ("natural", "moderate", "balanced"):
            self.assertAlmostEqual(m.weights(self.data["y"], scheme).sum(), 90)
        w = m.weights(self.data["y"], "balanced")
        self.assertAlmostEqual(w[self.data["y"] == 0].sum(), w[self.data["y"] == 1].sum())

    def test_thresholds_respect_training_constraints(self):
        y = self.data["y"]
        p = np.linspace(0, 1, len(y))
        for record in m.thresholds(y, p).values():
            self.assertTrue(record["feasible"])
            self.assertGreaterEqual(record["specificity"], .7)
            self.assertLessEqual(record["referral_rate"], .4)

    def test_scope_violation_is_rejected(self):
        engine = m.Engine(self.data, 531, np.arange(72))
        with self.assertRaises(ValueError):
            engine.guard(np.array([0, 72]), np.array([73]), "leak")
        with self.assertRaises(ValueError):
            engine.guard(np.array([0, 1]), np.array([1, 2]), "overlap")

    def test_held_out_labels_cannot_change_stacking_calibration_or_feature_fit(self):
        train, test = np.arange(72), np.arange(72, 90)
        altered = {**self.data, "y": self.data["y"].copy()}
        altered["y"][test] = 1 - altered["y"][test]
        specs = m.specifications()
        chosen = [next(s for s in specs if s["kind"] == kind and
                       (kind != "prob" or s["calibration"] == "sigmoid"))
                  for kind in ("stack", "prob", "feature")]
        for spec in chosen:
            first, second = m.Engine(self.data, 531, train), m.Engine(altered, 531, train)
            a, b = first.fit(spec, train, test), second.fit(spec, train, test)
            np.testing.assert_array_equal(m.predict(a, self.data, test), m.predict(b, altered, test))
            self.assertTrue(all(set(r["train"]) <= set(train) for r in first.scopes))

    def test_pca_and_scalers_use_only_training_patients(self):
        train, test = np.arange(72), np.arange(72, 90)
        engine = m.Engine(self.data, 531, train)
        model = engine.fit_base("nail", train)
        scaler, pca = model["projection"]["nail_embedding"]
        np.testing.assert_allclose(scaler.mean_, self.data["nail"][train].mean(0), atol=1e-13, rtol=0)
        self.assertEqual(pca.n_samples_, len(train))

    def test_selection_excludes_infeasible_rule(self):
        specs = m.specifications()
        first, second = specs[:2]
        good = {"joint50": {"objective": .6, "sensitivity": .6, "accuracy": .6, "feasible": True}}
        bad = {"joint50": {"objective": 1., "sensitivity": 1., "accuracy": 1., "feasible": False}}
        self.assertEqual(select([(first, good), (second, bad)])["id"], first["id"])


if __name__ == "__main__":
    unittest.main()
