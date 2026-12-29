"""Synthetic-data tests for the two new fusion methods. No participant data is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.fusion.alternative_fusion_114 import fusion_methods as f  # noqa: E402
from experiments.fusion.dual_site_optimization import modeling as m  # noqa: E402


def synthetic(n: int = 90, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 5 == 0).astype(int)
    eye = rng.normal(size=(n, 26)) + y[:, None] * .8
    nail = rng.normal(size=(n, 20)) + y[:, None] * .8
    return {"subjects": np.asarray([f"s{i}" for i in range(n)]), "y": y,
            "folds": (np.arange(n) // 5) % 5 + 1, "eye": eye, "nail": nail}


class LikelihoodRatioTest(unittest.TestCase):
    def test_monotone_in_each_score_for_ordered_gaussians(self):
        rng = np.random.default_rng(1)
        from scipy.stats import gaussian_kde
        densities = [[gaussian_kde(rng.normal(-1, 1, 200)), gaussian_kde(rng.normal(1, 1, 200))]
                     for _ in range(2)]
        grid = np.linspace(.2, .8, 7)
        fixed = np.full(7, .5)
        for column in range(2):
            scores = np.c_[grid, fixed] if column == 0 else np.c_[fixed, grid]
            self.assertTrue(np.all(np.diff(f.log_likelihood_ratio(densities, scores)) > 0))

    def test_fit_predict_and_determinism(self):
        data = synthetic()
        train, test = np.flatnonzero(data["folds"] != 1), np.flatnonzero(data["folds"] == 1)
        runs = [f.predict_likelihood_ratio(f.fit_likelihood_ratio(m.Engine(data, 7, train), train, test), data, test)
                for _ in range(2)]
        np.testing.assert_array_equal(*runs)
        self.assertTrue(np.isfinite(runs[0]).all())


class TwoKernelTest(unittest.TestCase):
    def test_beta_in_grid_and_deterministic(self):
        data = synthetic()
        train, test = np.flatnonzero(data["folds"] != 2), np.flatnonzero(data["folds"] == 2)
        picks = [f.select_beta(m.Engine(data, 7, train), train) for _ in range(2)]
        self.assertEqual(picks[0], picks[1])
        beta = picks[0][0]
        self.assertIn(beta, f.BETAS)
        engine = m.Engine(data, 7, train)
        a = f.predict_two_kernel(f.fit_two_kernel(engine, train, test, beta), data, test)
        b = f.predict_two_kernel(f.fit_two_kernel(engine, train, test, beta), data, test)
        np.testing.assert_array_equal(a, b)

    def test_beta_outside_grid_rejected(self):
        data = synthetic()
        train, test = np.flatnonzero(data["folds"] != 1), np.flatnonzero(data["folds"] == 1)
        with self.assertRaises(ValueError):
            f.fit_two_kernel(m.Engine(data, 7, train), train, test, 1.)

    def test_kernel_weights_mix_sites(self):
        rng = np.random.default_rng(2)
        x = (rng.normal(size=(5, 18)), rng.normal(size=(5, 8)))
        k_eye, k_nail = f.combined_kernel(x, x, 1.), f.combined_kernel(x, x, 0.)
        np.testing.assert_allclose(f.combined_kernel(x, x, .25), .25 * k_eye + .75 * k_nail)


class ScopeTest(unittest.TestCase):
    def test_held_out_rows_cannot_train(self):
        data = synthetic()
        train, test = np.flatnonzero(data["folds"] != 1), np.flatnonzero(data["folds"] == 1)
        leaked = np.r_[train, test[:1]]
        with self.assertRaises(ValueError):
            f.fit_likelihood_ratio(m.Engine(data, 7, train), leaked, test)
        with self.assertRaises(ValueError):
            f.fit_two_kernel(m.Engine(data, 7, train), leaked, test, .5)


if __name__ == "__main__":
    unittest.main()
