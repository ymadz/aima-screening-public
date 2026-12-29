"""Two fusion methods not used before in AIMA: likelihood-ratio fusion and a two-kernel SVM.

Both follow design.json. Every learned part is fitted on the training partition given to it;
held-out rows are only scored. They reuse the branch models, projections and scope guard of
experiments/fusion/dual_site_optimization/modeling.py.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logit
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.fusion.dual_site_optimization import modeling as m

CLIP = 1e-6
DENSITY_FLOOR = 1e-12
BETAS = (.25, .5, .75)
BRANCHES = ("e4", "nail")


def _logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, CLIP, 1 - CLIP))


# Likelihood-ratio fusion (Nandakumar et al., IEEE TPAMI 2008)

def fit_likelihood_ratio(engine: m.Engine, train: np.ndarray, validation: np.ndarray) -> dict:
    """Class-conditional score densities from inner out-of-fold branch scores of `train`."""
    engine.guard(train, validation, "likelihood_ratio")
    y = engine.y[train]
    oof = np.column_stack([engine.base_oof(b, train) for b in BRANCHES])
    if np.isnan(oof).any():
        raise ValueError("Missing inner out-of-fold branch score")
    densities = [[gaussian_kde(_logit(oof[y == c, j]), bw_method="scott") for c in (0, 1)]
                 for j in range(len(BRANCHES))]
    return {"kind": "likelihood_ratio", "densities": densities,
            "branches": [engine.fit_base(b, train) for b in BRANCHES]}


def log_likelihood_ratio(densities: list, scores: np.ndarray) -> np.ndarray:
    """Sum over sites of log f(score | anemia) - log f(score | no anemia)."""
    z = _logit(scores)
    total = np.zeros(len(z))
    for j, (negative, positive) in enumerate(densities):
        total += (np.log(np.maximum(positive(z[:, j]), DENSITY_FLOOR))
                  - np.log(np.maximum(negative(z[:, j]), DENSITY_FLOOR)))
    return total


def predict_likelihood_ratio(model: dict, data: dict, indices: np.ndarray) -> np.ndarray:
    scores = np.column_stack([m.predict(b, data, indices) for b in model["branches"]])
    return log_likelihood_ratio(model["densities"], scores)


# Two-kernel SVM (multiple kernel learning with a fixed weight grid)

def _site_inputs(engine: m.Engine, train: np.ndarray) -> dict:
    eye = StandardScaler().fit(engine.data["eye"][train, :18])
    return {"eye_scaler": eye, "nail_projection": engine.projection(train, "nail")}


def _features(inputs: dict, data: dict, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eye = inputs["eye_scaler"].transform(data["eye"][indices, :18])
    nail = m.transform(inputs["nail_projection"], data, indices)
    return eye, nail


def combined_kernel(left: tuple, right: tuple, beta: float) -> np.ndarray:
    (eye_l, nail_l), (eye_r, nail_r) = left, right
    return (beta * rbf_kernel(eye_l, eye_r, gamma=1. / eye_l.shape[1])
            + (1 - beta) * rbf_kernel(nail_l, nail_r, gamma=1. / nail_l.shape[1]))


def _fit_svm(engine: m.Engine, train: np.ndarray, beta: float) -> dict:
    inputs = _site_inputs(engine, train)
    x = _features(inputs, engine.data, train)
    svm = SVC(kernel="precomputed", C=1., class_weight="balanced")
    svm.fit(combined_kernel(x, x, beta), engine.y[train])
    return {"kind": "two_kernel_svm", "beta": beta, "inputs": inputs, "train_features": x, "svm": svm}


def select_beta(engine: m.Engine, train: np.ndarray) -> tuple[float, dict]:
    """Mean inner three-fold AUROC inside `train`; ties go to 0.5, then the smaller beta."""
    auroc = {}
    for beta in BETAS:
        values = []
        for a, b in engine.split(train):
            engine.guard(a, b, f"two_kernel_beta_{beta}")
            values.append(roc_auc_score(engine.y[b], predict_two_kernel(_fit_svm(engine, a, beta), engine.data, b)))
        auroc[beta] = float(np.mean(values))
    best = min(BETAS, key=lambda v: (-auroc[v], v != .5, v))
    return best, auroc


def fit_two_kernel(engine: m.Engine, train: np.ndarray, validation: np.ndarray, beta: float) -> dict:
    if beta not in BETAS:
        raise ValueError("Kernel weight outside the prespecified grid")
    engine.guard(train, validation, f"two_kernel_svm_{beta}")
    return _fit_svm(engine, train, beta)


def predict_two_kernel(model: dict, data: dict, indices: np.ndarray) -> np.ndarray:
    x = _features(model["inputs"], data, indices)
    return model["svm"].decision_function(combined_kernel(x, model["train_features"], model["beta"]))
