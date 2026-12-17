"""Bounded nested fusion models. Selection APIs receive training indices only.

Deterministic frozen embeddings are inputs, never globally fitted transforms.
Saved models are dictionaries of import-stable sklearn estimators and arrays.
"""
from __future__ import annotations
import warnings
from typing import Any
import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

POLICIES = ("accuracy", "sensitivity", "balanced_accuracy", "f1", "joint25", "joint50", "joint75")
MIN_SPEC, MAX_REFERRAL = .7, .4
TREE = dict(n_estimators=100, learning_rate=.03, max_depth=2, num_leaves=3,
            min_child_samples=10, reg_lambda=5., min_split_gain=.05, max_bin=31,
            subsample=1., colsample_bytree=1., n_jobs=1, deterministic=True,
            force_col_wise=True, random_state=20261011, verbosity=-1)


def weights(y: np.ndarray, scheme: str) -> np.ndarray:
    counts = np.bincount(y, minlength=2)
    if counts.min() == 0:
        raise ValueError("Both training classes required")
    w = np.ones(len(y))
    if scheme == "moderate":
        w[y == 1] = counts[0] / (3 * counts[1])
    elif scheme == "balanced":
        w = np.asarray([len(y) / (2 * counts[k]) for k in y])
    elif scheme != "natural":
        raise ValueError("Unknown loss weighting")
    return w * len(y) / w.sum()


def metrics(y: np.ndarray, p: np.ndarray, d: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    tp, fp = int(np.sum((y == 1) & d)), int(np.sum((y == 0) & d))
    fn, tn = int(y.sum()) - tp, int((y == 0).sum()) - fp
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return {"accuracy": (tp + tn) / len(y), "sensitivity": sens, "specificity": spec,
            "precision": tp / max(1, tp + fp), "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "balanced_accuracy": (sens + spec) / 2, "auroc": float(roc_auc_score(y, p)),
            "ap": float(average_precision_score(y, p)), "referral_rate": float(np.mean(d)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "referrals": tp + fp,
            "confusion_matrix": [[tn, fp], [fn, tp]], "joint50": ((tp + tn) / len(y) + sens) / 2,
            "feasible": bool(spec >= MIN_SPEC and np.mean(d) <= MAX_REFERRAL)}


def thresholds(y: np.ndarray, p: np.ndarray, binary: bool = False) -> dict[str, dict]:
    if not np.isfinite(p).all() or set(y) != {0, 1}:
        raise ValueError("Finite scores and both training classes required")
    candidates = np.asarray([.5]) if binary else np.unique(np.r_[0., p, np.nextafter(p.max(), np.inf)])
    z = p[None, :] >= candidates[:, None]
    tp, tn = z[:, y == 1].sum(1), (~z[:, y == 0]).sum(1)
    sens, spec = tp / int(y.sum()), tn / int((y == 0).sum())
    acc, ref = (tp + tn) / len(y), z.mean(1)
    f1 = 2 * tp / np.maximum(1, 2 * tp + z[:, y == 0].sum(1) + int(y.sum()) - tp)
    ok = (spec >= MIN_SPEC - 1e-12) & (ref <= MAX_REFERRAL + 1e-12)
    result = {}
    for policy in POLICIES:
        objective = {"accuracy": acc, "sensitivity": sens, "balanced_accuracy": (sens + spec) / 2,
                     "f1": f1}.get(policy)
        if objective is None:
            alpha = {"joint25": .25, "joint50": .5, "joint75": .75}[policy]
            objective = alpha * acc + (1 - alpha) * sens
        eligible = np.flatnonzero(ok)
        if not len(eligible):
            # Fixed binary rules are reported unchanged, but cannot win constrained selection.
            eligible = np.asarray([0])
        best = max(eligible, key=lambda i: (objective[i], sens[i], acc[i], -ref[i], candidates[i]))
        result[policy] = {"threshold": float(candidates[best]), "objective": float(objective[best]),
                          "sensitivity": float(sens[best]), "accuracy": float(acc[best]),
                          "specificity": float(spec[best]), "referral_rate": float(ref[best]),
                          "feasible": bool(ok[best])}
    return result


def classifier(name: str, seed: int):
    if name.startswith("lr"):
        return LogisticRegression(C=.1, penalty="l1" if name == "lr1" else "l2",
                                  solver="liblinear" if name == "lr1" else "lbfgs",
                                  class_weight=None, max_iter=5000, tol=1e-4, random_state=seed)
    if name == "ridge":
        return RidgeClassifier(alpha=10.)
    if name == "svm":
        return LinearSVC(C=.1, random_state=seed, max_iter=10000, tol=1e-4)
    if name == "tree":
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=seed)
    if name == "forest":
        return RandomForestClassifier(n_estimators=100, max_depth=2, min_samples_leaf=10,
                                      random_state=seed, n_jobs=1)
    if name == "lgb":
        return LGBMClassifier(**{**TREE, "n_estimators": 50, "random_state": seed})
    raise ValueError(name)


def score(estimator, x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        if hasattr(estimator, "predict_proba"):
            return estimator.predict_proba(x)[:, 1]
        return expit(estimator.decision_function(x))


def specifications() -> list[dict]:
    specs = []
    def add(kind: str, **kwargs):
        specs.append({"kind": kind, **kwargs, "id": kind + "__" + "__".join(str(v) for v in kwargs.values())})
    for base in ("eye", "nail", "e4", "rgb", "rgb_corrected"):
        add("base", base=base)
    pairs = (("eye", "nail"), ("e4", "nail"), ("eye", "rgb"), ("eye", "rgb_corrected"))
    for a, b in pairs:
        for rule in ("or", "and", "asym_a", "asym_b"):
            add("decision", a=a, b=b, rule=rule, w=.5)
        for w in (.25, .4, .5, .6, .75):
            add("decision", a=a, b=b, rule="vote", w=w)
        for calibration in ("raw", "sigmoid"):
            for method in ("mean", "max", "min", "geometric", "logit", "rank", "reliability"):
                for w in ((.25, .4, .5, .6, .75) if method == "mean" else (.5,)):
                    add("prob", a=a, b=b, method=method, calibration=calibration, w=w)
        if b == "nail":
            for model in ("lr1", "lr2", "ridge", "tree", "forest", "lgb"):
                for features in ("two", "difference_product", "extrema_agreement"):
                    for weight in ("natural", "moderate", "balanced"):
                        add("stack", a=a, b=b, model=model, features=features, weight=weight)
        else:
            add("stack", a=a, b=b, model="lr2", features="two", weight="balanced")
    for feature in ("color_nail", "embeddings", "hybrid_nail", "both_color", "color_contrasts"):
        for model in ("lr2", "ridge", "svm", "lgb"):
            for weight in ("natural", "moderate", "balanced"):
                add("feature", features=feature, model=model, weight=weight)
    return specs


def meta_features(p: np.ndarray, kind: str) -> np.ndarray:
    a, b = p[:, 0], p[:, 1]
    if kind == "two":
        return p
    if kind == "difference_product":
        return np.c_[p, a - b, a * b]
    return np.c_[p, np.maximum(a, b), np.minimum(a, b), (a >= .5) != (b >= .5)]


class Engine:
    """Caches refits only by exact training/validation scopes, seed and specification."""
    def __init__(self, data: dict, seed: int, allowed: np.ndarray):
        self.data, self.y, self.seed = data, data["y"], seed
        self.allowed = set(allowed.tolist())
        self.models, self.oofs, self.projections = {}, {}, {}
        self.scopes = []

    def split(self, train: np.ndarray):
        if np.bincount(self.y[train], minlength=2).min() < 3:
            raise ValueError("Insufficient nested three-fold class support")
        return [(train[a], train[b]) for a, b in StratifiedKFold(
            3, shuffle=True, random_state=self.seed).split(train, self.y[train])]

    def guard(self, train: np.ndarray, validation: np.ndarray, role: str):
        if not set(train.tolist()) <= self.allowed or set(train.tolist()) & set(validation.tolist()):
            raise ValueError("Training/held-out scope violation")
        if len(set(train.tolist())) != len(train):
            raise ValueError("Duplicate training patient")
        self.scopes.append({"role": role, "train": train.tolist(), "validation": validation.tolist()})

    def projection(self, train: np.ndarray, feature: str) -> dict:
        key = (tuple(train), feature)
        if key in self.projections:
            return self.projections[key]
        eye, nail = self.data["eye"], self.data["nail"]
        result: dict[str, Any] = {"feature": feature}
        parts = []
        if feature in {"eye", "color_nail", "hybrid_nail", "both_color", "color_contrasts", "e4"}:
            parts.append(eye[train, :18])
        if feature in {"eye", "embeddings", "hybrid_nail"}:
            scaler = StandardScaler().fit(eye[train, 18:])
            pca = PCA(8, svd_solver="full").fit(scaler.transform(eye[train, 18:]))
            result["eye_embedding"] = (scaler, pca)
            parts.append(pca.transform(scaler.transform(eye[train, 18:])))
        if feature in {"nail", "color_nail", "embeddings", "hybrid_nail"}:
            scaler = StandardScaler().fit(nail[train])
            pca = PCA(8, svd_solver="full").fit(scaler.transform(nail[train]))
            result["nail_embedding"] = (scaler, pca)
            parts.append(pca.transform(scaler.transform(nail[train])))
        if feature in {"rgb", "rgb_corrected"}:
            parts.append(self.data[feature][train])
        if feature == "both_color":
            parts.append(self.data["rgb"][train])
        if feature == "color_contrasts":
            # Relative within-cohort position, not raw cross-site calibrated color.
            color = np.c_[eye[:, 6:9], self.data["nail_lab"]]
            result["contrast_scaler"] = StandardScaler().fit(color[train])
            z = result["contrast_scaler"].transform(color[train])
            parts.append(z[:, :3] - z[:, 3:])
        joined = np.concatenate(parts, axis=1)
        result["scaler"] = None if feature == "e4" else (
            RobustScaler() if feature.startswith("rgb") else StandardScaler()).fit(joined)
        self.projections[key] = result
        return result

    def fit_base(self, base: str, train: np.ndarray) -> dict:
        key = ("base", base, tuple(train))
        if key in self.models:
            return self.models[key]
        self.guard(train, np.array([], dtype=int), "base_fit_" + base)
        feature = "e4" if base == "e4" else base
        projection = self.projection(train, feature)
        x = transform(projection, self.data, train)
        if base == "e4":
            estimator = LGBMClassifier(**TREE, class_weight="balanced")
            estimator.fit(x, self.y[train])
        else:
            c = .1
            if base.startswith("rgb"):
                losses = {}
                for c0 in (.01, .1, 1., 10., 100.):
                    p = np.full(len(train), np.nan)
                    lookup = {v: i for i, v in enumerate(train)}
                    for a, b in self.split(train):
                        pr = self.projection(a, feature)
                        estimator = LogisticRegression(C=c0, class_weight="balanced", solver="liblinear", max_iter=5000)
                        estimator.fit(transform(pr, self.data, a), self.y[a])
                        p[[lookup[v] for v in b]] = score(estimator, transform(pr, self.data, b))
                    losses[c0] = float(log_loss(self.y[train], p, labels=[0, 1]))
                c = min(losses, key=lambda v: (losses[v], v))
            estimator = LogisticRegression(C=c, solver="liblinear" if base.startswith("rgb") else "lbfgs",
                                           max_iter=5000 if base.startswith("rgb") else 2000,
                                           tol=1e-4, random_state=20261012)
            estimator.fit(x, self.y[train], sample_weight=weights(self.y[train], "balanced"))
        result = {"kind": "feature_model", "projection": projection, "estimator": estimator}
        self.models[key] = result
        return result

    def base_oof(self, base: str, train: np.ndarray) -> np.ndarray:
        key = (base, tuple(train))
        if key not in self.oofs:
            p = np.full(len(train), np.nan)
            lookup = {v: i for i, v in enumerate(train)}
            for a, b in self.split(train):
                self.guard(a, b, "base_inner_" + base)
                p[[lookup[v] for v in b]] = predict(self.fit_base(base, a), self.data, b)
            self.oofs[key] = p
        return self.oofs[key]

    def fit(self, spec: dict, train: np.ndarray, validation: np.ndarray) -> dict:
        self.guard(train, validation, spec["id"])
        kind = spec["kind"]
        if kind == "base":
            return self.fit_base(spec["base"], train)
        if kind == "feature":
            projection = self.projection(train, spec["features"])
            estimator = classifier(spec["model"], self.seed)
            estimator.fit(transform(projection, self.data, train), self.y[train],
                          sample_weight=weights(self.y[train], spec["weight"]))
            return {"kind": "feature_model", "projection": projection, "estimator": estimator}
        a, b = spec["a"], spec["b"]
        oof = np.c_[self.base_oof(a, train), self.base_oof(b, train)]
        result = {"kind": kind, "spec": spec, "a": self.fit_base(a, train), "b": self.fit_base(b, train)}
        if kind == "stack":
            scaler = StandardScaler().fit(meta_features(oof, spec["features"]))
            estimator = classifier(spec["model"], self.seed)
            estimator.fit(scaler.transform(meta_features(oof, spec["features"])), self.y[train],
                          sample_weight=weights(self.y[train], spec["weight"]))
            result.update(meta_scaler=scaler, estimator=estimator)
        else:
            calibrators = []
            if kind == "prob" and spec["calibration"] == "sigmoid":
                for col in range(2):
                    calibrators.append(LogisticRegression(C=1., solver="lbfgs", max_iter=2000).fit(
                        logit(np.clip(oof[:, col:col + 1], 1e-6, 1 - 1e-6)), self.y[train]))
            result["calibrators"] = calibrators
            result["training_scores"] = oof
            result["cutoffs"] = [thresholds(self.y[train], oof[:, j])["joint50"]["threshold"] for j in range(2)]
            losses = np.mean((oof - self.y[train, None]) ** 2, axis=0)
            reliability = 1 / np.clip(losses, .01, 1.)
            result["reliability"] = reliability / reliability.sum()
            result["quantiles"] = np.quantile(oof, [.25, .75], axis=0)
        return result


def transform(projection: dict, data: dict, indices: np.ndarray) -> np.ndarray:
    eye, nail = data["eye"][indices], data["nail"][indices]
    feature = projection["feature"]
    parts = []
    if feature in {"eye", "color_nail", "hybrid_nail", "both_color", "color_contrasts", "e4"}:
        parts.append(eye[:, :18])
    for key, values in (("eye_embedding", eye[:, 18:]), ("nail_embedding", nail)):
        if key in projection:
            scaler, pca = projection[key]
            parts.append(pca.transform(scaler.transform(values)))
    if feature in {"rgb", "rgb_corrected"}:
        parts.append(data[feature][indices])
    if feature == "both_color":
        parts.append(data["rgb"][indices])
    if feature == "color_contrasts":
        z = projection["contrast_scaler"].transform(np.c_[eye[:, 6:9], data["nail_lab"][indices]])
        parts.append(z[:, :3] - z[:, 3:])
    joined = np.concatenate(parts, axis=1)
    return joined if projection["scaler"] is None else projection["scaler"].transform(joined)


def predict(model: dict, data: dict, indices: np.ndarray) -> np.ndarray:
    kind = model["kind"]
    if kind == "feature_model":
        return score(model["estimator"], transform(model["projection"], data, indices))
    p = np.c_[predict(model["a"], data, indices), predict(model["b"], data, indices)]
    spec = model["spec"]
    if kind == "stack":
        return score(model["estimator"], model["meta_scaler"].transform(meta_features(p, spec["features"])))
    if kind == "decision":
        decisions = p >= np.asarray(model["cutoffs"])
        a, b = decisions[:, 0], decisions[:, 1]
        if spec["rule"] == "or":
            return (a | b).astype(float)
        if spec["rule"] == "and":
            return (a & b).astype(float)
        if spec["rule"] == "vote":
            return (spec["w"] * a + (1 - spec["w"]) * b >= .5).astype(float)
        primary, resolver = (0, 1) if spec["rule"] == "asym_a" else (1, 0)
        low, high = model["quantiles"][:, primary]
        return ((p[:, primary] >= high) | ((p[:, primary] >= low) & decisions[:, resolver])).astype(float)
    for j, calibrator in enumerate(model["calibrators"]):
        p[:, j] = calibrator.predict_proba(logit(np.clip(p[:, j:j + 1], 1e-6, 1 - 1e-6)))[:, 1]
    a, b = p[:, 0], p[:, 1]
    method, w = spec["method"], spec["w"]
    if method == "mean":
        return w * a + (1 - w) * b
    if method == "max":
        return np.maximum(a, b)
    if method == "min":
        return np.minimum(a, b)
    if method == "geometric":
        return np.sqrt(a * b)
    if method == "logit":
        return expit((logit(np.clip(a, 1e-6, 1 - 1e-6)) + logit(np.clip(b, 1e-6, 1 - 1e-6))) / 2)
    if method == "reliability":
        return p @ model["reliability"]
    training = model["training_scores"].copy()
    for j, calibrator in enumerate(model["calibrators"]):
        training[:, j] = calibrator.predict_proba(logit(np.clip(training[:, j:j + 1], 1e-6, 1 - 1e-6)))[:, 1]
    return np.mean(np.column_stack([
        np.searchsorted(np.sort(training[:, j]), p[:, j], side="right") / len(training)
        for j in range(2)]), axis=1)
