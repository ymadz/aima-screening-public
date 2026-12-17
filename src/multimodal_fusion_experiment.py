"""Locked, exploratory, matched-subject eyelid+nail late fusion experiment.

Patient-level outputs are written only to a new Git-ignored data/processed bundle.
No historical models or historical predictions are used for fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/multimodal_fusion_2026-10-25_v1.json"
CONFIG_SHA256 = "a01abf1128a0b5deca4de4bf1d9e8f2bc98d891a8af78e5c2e4cdf76aaa9c27b"
METADATA = ROOT / "data/raw/local/metadata/frozen_2026-10-07/AIMA Patients Metadata - Sheet1 values.csv"
METADATA_SHA256 = "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d"
E4 = ROOT / "data/processed/local_eyelid_classification_exp04_color_optimization_2026-10-12_v1"
NAIL = ROOT / "data/processed/yakimov_nail_transfer_2026-10-22_v1"
AUDIT = ROOT / "data/processed/fusion_preservation_audit_2026-10-25_v2/archive_verification.json"
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
SEED = 20261025
TARGET = 0.85
ARMS = ("eyelid", "nail", "or", "and", "average", "meta")
SCORE_ARMS = ("eyelid", "nail", "average", "meta")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, data: Any) -> None:
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    path.chmod(0o600)


def gate() -> dict[str, Any]:
    """Validate sealed feature lineage and exact matched labels/folds before fitting."""
    if sha256(CONFIG) != CONFIG_SHA256 or sha256(METADATA) != METADATA_SHA256:
        raise ValueError("Locked protocol or canonical metadata hash differs")
    archive = json.loads(AUDIT.read_text())
    for key in ("eyelid_e4", "nail_yakimov"):
        if key not in archive or archive[key]["oof_metrics"]["status"] != "passed":
            raise ValueError(f"Preservation audit missing or failed: {key}")
    sources = ((E4, "features.npz"), (NAIL, "cross_dataset/local_shared_features.npz"))
    hashes = {}
    for bundle, name in sources:
        ledger = json.loads((bundle / "checksum_manifest.json").read_text())
        path = bundle / name
        actual = sha256(path)
        if ledger.get(name) != actual:
            raise ValueError(f"Sealed feature cache checksum mismatch: {path}")
        hashes[str(path.relative_to(ROOT))] = actual
    with np.load(E4 / "features.npz", allow_pickle=False) as eye, np.load(
            NAIL / "cross_dataset/local_shared_features.npz", allow_pickle=False) as nail:
        ids_eye = eye["subjects"].astype(str)
        ids = nail["subjects"].astype(str)
        if len(ids_eye) != 119 or len(set(ids_eye)) != 119 or len(ids) != 114 or len(set(ids)) != 114:
            raise ValueError("Cohort size or uniqueness changed")
        if not set(ids).issubset(ids_eye):
            raise ValueError("Nail cohort is not a subset of eyelid cohort")
        eye_at = {subject: index for index, subject in enumerate(ids_eye)}
        indices = np.array([eye_at[subject] for subject in ids])
        y, folds = nail["labels"].astype(int), nail["folds"].astype(int)
        if (not np.array_equal(eye["labels"][indices], y)
                or not np.array_equal(eye["folds"][indices], folds)
                or not np.array_equal(eye["hb_g_dl"][indices], nail["hb_g_dl"])):
            raise ValueError("Matched labels, Hb, or outer folds differ")
        if len(ids) != 114 or np.bincount(y, minlength=2).tolist() != [95, 19]:
            raise ValueError("Matched class support changed")
        support = {}
        for fold in range(1, 6):
            test = folds == fold
            counts = np.bincount(y[test], minlength=2).tolist()
            if counts not in ([19, 4], [20, 3], [18, 4]):
                raise ValueError(f"Unexpected outer fold class support in fold {fold}: {counts}")
            support[str(fold)] = {"subjects": int(test.sum()), "non_anemia": counts[0], "anemia": counts[1]}
        x_eye = eye["A_robust"][indices].astype(float)
        x_nail = nail["shared21"].astype(float)
        if x_eye.shape != (114, 18) or x_nail.shape != (114, 21):
            raise ValueError("Frozen feature schema changed")
        if not np.isfinite(x_eye).all() or not np.isfinite(x_nail).all():
            raise ValueError("Nonfinite cached image feature")
        return {"subjects": ids, "labels": y, "folds": folds, "x_eye": x_eye,
                "x_nail": x_nail, "support": support, "feature_hashes": hashes,
                "metadata_mtime_epoch": int(METADATA.stat().st_mtime)}


def partitions(y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    if np.bincount(y.astype(int), minlength=2).min() < 3:
        raise ValueError("Nested three-fold class support is insufficient")
    return list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(np.arange(len(y)), y))


def eyelid_model() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(
        C=1.0, solver="lbfgs", class_weight=None, max_iter=2000, tol=0.0001,
        random_state=20261010))])


def nail_model(c: float) -> Pipeline:
    return Pipeline([("scaler", RobustScaler()), ("classifier", LogisticRegression(
        C=c, class_weight="balanced", solver="liblinear", max_iter=5000))])


def checked_fit(model: Pipeline | LogisticRegression, x: np.ndarray, y: np.ndarray) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x, y)


def fit_base(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray,
             train: np.ndarray) -> tuple[Pipeline, Pipeline, dict[str, Any]]:
    """C selection and all scaling use only these training indices."""
    yy = y[train]
    candidates = []
    for c in C_GRID:
        scores = np.full(len(train), np.nan)
        for subtrain, val in partitions(yy):
            model = checked_fit(nail_model(c), x_nail[train[subtrain]], yy[subtrain])
            scores[val] = model.predict_proba(x_nail[train[val]])[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete nail C-selection OOF predictions")
        candidates.append({"C": c, "inner_oof_log_loss": float(log_loss(yy, scores, labels=[0, 1]))})
    selected = min(candidates, key=lambda row: (row["inner_oof_log_loss"], row["C"]))
    eye = checked_fit(eyelid_model(), x_eye[train], yy)
    nail = checked_fit(nail_model(selected["C"]), x_nail[train], yy)
    return eye, nail, {"selected_C": selected["C"], "C_candidates": candidates}


def crossfit_base(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray,
                  train: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    scores = np.full((len(train), 2), np.nan)
    scopes = []
    for inner_fold, (subtrain, val) in enumerate(partitions(y[train]), 1):
        fitted_eye, fitted_nail, selection = fit_base(x_eye, x_nail, y, train[subtrain])
        scores[val, 0] = fitted_eye.predict_proba(x_eye[train[val]])[:, 1]
        scores[val, 1] = fitted_nail.predict_proba(x_nail[train[val]])[:, 1]
        scopes.append({"inner_fold": inner_fold, "training_indices": train[subtrain].tolist(),
                       "validation_indices": train[val].tolist(), **selection})
    if not np.isfinite(scores).all() or not np.all((scores > 0) & (scores < 1)):
        raise ValueError("Invalid cross-fitted base scores")
    return scores, scopes


def logits(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_complete(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray,
                 train: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit base, Platt calibration and two-score meta entirely within train."""
    eye, nail, base_selection = fit_base(x_eye, x_nail, y, train)
    oof, scopes = crossfit_base(x_eye, x_nail, y, train)
    calibrators = [checked_fit(LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000),
                               logits(oof[:, col]), y[train]) for col in range(2)]
    meta = checked_fit(Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(
        C=0.1, solver="lbfgs", max_iter=2000))]), oof, y[train])
    model = {"eye": eye, "nail": nail, "calibrators": calibrators, "meta": meta}
    record = {"training_indices": train.tolist(), "base_selection": base_selection,
              "crossfit_scopes": scopes, "crossfit_raw_base_scores": oof.tolist(),
              "training_labels": y[train].tolist()}
    return model, record


def score_complete(model: dict[str, Any], x_eye: np.ndarray, x_nail: np.ndarray,
                   test: np.ndarray) -> dict[str, np.ndarray]:
    eye = model["eye"].predict_proba(x_eye[test])[:, 1]
    nail = model["nail"].predict_proba(x_nail[test])[:, 1]
    cal_eye = model["calibrators"][0].predict_proba(logits(eye))[:, 1]
    cal_nail = model["calibrators"][1].predict_proba(logits(nail))[:, 1]
    meta = model["meta"].predict_proba(np.column_stack((eye, nail)))[:, 1]
    result = {"eyelid": eye, "nail": nail, "calibrated_eyelid": cal_eye,
              "calibrated_nail": cal_nail, "average": (cal_eye + cal_nail) / 2,
              "meta": meta}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite complete-pipeline score")
    return result


def inner_complete_oof(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray,
                       outer_train: np.ndarray) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    scores = {arm: np.full(len(outer_train), np.nan) for arm in SCORE_ARMS}
    scopes = []
    for inner_fold, (subtrain, val) in enumerate(partitions(y[outer_train]), 1):
        model, record = fit_complete(x_eye, x_nail, y, outer_train[subtrain])
        predicted = score_complete(model, x_eye, x_nail, outer_train[val])
        for arm in SCORE_ARMS:
            scores[arm][val] = predicted[arm]
        scopes.append({"inner_fold": inner_fold,
                       "training_indices": outer_train[subtrain].tolist(),
                       "validation_indices": outer_train[val].tolist(),
                       "base_selection": record["base_selection"],
                       "crossfit_scopes": record["crossfit_scopes"]})
    if any(not np.isfinite(value).all() for value in scores.values()):
        raise ValueError("Incomplete complete-pipeline inner OOF scores")
    return scores, scopes


def choose_threshold(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    if set(y.tolist()) != {0, 1} or not np.isfinite(score).all():
        raise ValueError("Threshold requires both classes and finite scores")
    choices = np.r_[np.nextafter(score.max(), np.inf), np.unique(score)]
    feasible = []
    for cutoff in choices:
        positive = score >= cutoff
        sensitivity = float(positive[y == 1].mean())
        specificity = float((~positive[y == 0]).mean())
        if specificity + 1e-12 >= TARGET:
            feasible.append((sensitivity, specificity, float(cutoff)))
    sensitivity, specificity, cutoff = max(feasible)
    return {"threshold": cutoff, "inner_oof_sensitivity": sensitivity,
            "inner_oof_specificity": specificity, "specificity_target": TARGET}


def classify(y: np.ndarray, score: np.ndarray | None, decision: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y == 1) & (decision == 1)))
    fn = int(np.sum((y == 1) & (decision == 0)))
    tn = int(np.sum((y == 0) & (decision == 0)))
    fp = int(np.sum((y == 0) & (decision == 1)))
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"anemia_detected": tp, "false_negatives": fn, "true_negatives": tn,
            "false_positives": fp, "sensitivity": sensitivity, "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2, "precision": precision,
            "f1": f1, "confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
            "roc_auc": float(roc_auc_score(y, score)) if score is not None else None,
            "average_precision": float(average_precision_score(y, score)) if score is not None else None}


def uncertainty(y: np.ndarray, scores: dict[str, np.ndarray],
                decisions: dict[str, np.ndarray]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    negatives, positives = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    samples = {arm: {key: [] for key in ("sensitivity", "specificity", "balanced_accuracy",
                                          "roc_auc", "average_precision")} for arm in ARMS}
    for _ in range(5000):
        draw = np.r_[rng.choice(negatives, len(negatives), replace=True),
                     rng.choice(positives, len(positives), replace=True)]
        yy = y[draw]
        for arm in ARMS:
            metric = classify(yy, scores.get(arm, None)[draw] if arm in scores else None,
                              decisions[arm][draw])
            for key in samples[arm]:
                if metric[key] is not None:
                    samples[arm][key].append(metric[key])
    intervals: dict[str, Any] = {"resamples": 5000, "seed": SEED, "arms": {}, "paired_minus_eyelid": {}}
    for arm in ARMS:
        intervals["arms"][arm] = {key: np.quantile(value, [0.025, 0.975]).tolist()
                                   for key, value in samples[arm].items() if value}
        if arm != "eyelid":
            intervals["paired_minus_eyelid"][arm] = {
                key: np.quantile(np.array(value) - np.array(samples["eyelid"][key]),
                                 [0.025, 0.975]).tolist()
                for key, value in samples[arm].items() if value}
    intervals["limitation"] = "Class-stratified paired intervals condition on fixed OOF predictions; no model-refit, prior cohort reuse, or independent-sample uncertainty."
    return intervals


def plot_summary(output: Path, y: np.ndarray, scores: dict[str, np.ndarray],
                 metrics: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    labels = {"eyelid": "Eyelid", "nail": "Nail", "average": "Calibrated mean", "meta": "Two-score meta"}
    for arm in SCORE_ARMS:
        fpr, tpr, _ = roc_curve(y, scores[arm])
        precision, recall, _ = precision_recall_curve(y, scores[arm])
        axes[0].plot(fpr, tpr, label=labels[arm])
        axes[1].plot(recall, precision, label=labels[arm])
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].axhline(y.mean(), color="gray", linestyle="--")
    axes[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="Held-out ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Held-out precision–recall")
    for arm in ARMS:
        item = metrics[arm]
        axes[2].scatter(item["specificity"], item["sensitivity"],
                        label=f"{arm}: {item['anemia_detected']} TP, {item['false_positives']} FP")
    axes[2].axvline(TARGET, color="gray", linestyle="--", label="0.85 target")
    axes[2].set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Held-out specificity",
                ylabel="Held-out sensitivity", title="Locked operating rules")
    for ax in axes:
        ax.set_xlim(0, 1.02)
        ax.legend(fontsize=7)
    fig.suptitle("Exploratory internal CV; 114 matched subjects, 19 anemia")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.svg")
    plt.close(fig)


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    if not output.is_relative_to(ROOT / "data/processed") or not output.name.startswith("multimodal_fusion_2026-10-25_v"):
        raise ValueError("Require a new versioned output under private data/processed")
    if output.exists() or subprocess.run(["git", "check-ignore", "-q", str(output / "private.csv")],
                                         cwd=ROOT).returncode != 0:
        raise ValueError("Output exists or is not Git-ignored")
    data = gate()
    ids, y, folds = data["subjects"], data["labels"], data["folds"]
    x_eye, x_nail = data["x_eye"], data["x_nail"]
    output.mkdir(mode=0o700)
    save_json(output / "protocol_receipt.json", {"protocol_path": str(CONFIG),
        "protocol_sha256": CONFIG_SHA256, "before_any_fit_local_time": datetime.now(ZoneInfo("Asia/Manila")).isoformat(),
        "canonical_metadata_sha256": METADATA_SHA256, "canonical_metadata_mtime_epoch": data["metadata_mtime_epoch"],
        "sealed_feature_cache_sha256": data["feature_hashes"], "fold_class_support": data["support"],
        "python": platform.python_version(), "numpy": np.__version__})
    np.savez_compressed(output / "matched_features_private.npz", subjects=ids, labels=y,
                        folds=folds, eyelid_robust18=x_eye, nail_central21=x_nail)
    results = {arm: np.full(114, np.nan) for arm in SCORE_ARMS}
    decisions = {arm: np.full(114, -1, dtype=int) for arm in ARMS}
    thresholds = {arm: np.full(114, np.nan) for arm in SCORE_ARMS}
    selections = {}
    for fold in range(1, 6):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(ids[train]) & set(ids[test]) or len(train) + len(test) != 114:
            raise ValueError("Outer subject split leakage")
        folder = output / f"fold_{fold}"
        folder.mkdir(mode=0o700)
        inner_scores, inner_scopes = inner_complete_oof(x_eye, x_nail, y, train)
        rules = {arm: choose_threshold(y[train], inner_scores[arm]) for arm in SCORE_ARMS}
        np.savez_compressed(folder / "inner_validation_private.npz", subjects=ids[train],
                            labels=y[train], **inner_scores)
        final, final_record = fit_complete(x_eye, x_nail, y, train)
        outer_scores = score_complete(final, x_eye, x_nail, test)
        for arm in SCORE_ARMS:
            results[arm][test] = outer_scores[arm]
            thresholds[arm][test] = rules[arm]["threshold"]
            decisions[arm][test] = (results[arm][test] >= rules[arm]["threshold"]).astype(int)
        decisions["or"][test] = decisions["eyelid"][test] | decisions["nail"][test]
        decisions["and"][test] = decisions["eyelid"][test] & decisions["nail"][test]
        joblib.dump(final, folder / "complete_pipeline.joblib", compress=3)
        save_json(folder / "scope_and_selection_private.json", {
            "outer_fold": fold, "outer_training_subjects": ids[train].tolist(),
            "outer_heldout_subjects": ids[test].tolist(), "inner_complete_scopes": inner_scopes,
            "final_training": final_record, "rules": rules})
        selections[str(fold)] = {"nail_C": final_record["base_selection"]["selected_C"],
                                 "rules": rules, "outer_training_count": len(train),
                                 "outer_heldout_count": len(test)}
        print(f"fold {fold}/5 complete: matched train={len(train)} heldout={len(test)}", flush=True)
    if any(not np.isfinite(values).all() for values in results.values()) or any(
            not np.isin(values, [0, 1]).all() for values in decisions.values()):
        raise ValueError("Incomplete held-out score or decision coverage")
    np.savez_compressed(output / "oof_predictions_private.npz", subjects=ids, labels=y, folds=folds,
                        **{f"score_{arm}": values for arm, values in results.items()},
                        **{f"decision_{arm}": values for arm, values in decisions.items()},
                        **{f"threshold_{arm}": values for arm, values in thresholds.items()})
    metrics = {arm: classify(y, results.get(arm), decisions[arm]) for arm in ARMS}
    intervals = uncertainty(y, results, decisions)
    case_analysis = {}
    for arm in ("or", "and", "average", "meta"):
        added = (y == 1) & (decisions[arm] == 1) & (decisions["eyelid"] == 0)
        lost = (y == 1) & (decisions[arm] == 0) & (decisions["eyelid"] == 1)
        new_fp = (y == 0) & (decisions[arm] == 1) & (decisions["eyelid"] == 0)
        cleared_fp = (y == 0) & (decisions[arm] == 0) & (decisions["eyelid"] == 1)
        case_analysis[arm] = {"added_anemia_subjects": ids[added].tolist(),
                              "lost_anemia_subjects": ids[lost].tolist(),
                              "new_false_positive_subjects": ids[new_fp].tolist(),
                              "cleared_false_positive_subjects": ids[cleared_fp].tolist()}
    save_json(output / "case_analysis_private.json", case_analysis)
    save_json(output / "metrics.json", {"cohort": {"subjects": 114, "anemia": 19, "non_anemia": 95},
        "arms": metrics, "paired_uncertainty": intervals, "fold_selections": selections,
        "or_and_ranking_metrics": "not applicable: fixed binary rules have no continuous ranking score",
        "exploratory_internal_cv": True, "heldout_specificity_target": TARGET})
    plot_summary(output, y, results, metrics)
    report = verify(output)
    save_json(output / "validation_report.json", report)
    hashes = {str(path.relative_to(output)): sha256(path) for path in sorted(output.rglob("*")) if path.is_file()}
    save_json(output / "artifact_hashes.json", hashes)
    return {"output": str(output), "metrics": metrics, "validation": report["status"]}


def verify(output: Path) -> dict[str, Any]:
    data = gate()
    ids, y, folds = data["subjects"], data["labels"], data["folds"]
    with np.load(output / "oof_predictions_private.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["subjects"], ids) or not np.array_equal(saved["labels"], y) or not np.array_equal(saved["folds"], folds):
            raise ValueError("Saved OOF identity, label or fold mismatch")
        for fold in range(1, 6):
            folder = output / f"fold_{fold}"
            scope = json.loads((folder / "scope_and_selection_private.json").read_text())
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            if (scope["outer_training_subjects"] != ids[train].tolist()
                    or scope["outer_heldout_subjects"] != ids[test].tolist()):
                raise ValueError("Saved outer subject scope mismatch")
            for record in [*scope["inner_complete_scopes"], scope["final_training"]]:
                if not set(record["training_indices"]).issubset(set(train)):
                    raise ValueError("Outer held-out subject entered fitting")
            for record in scope["final_training"]["crossfit_scopes"]:
                if set(record["training_indices"]) & set(record["validation_indices"]):
                    raise ValueError("Crossfit base training/validation overlap")
                if not set(record["training_indices"] + record["validation_indices"]).issubset(set(train)):
                    raise ValueError("Crossfit base scope escaped outer training")
            with np.load(folder / "inner_validation_private.npz", allow_pickle=False) as inner:
                if not np.array_equal(inner["subjects"], ids[train]) or not np.array_equal(inner["labels"], y[train]):
                    raise ValueError("Threshold OOF subjects/labels misaligned")
                for arm in SCORE_ARMS:
                    rule = choose_threshold(y[train], inner[arm])
                    if rule != scope["rules"][arm]:
                        raise ValueError(f"Training-only threshold replay failed: {fold}/{arm}")
                    if not np.all(saved[f"threshold_{arm}"][test] == rule["threshold"]):
                        raise ValueError("Held-out threshold mismatch")
            model = joblib.load(folder / "complete_pipeline.joblib")
            predicted = score_complete(model, data["x_eye"], data["x_nail"], test)
            for arm in SCORE_ARMS:
                if not np.allclose(predicted[arm], saved[f"score_{arm}"][test], rtol=0, atol=1e-12):
                    raise ValueError(f"Model replay mismatch: {fold}/{arm}")
                decision = (predicted[arm] >= scope["rules"][arm]["threshold"]).astype(int)
                if not np.array_equal(decision, saved[f"decision_{arm}"][test]):
                    raise ValueError(f"Decision replay mismatch: {fold}/{arm}")
            if not np.array_equal(saved["decision_or"][test],
                                  saved["decision_eyelid"][test] | saved["decision_nail"][test]):
                raise ValueError("OR decision replay mismatch")
            if not np.array_equal(saved["decision_and"][test],
                                  saved["decision_eyelid"][test] & saved["decision_nail"][test]):
                raise ValueError("AND decision replay mismatch")
        recalculated = {arm: classify(y, saved[f"score_{arm}"] if arm in SCORE_ARMS else None,
                                      saved[f"decision_{arm}"]) for arm in ARMS}
        if recalculated != json.loads((output / "metrics.json").read_text())["arms"]:
            raise ValueError("Aggregate metric replay mismatch")
    return {"status": "PASS", "outer_folds": 5, "matched_subjects": 114,
            "outer_heldout_in_any_fit_or_threshold": False, "saved_model_score_replay": "PASS",
            "training_only_threshold_replay": "PASS", "metric_replay": "PASS",
            "feature_and_protocol_hash_gate": "PASS"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("gate", "run", "verify"))
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/multimodal_fusion_2026-10-25_v1")
    args = parser.parse_args()
    if args.command == "gate":
        result = gate()
        print(json.dumps({"status": "READY", "matched_subjects": len(result["subjects"]),
                          "fold_class_support": result["support"],
                          "protocol_sha256": CONFIG_SHA256}, indent=2))
    elif args.command == "run":
        print(json.dumps(run(args.output), indent=2))
    else:
        print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
