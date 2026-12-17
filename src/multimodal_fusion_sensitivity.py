"""Locked sensitivity-first matched E5 eyelid and central-60% nail fusion.

All patient-level outputs remain in a new Git-ignored data/processed directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
from sklearn.metrics import (average_precision_score, log_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .eyelid_e5_fusion_projection import FusionProjection
from .local_nail_hb_e1 import inner_partitions as nail_inner_partitions
from .multimodal_fusion_experiment import (nail_model, save_json, sha256, logits,
                                           checked_fit)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/multimodal_fusion_sensitivity_2026-10-25_v1.json"
CONFIG_SHA256 = "7dfc1ef53c7aabce0d8b37196283bae19efea29d23d54707215c291a78c71c2d"
METADATA = ROOT / "data/raw/local/metadata/frozen_2026-10-07/AIMA Patients Metadata - Sheet1 values.csv"
METADATA_SHA256 = "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d"
E5 = ROOT / "data/processed/local_eyelid_classification_exp05_cp_transfer_2026-10-12_v1"
NAIL = ROOT / "data/processed/yakimov_nail_transfer_2026-10-22_v1"
AUDIT = ROOT / "data/processed/fusion_preservation_audit_2026-10-25_v2/archive_verification.json"
ARMS = ("eyelid", "nail", "or", "mean", "soft_or")
SCORE_ARMS = ("eyelid", "nail", "mean", "soft_or")
NAIL_C = (0.01, 0.1, 1.0, 10.0, 100.0)
SEED = 20261025
MIN_SPEC = 0.70
MAX_REFERRAL = 0.40


def e5_pipeline() -> Pipeline:
    """Same projection, second scaler and logistic settings as frozen E5 C."""
    return Pipeline([("projection", FusionProjection()), ("scaler", StandardScaler()),
                     ("classifier", LogisticRegression(
                         C=0.1, penalty="l2", class_weight="balanced", solver="lbfgs",
                         max_iter=2000, tol=1e-4, random_state=20261012))])


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def complete_partitions(y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    if np.bincount(y.astype(int), minlength=2).min() < 3:
        raise ValueError("Insufficient three-fold class support")
    return list(StratifiedKFold(3, shuffle=True, random_state=20261011).split(
        np.arange(len(y)), y))


def choose_cutoff(y: np.ndarray, score: np.ndarray, *, minimum_specificity: float = MIN_SPEC,
                  maximum_referral: float = MAX_REFERRAL) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if set(y.tolist()) != {0, 1} or y.shape != score.shape or not np.isfinite(score).all():
        raise ValueError("Invalid threshold validation labels or scores")
    choices = np.r_[np.nextafter(score.max(), np.inf), np.unique(score)]
    feasible = []
    for cutoff in choices:
        decision = score >= cutoff
        sensitivity = float(decision[y == 1].mean())
        specificity = float((~decision[y == 0]).mean())
        referral = float(decision.mean())
        if specificity + 1e-12 >= minimum_specificity and referral <= maximum_referral + 1e-12:
            feasible.append((sensitivity, specificity, float(cutoff), referral))
    if not feasible:
        raise ValueError("No feasible sensitivity-first threshold")
    sensitivity, specificity, cutoff, referral = max(feasible)
    return {"threshold": cutoff, "inner_oof_sensitivity": sensitivity,
            "inner_oof_specificity": specificity, "inner_oof_referral_rate": referral,
            "minimum_inner_specificity": minimum_specificity,
            "maximum_inner_referral_rate": maximum_referral}


def historical_cutoff(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return choose_cutoff(y, score, minimum_specificity=0.80, maximum_referral=1.0)


def historical_replay(x: np.ndarray, y: np.ndarray, folds: np.ndarray,
                      saved: list[dict[str, str]]) -> dict[str, Any]:
    """Reproduce frozen E5 C on 119 subjects before new matched fitting."""
    probabilities = np.full(len(y), np.nan)
    thresholds = np.full(len(y), np.nan)
    for fold in range(1, 6):
        train, val = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner = np.full(len(train), np.nan)
        for subtrain, inner_val in complete_partitions(y[train]):
            model = checked_fit(e5_pipeline(), x[train[subtrain]], y[train[subtrain]])
            inner[inner_val] = model.predict_proba(x[train[inner_val]])[:, 1]
        rule = historical_cutoff(y[train], inner)
        model = checked_fit(e5_pipeline(), x[train], y[train])
        probabilities[val] = model.predict_proba(x[val])[:, 1]
        thresholds[val] = rule["threshold"]
    saved_probability = np.array([float(row["cp_classification_C_threshold_probability"]) for row in saved])
    saved_threshold = np.array([float(row["cp_classification_C_threshold_threshold"]) for row in saved])
    probability_error = float(np.max(np.abs(probabilities - saved_probability)))
    threshold_error = float(np.max(np.abs(thresholds - saved_threshold)))
    tp = int(np.sum((y == 1) & (probabilities >= thresholds)))
    fp = int(np.sum((y == 0) & (probabilities >= thresholds)))
    if probability_error > 1e-12 or threshold_error > 1e-12 or (tp, fp) != (12, 22):
        raise ValueError("Original 119-subject E5 candidate C cannot be reproduced faithfully")
    return {"status": "PASS", "historical_subjects": 119, "true_positives": tp,
            "false_positives": fp, "maximum_saved_probability_error": probability_error,
            "maximum_saved_threshold_error": threshold_error}


def gate() -> dict[str, Any]:
    if sha256(CONFIG) != CONFIG_SHA256 or sha256(METADATA) != METADATA_SHA256:
        raise ValueError("Locked protocol or canonical metadata hash differs")
    audit = json.loads(AUDIT.read_text())
    for name in ("eyelid_e5", "nail_yakimov"):
        if audit[name]["checksums"]["status"] != "passed" or audit[name]["oof_metrics"]["status"] != "passed":
            raise ValueError(f"Historical preservation audit failed: {name}")
    checked = {}
    for bundle, names in ((E5, ("frozen_features.npz", "subject_folds.csv", "oof_predictions.csv",
                                "public_classification/best.pt")),
                          (NAIL, ("cross_dataset/local_shared_features.npz",))):
        ledger = json.loads((bundle / "checksum_manifest.json").read_text())
        for name in names:
            actual = sha256(bundle / name)
            if ledger.get(name) != actual:
                raise ValueError(f"Sealed source checksum mismatch: {bundle / name}")
            checked[str((bundle / name).relative_to(ROOT))] = actual
    eye_rows = csv_rows(E5 / "subject_folds.csv")
    saved_rows = csv_rows(E5 / "oof_predictions.csv")
    if len(eye_rows) != 119 or len(saved_rows) != 119:
        raise ValueError("Original E5 cohort size changed")
    original_ids = [row["subject_id"] for row in eye_rows]
    if len(set(original_ids)) != 119 or original_ids != [row["subject_id"] for row in saved_rows]:
        raise ValueError("E5 subject alignment changed")
    original_y = np.array([int(row["label"]) for row in eye_rows])
    original_folds = np.array([int(row["fold"]) for row in eye_rows])
    with np.load(E5 / "frozen_features.npz", allow_pickle=False) as feature_file:
        x_119 = feature_file["cp_classification"].astype(float)
    if x_119.shape != (119, 594) or not np.isfinite(x_119).all():
        raise ValueError("E5 frozen feature schema or values changed")
    replay = historical_replay(x_119, original_y, original_folds, saved_rows)
    with np.load(NAIL / "cross_dataset/local_shared_features.npz", allow_pickle=False) as nail_file:
        ids = nail_file["subjects"].astype(str)
        y = nail_file["labels"].astype(int)
        folds = nail_file["folds"].astype(int)
        nail_x = nail_file["shared21"].astype(float)
        hb = nail_file["hb_g_dl"].astype(float)
    if len(ids) != 114 or len(set(ids)) != 114 or np.bincount(y, minlength=2).tolist() != [95, 19]:
        raise ValueError("Matched nail cohort or labels changed")
    map_eye = {subject: index for index, subject in enumerate(original_ids)}
    if not set(ids).issubset(map_eye):
        raise ValueError("Nail IDs absent from E5")
    index = np.array([map_eye[subject] for subject in ids])
    if not np.array_equal(original_y[index], y) or not np.array_equal(original_folds[index], folds):
        raise ValueError("Matched E5/nail label or outer fold disagreement")
    if nail_x.shape != (114, 21) or not np.isfinite(nail_x).all():
        raise ValueError("Nail 21-feature schema changed")
    support = {}
    for fold in range(1, 6):
        counts = np.bincount(y[folds == fold], minlength=2).tolist()
        if counts not in ([19, 4], [18, 4], [20, 3]):
            raise ValueError(f"Outer fold {fold} class support changed")
        support[str(fold)] = {"non_anemia": counts[0], "anemia": counts[1]}
    return {"subjects": ids, "labels": y, "folds": folds, "x_eye": x_119[index],
            "x_nail": nail_x, "hb_g_dl": hb, "feature_hashes": checked,
            "historical_replay": replay, "fold_support": support,
            "metadata_mtime_epoch": int(METADATA.stat().st_mtime)}


def fit_base(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray, ids: np.ndarray,
             train: np.ndarray) -> tuple[Pipeline, Pipeline, dict[str, Any]]:
    labels = y[train]
    candidates = []
    for c in NAIL_C:
        oof = np.full(len(train), np.nan)
        for subtrain, val in nail_inner_partitions(ids[train], labels):
            model = checked_fit(nail_model(c), x_nail[train[subtrain]], labels[subtrain])
            oof[val] = model.predict_proba(x_nail[train[val]])[:, 1]
        candidates.append({"C": c, "inner_oof_log_loss": float(log_loss(labels, oof, labels=[0, 1]))})
    selected = min(candidates, key=lambda item: (item["inner_oof_log_loss"], item["C"]))
    eyelid = checked_fit(e5_pipeline(), x_eye[train], labels)
    nail = checked_fit(nail_model(selected["C"]), x_nail[train], labels)
    return eyelid, nail, {"nail_selected_C": selected["C"], "nail_C_candidates": candidates}


def crossfit_base(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray, ids: np.ndarray,
                  train: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    scores = np.full((len(train), 2), np.nan)
    scopes = []
    for number, (subtrain, val) in enumerate(complete_partitions(y[train]), 1):
        eyelid, nail, selected = fit_base(x_eye, x_nail, y, ids, train[subtrain])
        scores[val, 0] = eyelid.predict_proba(x_eye[train[val]])[:, 1]
        scores[val, 1] = nail.predict_proba(x_nail[train[val]])[:, 1]
        scopes.append({"fold": number, "training_indices": train[subtrain].tolist(),
                       "validation_indices": train[val].tolist(), **selected})
    if not np.isfinite(scores).all() or not np.all((scores > 0) & (scores < 1)):
        raise ValueError("Cross-fitted base score failure")
    return scores, scopes


def fit_complete(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray, ids: np.ndarray,
                 train: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    eyelid, nail, selected = fit_base(x_eye, x_nail, y, ids, train)
    oof, scopes = crossfit_base(x_eye, x_nail, y, ids, train)
    calibrators = [checked_fit(LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000),
                               logits(oof[:, col]), y[train]) for col in range(2)]
    return {"eyelid": eyelid, "nail": nail, "calibrators": calibrators}, {
        "training_indices": train.tolist(), "training_labels": y[train].tolist(),
        "base_selection": selected, "crossfit_scopes": scopes,
        "crossfit_base_oof": oof.tolist()}


def score_complete(model: dict[str, Any], x_eye: np.ndarray, x_nail: np.ndarray,
                   test: np.ndarray) -> dict[str, np.ndarray]:
    eye = model["eyelid"].predict_proba(x_eye[test])[:, 1]
    nail = model["nail"].predict_proba(x_nail[test])[:, 1]
    cal_eye = model["calibrators"][0].predict_proba(logits(eye))[:, 1]
    cal_nail = model["calibrators"][1].predict_proba(logits(nail))[:, 1]
    result = {"eyelid": eye, "nail": nail, "calibrated_eyelid": cal_eye,
              "calibrated_nail": cal_nail, "mean": (cal_eye + cal_nail) / 2,
              "soft_or": np.maximum(cal_eye, cal_nail)}
    if any(not np.isfinite(values).all() for values in result.values()):
        raise ValueError("Nonfinite held-out score")
    return result


def inner_complete_oof(x_eye: np.ndarray, x_nail: np.ndarray, y: np.ndarray,
                       ids: np.ndarray, train: np.ndarray) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    scores = {arm: np.full(len(train), np.nan) for arm in SCORE_ARMS}
    scopes = []
    for number, (subtrain, val) in enumerate(complete_partitions(y[train]), 1):
        model, record = fit_complete(x_eye, x_nail, y, ids, train[subtrain])
        predicted = score_complete(model, x_eye, x_nail, train[val])
        for arm in SCORE_ARMS:
            scores[arm][val] = predicted[arm]
        scopes.append({"fold": number, "training_indices": train[subtrain].tolist(),
                       "validation_indices": train[val].tolist(),
                       "base_selection": record["base_selection"],
                       "crossfit_scopes": record["crossfit_scopes"]})
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Incomplete complete-pipeline inner scores")
    return scores, scopes


def measure(y: np.ndarray, score: np.ndarray, decision: np.ndarray,
            *, ranking_type: str = "continuous") -> dict[str, Any]:
    tp = int(np.sum((y == 1) & (decision == 1)))
    fn = int(np.sum((y == 1) & (decision == 0)))
    tn = int(np.sum((y == 0) & (decision == 0)))
    fp = int(np.sum((y == 0) & (decision == 1)))
    referred = tp + fp
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return {"anemia_detected": tp, "missed_anemia": fn, "true_negatives": tn,
            "false_positives": fp, "sensitivity": sensitivity, "specificity": specificity,
            "accuracy": (tp + tn) / len(y), "roc_auc": float(roc_auc_score(y, score)),
            "average_precision": float(average_precision_score(y, score)),
            "precision": tp / referred if referred else None,
            "negative_predictive_value": tn / (tn + fn) if tn + fn else None,
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
            "positive_screening_rate": referred / len(y),
            "referrals_per_anemia_detected": referred / tp if tp else None,
            "ranking_type": ranking_type}


def intervals(y: np.ndarray, scores: dict[str, np.ndarray],
              decisions: dict[str, np.ndarray]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    negatives, positives = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    keys = ("sensitivity", "specificity", "accuracy", "roc_auc", "average_precision",
            "precision", "negative_predictive_value", "balanced_accuracy",
            "positive_screening_rate", "referrals_per_anemia_detected")
    samples = {arm: {key: [] for key in keys} for arm in ARMS}
    for _ in range(5000):
        draw = np.r_[rng.choice(negatives, len(negatives), replace=True),
                     rng.choice(positives, len(positives), replace=True)]
        for arm in ARMS:
            result = measure(y[draw], scores[arm][draw], decisions[arm][draw],
                             ranking_type="binary_decision_only" if arm == "or" else "continuous")
            for key in keys:
                samples[arm][key].append(np.nan if result[key] is None else result[key])
    output: dict[str, Any] = {"resamples": 5000, "seed": SEED, "arms": {},
                              "paired_minus_eyelid": {}}
    for arm in ARMS:
        output["arms"][arm] = {key: np.nanquantile(values, [0.025, 0.975]).tolist()
                               for key, values in samples[arm].items()
                               if np.isfinite(values).any()}
        if arm != "eyelid":
            output["paired_minus_eyelid"][arm] = {
                key: np.nanquantile(np.array(values) - np.array(samples["eyelid"][key]),
                                    [0.025, 0.975]).tolist()
                for key, values in samples[arm].items()
                if np.isfinite(values).any() and np.isfinite(samples["eyelid"][key]).any()}
    output["limitation"] = "Paired class-stratified fixed-OOF intervals omit refit, prior model choice and independent-participant uncertainty."
    return output


def case_analysis(ids: np.ndarray, y: np.ndarray, decisions: dict[str, np.ndarray],
                  scores: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    private = {}
    aggregate = {}
    baseline = decisions["eyelid"]
    for arm in ARMS[1:]:
        added = (y == 1) & (decisions[arm] == 1) & (baseline == 0)
        lost = (y == 1) & (decisions[arm] == 0) & (baseline == 1)
        new_fp = (y == 0) & (decisions[arm] == 1) & (baseline == 0)
        cleared_fp = (y == 0) & (decisions[arm] == 0) & (baseline == 1)
        groups = {"added_anemia": ids[added].tolist(), "lost_anemia": ids[lost].tolist(),
                  "new_false_positives": ids[new_fp].tolist(),
                  "cleared_false_positives": ids[cleared_fp].tolist()}
        private[arm] = groups
        aggregate[arm] = {name: len(members) for name, members in groups.items()}
        aggregate[arm]["net_extra_referrals"] = int(decisions[arm].sum() - baseline.sum())
        if arm in ("mean", "soft_or"):
            number_referred = int(decisions[arm].sum())
            top = np.argsort(-scores["eyelid"], kind="stable")[:number_referred]
            aggregate[arm]["eyelid_top_same_referral_count_anemia_detected_descriptive"] = int(y[top].sum())
            aggregate[arm]["fusion_selected_anemia_detected"] = int(((y == 1) & (decisions[arm] == 1)).sum())
    return private, aggregate


def make_figures(output: Path, y: np.ndarray, scores: dict[str, np.ndarray],
                 metrics: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = {"eyelid": "E5 eyelid", "nail": "Central nail", "mean": "Calibrated mean",
              "soft_or": "Calibrated max"}
    for arm in SCORE_ARMS:
        fpr, tpr, _ = roc_curve(y, scores[arm])
        precision, recall, _ = precision_recall_curve(y, scores[arm])
        axes[0].plot(1 - fpr, tpr, label=labels[arm])
        axes[1].plot(recall, precision, label=labels[arm])
        axes[2].plot((fpr * np.sum(y == 0) + tpr * np.sum(y == 1)) / len(y),
                     tpr, label=labels[arm])
    colors = {"eyelid": "tab:blue", "nail": "tab:orange", "or": "tab:purple",
              "mean": "tab:green", "soft_or": "tab:red"}
    for arm in ARMS:
        m = metrics[arm]
        point = {"marker": "X" if arm == "or" else "o", "s": 50 if arm == "or" else 30,
                 "color": colors[arm], "zorder": 4}
        if arm == "or":
            point["label"] = "Fixed OR point"
        axes[0].scatter(m["specificity"], m["sensitivity"], **point)
        axes[2].scatter(m["positive_screening_rate"], m["sensitivity"], **point)
    axes[0].axvline(MIN_SPEC, color="gray", linestyle="--", label="0.70 inner floor")
    axes[1].axhline(y.mean(), color="gray", linestyle="--", label="Prevalence")
    axes[2].axvline(MAX_REFERRAL, color="gray", linestyle="--", label="0.40 inner cap")
    axes[0].set(xlabel="Specificity", ylabel="Sensitivity", title="Held-out sensitivity–specificity")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Held-out precision–recall")
    axes[2].set(xlabel="Fraction referred", ylabel="Sensitivity", title="Held-out referral trade-off")
    for ax in axes:
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7)
    fig.suptitle("Exploratory internal CV; curves descriptive, dots are locked operating points")
    fig.tight_layout()
    fig.savefig(output / "sensitivity_tradeoff.png", dpi=180)
    fig.savefig(output / "sensitivity_tradeoff.svg")
    plt.close(fig)


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    if (not output.is_relative_to(ROOT / "data/processed")
            or not output.name.startswith("multimodal_fusion_sensitivity_2026-10-25_v")
            or output.exists()
            or subprocess.run(["git", "check-ignore", "-q", str(output / "private.csv")],
                              cwd=ROOT).returncode != 0):
        raise ValueError("Require a new ignored versioned output under data/processed")
    data = gate()
    ids, y, folds = data["subjects"], data["labels"], data["folds"]
    x_eye, x_nail = data["x_eye"], data["x_nail"]
    output.mkdir(mode=0o700)
    save_json(output / "protocol_receipt.json", {"protocol_path": str(CONFIG),
        "protocol_sha256": CONFIG_SHA256,
        "before_new_matched_fit_local_time": datetime.now(ZoneInfo("Asia/Manila")).isoformat(),
        "canonical_metadata_sha256": METADATA_SHA256,
        "canonical_metadata_mtime_epoch": data["metadata_mtime_epoch"],
        "sealed_source_hashes": data["feature_hashes"],
        "original_E5_119_subject_replay": data["historical_replay"],
        "fold_class_support": data["fold_support"],
        "python": platform.python_version(), "numpy": np.__version__})
    np.savez_compressed(output / "matched_features_private.npz", subjects=ids, labels=y,
                        folds=folds, hb_g_dl=data["hb_g_dl"],
                        eyelid_e5_cp_classification594=x_eye, nail_central21=x_nail)
    all_scores = {name: np.full(114, np.nan) for name in (*SCORE_ARMS,
                   "calibrated_eyelid", "calibrated_nail")}
    decisions = {arm: np.full(114, -1, dtype=int) for arm in (*ARMS, "eyelid_historical_080")}
    thresholds = {arm: np.full(114, np.nan) for arm in (*SCORE_ARMS, "eyelid_historical_080")}
    fold_summary = {}
    for fold in range(1, 6):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(ids[train]) & set(ids[test]) or len(train) + len(test) != 114:
            raise ValueError("Outer subject leakage")
        folder = output / f"fold_{fold}"
        folder.mkdir(mode=0o700)
        inner, inner_scopes = inner_complete_oof(x_eye, x_nail, y, ids, train)
        rules = {arm: choose_cutoff(y[train], inner[arm]) for arm in SCORE_ARMS}
        historical = historical_cutoff(y[train], inner["eyelid"])
        np.savez_compressed(folder / "inner_complete_oof_private.npz", subjects=ids[train],
                            labels=y[train], **inner)
        model, fit_record = fit_complete(x_eye, x_nail, y, ids, train)
        predicted = score_complete(model, x_eye, x_nail, test)
        for arm in all_scores:
            all_scores[arm][test] = predicted[arm]
        for arm in SCORE_ARMS:
            thresholds[arm][test] = rules[arm]["threshold"]
            decisions[arm][test] = (predicted[arm] >= rules[arm]["threshold"]).astype(int)
        decisions["or"][test] = decisions["eyelid"][test] | decisions["nail"][test]
        thresholds["eyelid_historical_080"][test] = historical["threshold"]
        decisions["eyelid_historical_080"][test] = (
            predicted["eyelid"] >= historical["threshold"]).astype(int)
        joblib.dump(model, folder / "complete_pipeline.joblib", compress=3)
        save_json(folder / "scope_and_selection_private.json", {
            "outer_fold": fold, "outer_training_subjects": ids[train].tolist(),
            "outer_heldout_subjects": ids[test].tolist(),
            "inner_complete_scopes": inner_scopes, "final_training": fit_record,
            "rules": rules, "eyelid_historical_080_rule": historical})
        fold_summary[str(fold)] = {"training_subjects": len(train), "heldout_subjects": len(test),
                                   "nail_C": fit_record["base_selection"]["nail_selected_C"],
                                   "inner_rules": rules, "eyelid_historical_080": historical}
        print(f"sensitivity-first fold {fold}/5: train={len(train)} heldout={len(test)}", flush=True)
    if any(not np.isfinite(value).all() for value in all_scores.values()) or any(
            not np.isin(value, [0, 1]).all() for value in decisions.values()):
        raise ValueError("Incomplete outer OOF coverage")
    np.savez_compressed(output / "oof_predictions_private.npz", subjects=ids, labels=y,
                        folds=folds, **{f"score_{arm}": value for arm, value in all_scores.items()},
                        **{f"decision_{arm}": value for arm, value in decisions.items()},
                        **{f"threshold_{arm}": value for arm, value in thresholds.items()})
    scores = {arm: all_scores[arm] if arm != "or" else decisions["or"].astype(float)
              for arm in ARMS}
    metrics = {arm: measure(y, scores[arm], decisions[arm],
                            ranking_type="binary_decision_only" if arm == "or" else "continuous")
               for arm in ARMS}
    historical_metric = measure(y, all_scores["eyelid"], decisions["eyelid_historical_080"])
    private_cases, aggregate_cases = case_analysis(ids, y, decisions, scores)
    save_json(output / "case_analysis_private.json", private_cases)
    uncertainty = intervals(y, scores, decisions)
    save_json(output / "metrics.json", {"cohort": {"subjects": 114, "anemia": 19,
        "non_anemia": 95}, "arms": metrics, "eyelid_historical_080_reference": historical_metric,
        "paired_uncertainty": uncertainty, "case_changes_vs_eyelid": aggregate_cases,
        "fold_selections": fold_summary, "outer_heldout_constraints": {
            arm: {"specificity_at_least_070": metrics[arm]["specificity"] >= MIN_SPEC,
                  "referral_at_most_040": metrics[arm]["positive_screening_rate"] <= MAX_REFERRAL}
            for arm in ARMS}, "exploratory_internal_cv": True,
        "binary_OR_AUC_AP_caution": "Two-level decision metrics, not continuous ranking evidence"})
    make_figures(output, y, scores, metrics)
    check = verify(output)
    save_json(output / "validation_report.json", check)
    return {"output": str(output), "metrics": metrics, "validation": check["status"]}


def verify(output: Path) -> dict[str, Any]:
    data = gate()
    ids, y, folds = data["subjects"], data["labels"], data["folds"]
    with np.load(output / "oof_predictions_private.npz", allow_pickle=False) as saved:
        if (not np.array_equal(saved["subjects"], ids)
                or not np.array_equal(saved["labels"], y)
                or not np.array_equal(saved["folds"], folds)):
            raise ValueError("OOF subject/label/fold identity mismatch")
        for fold in range(1, 6):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            folder = output / f"fold_{fold}"
            scope = json.loads((folder / "scope_and_selection_private.json").read_text())
            if (scope["outer_training_subjects"] != ids[train].tolist()
                    or scope["outer_heldout_subjects"] != ids[test].tolist()):
                raise ValueError("Outer subject scope mismatch")
            for record in scope["inner_complete_scopes"]:
                if (set(record["training_indices"]) & set(record["validation_indices"])
                        or not set(record["training_indices"] + record["validation_indices"]).issubset(set(train))):
                    raise ValueError("Inner complete-pipeline leakage")
                for sub in record["crossfit_scopes"]:
                    if (set(sub["training_indices"]) & set(sub["validation_indices"])
                            or not set(sub["training_indices"] + sub["validation_indices"]).issubset(set(record["training_indices"]))):
                        raise ValueError("Nested crossfit leakage")
            full = scope["final_training"]
            if full["training_indices"] != train.tolist():
                raise ValueError("Final training scope mismatch")
            for sub in full["crossfit_scopes"]:
                if (set(sub["training_indices"]) & set(sub["validation_indices"])
                        or not set(sub["training_indices"] + sub["validation_indices"]).issubset(set(train))):
                    raise ValueError("Final calibration crossfit leakage")
            with np.load(folder / "inner_complete_oof_private.npz", allow_pickle=False) as inner:
                if not np.array_equal(inner["subjects"], ids[train]) or not np.array_equal(inner["labels"], y[train]):
                    raise ValueError("Inner OOF alignment mismatch")
                for arm in SCORE_ARMS:
                    rule = choose_cutoff(y[train], inner[arm])
                    if rule != scope["rules"][arm] or not np.all(
                            saved[f"threshold_{arm}"][test] == rule["threshold"]):
                        raise ValueError("Training-only sensitivity cutoff replay mismatch")
                historical = historical_cutoff(y[train], inner["eyelid"])
                if historical != scope["eyelid_historical_080_rule"]:
                    raise ValueError("E5 historical-cutoff replay mismatch")
            model = joblib.load(folder / "complete_pipeline.joblib")
            np.testing.assert_allclose(model["eyelid"].named_steps["projection"].embedding_scaler_.mean_,
                                       data["x_eye"][train, 18:].mean(axis=0), rtol=0, atol=1e-12)
            np.testing.assert_allclose(model["nail"].named_steps["scaler"].center_,
                                       np.median(data["x_nail"][train], axis=0), rtol=0, atol=1e-12)
            predicted = score_complete(model, data["x_eye"], data["x_nail"], test)
            for arm, values in predicted.items():
                np.testing.assert_allclose(values, saved[f"score_{arm}"][test], rtol=0, atol=1e-12)
            for arm in SCORE_ARMS:
                decision = (predicted[arm] >= scope["rules"][arm]["threshold"]).astype(int)
                if not np.array_equal(decision, saved[f"decision_{arm}"][test]):
                    raise ValueError("Held-out decision replay mismatch")
            if not np.array_equal(saved["decision_or"][test],
                                  saved["decision_eyelid"][test] | saved["decision_nail"][test]):
                raise ValueError("Fixed OR replay mismatch")
        measured = {arm: measure(y, saved[f"score_{arm}"] if arm != "or" else
                                 saved["decision_or"].astype(float), saved[f"decision_{arm}"],
                                 ranking_type="binary_decision_only" if arm == "or" else "continuous")
                    for arm in ARMS}
        if measured != json.loads((output / "metrics.json").read_text())["arms"]:
            raise ValueError("Aggregate metric replay mismatch")
    return {"status": "PASS", "matched_subjects": 114, "outer_folds": 5,
            "original_E5_119_subject_replay": data["historical_replay"]["status"],
            "sealed_feature_and_metadata_hash_gate": "PASS",
            "complete_pipeline_scope_exclusivity": "PASS",
            "training_only_scaler_and_threshold_replay": "PASS",
            "saved_model_prediction_and_metric_replay": "PASS"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("gate", "run", "verify"))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/processed/multimodal_fusion_sensitivity_2026-10-25_v1")
    args = parser.parse_args()
    if args.command == "gate":
        result = gate()
        print(json.dumps({"status": "READY", "subjects": len(result["subjects"]),
                          "fold_support": result["fold_support"],
                          "historical_E5_replay": result["historical_replay"],
                          "protocol_sha256": CONFIG_SHA256}, indent=2))
    elif args.command == "run":
        print(json.dumps(run(args.output), indent=2))
    else:
        print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
