"""Matched Yakimov public-to-AIMA nail Hb and anemia transfer experiment.

Run only after the public notebook reproduction. All patient-level results stay
in the ignored versioned output bundle; historical E1 and ROI bundles are read.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import (average_precision_score, log_loss, roc_auc_score,
                             mean_absolute_error)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from . import local_color_features as color
from .local_eyelid_validation import sha256, strict_csv
from .local_nail_central_roi_experiment import (DEFAULT_OUTPUT as ROI_OUTPUT,
                                                E1_OUTPUT, current_cohort,
                                                central_rectangle)
from .local_nail_hb_e1 import ROOT, inner_partitions
from .local_nail_hb_evaluation import (anemia_metrics, clinical_cutoffs,
                                       paired_mae, regression_metrics, uncertainty,
                                       wilson)
from .verify_local_nail_central_roi import verify as verify_roi
from .verify_local_nail_hb_e1 import verify as verify_e1
from .yakimov_public_replication import (L1_RATIOS, OUTPUT, central_percentiles,
                                          hash_file, notebook_grid, notebook_model,
                                          write_json, write_npz)

LOCKED_PROTOCOL_SHA256 = "e7499d63e2eede1d4f8fbdc65dc19aa1f3cd534bc56acae6a89b93b5e0ebbf95"
LOCAL_ALPHAS = np.logspace(-2, 3, num=11)
CLASSIFIER_C = (0.01, 0.1, 1.0, 10.0, 100.0)
MIN_INNER_SPECIFICITY = 0.85
BOOTSTRAPS = 2000
SEED = 20261022


def local_shared_features(rows: list[dict[str, str]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Apply the published center-box geometry to managed local RGB rasters."""
    features, rendering = [], []
    for index, row in enumerate(rows):
        _, managed, approved_mask, audit = color.render_pair(ROOT, row)
        rectangle = central_rectangle(approved_mask)
        yy, xx = np.where(rectangle == 255)
        box = managed[yy.min():yy.max() + 1, xx.min():xx.max() + 1, :]
        if box.shape[:2] != (yy.max() - yy.min() + 1, xx.max() - xx.min() + 1):
            raise ValueError("Local central rectangle cannot be sliced contiguously")
        # Already central: percentile extraction must not crop a second time.
        values = np.concatenate([np.percentile(box[:, :, channel].ravel(),
                                               (5, 15, 25, 50, 75, 85, 95))
                                 for channel in range(3)])
        if values.shape != (21,) or not np.isfinite(values).all():
            raise ValueError("Invalid local shared nail feature vector")
        features.append(values)
        rendering.append({"subject_id": row["subject_id"],
                          "central_rectangle_pixels": int(np.count_nonzero(rectangle)),
                          "approved_mask_pixels": int(np.count_nonzero(approved_mask)),
                          **audit})
        if (index + 1) % 20 == 0:
            print(f"local shared features {index + 1}/114", flush=True)
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.shape != (114, 21):
        raise ValueError("Local shared feature matrix is not 114x21")
    return matrix, rendering


def en_pipeline(alpha: float, l1_ratio: float) -> Pipeline:
    return Pipeline([("scaler", RobustScaler()),
                     ("regressor", ElasticNet(alpha=alpha, l1_ratio=l1_ratio,
                                              max_iter=10000))])


def fit_en(features: np.ndarray, hb_g_l: np.ndarray, alpha: float,
           l1_ratio: float, weights: np.ndarray | None = None) -> Pipeline:
    model = en_pipeline(alpha, l1_ratio)
    fit_kwargs = {} if weights is None else {"regressor__sample_weight": weights}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(features, hb_g_l, **fit_kwargs)
    return model


def mixed_training(public_x: np.ndarray, public_y: np.ndarray,
                   local_x: np.ndarray, local_y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give the public and local training corpora equal total sample weight."""
    if len(local_x) < 1 or len(public_x) != 250:
        raise ValueError("Joint adaptation requires 250 public and nonempty local training rows")
    features = np.concatenate([public_x, local_x])
    target = np.concatenate([public_y, local_y])
    weight = np.concatenate([np.ones(len(public_x)),
                             np.full(len(local_x), len(public_x) / len(local_x))])
    return features, target, weight


def select_en(local_x: np.ndarray, local_y: np.ndarray,
              subjects: np.ndarray, labels: np.ndarray,
              public_x: np.ndarray | None = None,
              public_y: np.ndarray | None = None) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Choose regularization by pooled local inner OOF MAE only."""
    if (public_x is None) != (public_y is None):
        raise ValueError("Public features and targets must be supplied together")
    inner = inner_partitions(subjects, labels)
    trace: list[dict[str, float]] = []
    best_score = float("inf")
    best: dict[str, float] | None = None
    for alpha in LOCAL_ALPHAS:
        for l1 in L1_RATIOS:
            predicted = np.full(len(local_y), np.nan)
            for train, validation in inner:
                if public_x is None:
                    train_x, train_y, weights = local_x[train], local_y[train], None
                else:
                    train_x, train_y, weights = mixed_training(
                        public_x, public_y, local_x[train], local_y[train])
                model = fit_en(train_x, train_y, float(alpha), float(l1), weights)
                predicted[validation] = model.predict(local_x[validation])
            if not np.isfinite(predicted).all():
                raise ValueError("Inner Elastic Net predictions incomplete")
            score = float(mean_absolute_error(local_y, predicted))
            trace.append({"alpha": float(alpha), "l1_ratio": float(l1),
                          "inner_local_mae_g_l": score})
            if score < best_score - 1e-12:
                best_score = score
                best = {"alpha": float(alpha), "l1_ratio": float(l1)}
    if best is None:
        raise ValueError("No Elastic Net candidate was selected")
    return best, trace


def fit_local_regression_branch(name: str, local_x: np.ndarray, hb_g_l: np.ndarray,
                                subjects: np.ndarray, labels: np.ndarray,
                                folds: np.ndarray, output: Path,
                                public_x: np.ndarray | None = None,
                                public_y: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    predictions = np.full(len(subjects), np.nan)
    selections: dict[str, Any] = {}
    for fold in range(1, 6):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(subjects[train]) & set(subjects[test]):
            raise ValueError("Outer fold has repeated subject")
        params, search = select_en(local_x[train], hb_g_l[train], subjects[train],
                                   labels[train], public_x, public_y)
        if public_x is None:
            fit_x, fit_y, weights = local_x[train], hb_g_l[train], None
        else:
            fit_x, fit_y, weights = mixed_training(public_x, public_y,
                                                  local_x[train], hb_g_l[train])
        model = fit_en(fit_x, fit_y, params["alpha"], params["l1_ratio"], weights)
        predictions[test] = model.predict(local_x[test])
        folder = output / name / f"fold_{fold}"
        folder.mkdir(parents=True, mode=0o700)
        model_file = folder / "elastic_net.joblib"
        if model_file.exists():
            raise FileExistsError(model_file)
        joblib.dump(model, model_file, compress=3)
        model_file.chmod(0o600)
        selections[str(fold)] = {
            "params": params, "search": search,
            "selected_inner_local_mae_g_l": next(x["inner_local_mae_g_l"] for x in search
                                                  if x["alpha"] == params["alpha"] and
                                                  x["l1_ratio"] == params["l1_ratio"]),
            "training_subjects": subjects[train].tolist(),
            "evaluation_subjects": subjects[test].tolist(),
            "training_rows": int(len(fit_x)),
            "local_training_rows": int(len(train)),
            "public_training_rows": 0 if public_x is None else int(len(public_x)),
            "scaler_center": model.named_steps["scaler"].center_.tolist(),
            "scaler_scale": model.named_steps["scaler"].scale_.tolist(),
            "selected_model_n_iter": int(model.named_steps["regressor"].n_iter_),
            "selected_model_converged_before_limit": bool(model.named_steps["regressor"].n_iter_ < 10000),
        }
        write_json(folder / "selection.json", selections[str(fold)])
        print(f"{name} fold {fold}/5 alpha={params['alpha']:.5g} l1={params['l1_ratio']}", flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("Outer Elastic Net predictions incomplete")
    return predictions, selections


def classifier_pipeline(c: float) -> Pipeline:
    return Pipeline([("scaler", RobustScaler()),
                     ("classifier", LogisticRegression(C=c, class_weight="balanced",
                                                       solver="liblinear", max_iter=5000))])


def choose_threshold(labels: np.ndarray, score: np.ndarray,
                     min_specificity: float = MIN_INNER_SPECIFICITY) -> dict[str, float]:
    """Maximize inner OOF sensitivity at the locked specificity constraint."""
    labels = np.asarray(labels, dtype=int)
    score = np.asarray(score, dtype=float)
    if set(labels) != {0, 1} or not np.isfinite(score).all():
        raise ValueError("Both classes and finite inner OOF scores are required")
    candidate = np.r_[np.nextafter(score.max(), np.inf), np.unique(score)]
    feasible = []
    for threshold in candidate:
        positive = score >= threshold
        sensitivity = float(np.mean(positive[labels == 1]))
        specificity = float(np.mean(~positive[labels == 0]))
        if specificity + 1e-12 >= min_specificity:
            feasible.append((sensitivity, specificity, float(threshold)))
    if not feasible:
        raise ValueError("No classifier threshold meets the prespecified specificity constraint")
    sensitivity, specificity, threshold = max(feasible)
    return {"threshold": threshold, "inner_oof_sensitivity": sensitivity,
            "inner_oof_specificity": specificity, "minimum_inner_oof_specificity": min_specificity}


def fit_local_classifier(local_x: np.ndarray, labels: np.ndarray,
                         subjects: np.ndarray, folds: np.ndarray,
                         output: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    probabilities = np.full(len(labels), np.nan)
    decisions = np.full(len(labels), -1, dtype=int)
    applied_thresholds = np.full(len(labels), np.nan)
    selections: dict[str, Any] = {}
    for fold in range(1, 6):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner = inner_partitions(subjects[train], labels[train])
        candidate_scores = []
        candidate_oof = {}
        for c in CLASSIFIER_C:
            oof = np.full(len(train), np.nan)
            for inner_train, inner_val in inner:
                model = classifier_pipeline(c)
                model.fit(local_x[train][inner_train], labels[train][inner_train])
                oof[inner_val] = model.predict_proba(local_x[train][inner_val])[:, 1]
            if not np.isfinite(oof).all():
                raise ValueError("Classifier inner OOF scores incomplete")
            loss = float(log_loss(labels[train], oof, labels=[0, 1]))
            candidate_scores.append({"C": c, "inner_oof_log_loss": loss})
            candidate_oof[c] = oof
        selected = min(candidate_scores, key=lambda x: (x["inner_oof_log_loss"], x["C"]))
        threshold = choose_threshold(labels[train], candidate_oof[selected["C"]])
        model = classifier_pipeline(selected["C"])
        model.fit(local_x[train], labels[train])
        probabilities[test] = model.predict_proba(local_x[test])[:, 1]
        decisions[test] = (probabilities[test] >= threshold["threshold"]).astype(int)
        applied_thresholds[test] = threshold["threshold"]
        folder = output / "direct_classifier" / f"fold_{fold}"
        folder.mkdir(parents=True, mode=0o700)
        model_file = folder / "logistic.joblib"
        if model_file.exists():
            raise FileExistsError(model_file)
        joblib.dump(model, model_file, compress=3)
        model_file.chmod(0o600)
        selections[str(fold)] = {
            "selected_C": selected["C"], "candidate_scores": candidate_scores,
            **threshold, "training_subjects": subjects[train].tolist(),
            "evaluation_subjects": subjects[test].tolist(),
            "training_scaler_center": model.named_steps["scaler"].center_.tolist(),
            "training_scaler_scale": model.named_steps["scaler"].scale_.tolist(),
            "training_class_counts": dict(Counter(map(int, labels[train]))),
        }
        write_json(folder / "selection.json", selections[str(fold)])
        print(f"direct classifier fold {fold}/5 C={selected['C']} threshold={threshold['threshold']:.4f}", flush=True)
    if not np.isfinite(probabilities).all() or not np.isfinite(applied_thresholds).all() or np.any(decisions < 0):
        raise ValueError("Classifier outer predictions incomplete")
    return probabilities, decisions, applied_thresholds, selections


def screening_metrics(labels: np.ndarray, scores: np.ndarray,
                      decisions: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    decisions = np.asarray(decisions, dtype=int)
    if (set(labels) != {0, 1} or not np.isfinite(scores).all()
            or not np.isin(decisions, [0, 1]).all()):
        raise ValueError("Invalid screening inputs")
    tn = int(np.sum((labels == 0) & (decisions == 0)))
    fp = int(np.sum((labels == 0) & (decisions == 1)))
    fn = int(np.sum((labels == 1) & (decisions == 0)))
    tp = int(np.sum((labels == 1) & (decisions == 1)))
    return {"confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
            "anemia_detected": tp, "false_positives": fp,
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "sensitivity_wilson_95": wilson(tp, tp + fn),
            "specificity_wilson_95": wilson(tn, tn + fp),
            "auroc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores))}


def metric_bundle(hb_g_dl: np.ndarray, sex: np.ndarray,
                  predictions_g_dl: dict[str, np.ndarray],
                  classifier_score: np.ndarray, classifier_decision: np.ndarray) -> dict[str, Any]:
    labels = (hb_g_dl < clinical_cutoffs(sex)).astype(int)
    out: dict[str, Any] = {}
    for name, prediction in predictions_g_dl.items():
        decision = (prediction < clinical_cutoffs(sex)).astype(int)
        score = clinical_cutoffs(sex) - prediction
        out[name] = {
            "regression": regression_metrics(hb_g_dl, prediction),
            "regression_conditional_intervals": uncertainty(hb_g_dl, prediction, sex),
            "screening": screening_metrics(labels, score, decision),
            "prediction_range_g_dl": [float(prediction.min()), float(prediction.max())],
            "prediction_sd_g_dl": float(prediction.std(ddof=0)),
            "anemia_subgroup_mae_g_dl": float(np.abs(prediction[labels == 1] - hb_g_dl[labels == 1]).mean()),
        }
    out["direct_classifier"] = {
        "regression": None,
        "screening": screening_metrics(labels, classifier_score, classifier_decision),
        "threshold_policy": "prespecified inner-OOF specificity >=0.85; five outer-training selections",
    }
    return out


def paired_uncertainty(hb_g_dl: np.ndarray, sex: np.ndarray,
                       prediction: dict[str, np.ndarray],
                       score: dict[str, np.ndarray],
                       decision: dict[str, np.ndarray]) -> dict[str, Any]:
    labels = (hb_g_dl < clinical_cutoffs(sex)).astype(bool)
    rng = np.random.default_rng(SEED)
    class_indices = [np.flatnonzero(labels == value) for value in (False, True)]
    comparisons = (("public_only", "e1_ridge"), ("local_only", "e1_ridge"),
                   ("adapted", "local_only"), ("adapted", "e1_ridge"),
                   ("direct_classifier", "e1_ridge"),
                   ("central_rectangle", "e1_ridge"))
    result = {}
    for first, second in comparisons:
        record: dict[str, Any] = {}
        if first in prediction and second in prediction:
            record["paired_mae_first_minus_second"] = paired_mae(
                hb_g_dl, prediction[first], prediction[second], replicates=BOOTSTRAPS)
        draws = {name: [] for name in ("sensitivity", "specificity", "auroc", "average_precision")}
        for _ in range(BOOTSTRAPS):
            indices = np.concatenate([rng.choice(group, len(group), replace=True)
                                      for group in class_indices])
            truth = labels[indices]
            d1, d2 = decision[first][indices], decision[second][indices]
            s1, s2 = score[first][indices], score[second][indices]
            draws["sensitivity"].append(float(np.mean(d1[truth]) - np.mean(d2[truth])))
            draws["specificity"].append(float(np.mean(~d1[~truth]) - np.mean(~d2[~truth])))
            draws["auroc"].append(float(roc_auc_score(truth, s1) - roc_auc_score(truth, s2)))
            draws["average_precision"].append(float(average_precision_score(truth, s1)
                                                    - average_precision_score(truth, s2)))
        record["screening_difference_first_minus_second"] = {
            metric: {"point": float(np.mean(values)),
                     "conditional_95_interval": np.quantile(values, [0.025, 0.975]).tolist()}
            for metric, values in draws.items()}
        result[f"{first}_minus_{second}"] = record
    result["interval_limit"] = (
        "Fixed OOF predictions, subject bootstrap (class-stratified for screening), 2000 replicates; "
        "does not repeat model selection, represent independent validation, or correct repeated experiment choice.")
    return result


def run(output: Path = OUTPUT) -> dict[str, Any]:
    started = time.monotonic()
    if sha256(output / "locked_protocol.json") != LOCKED_PROTOCOL_SHA256:
        raise ValueError("Prespecified protocol changed before fitting")
    public_folder = output / "public_replication"
    if not (public_folder / "replication_metrics.json").is_file():
        raise ValueError("Published public baseline must reproduce before transfer")
    public_cache = np.load(public_folder / "features.npz", allow_pickle=False)
    public_ids = public_cache["patient_ids"]
    public_x = public_cache["nail_raw21"]
    public_hb_g_l = public_cache["hb_g_l"]
    if (public_x.shape != (250, 21) or len(set(public_ids.tolist())) != 250
            or not np.isfinite(public_x).all()):
        raise ValueError("Public shared features fail transfer readiness")
    e1_status = verify_e1(E1_OUTPUT)
    roi_status = verify_roi(ROI_OUTPUT)
    if e1_status["status"] != "PASS" or roi_status["status"] != "PASS":
        raise ValueError("Preserved AIMA comparison bundle failed verification")
    e1 = np.load(E1_OUTPUT / "features.npz", allow_pickle=False)
    central = np.load(ROI_OUTPUT / "oof_predictions.npz", allow_pickle=False)
    e1_pred = np.load(E1_OUTPUT / "predictions.npz", allow_pickle=False)
    subjects = e1["subjects"]
    folds = e1["folds"]
    hb_g_dl = e1["hb_g_dl"]
    labels = e1["labels"]
    sex = e1["sex"]
    if (not np.array_equal(subjects, central["subjects"])
            or not np.array_equal(subjects, e1_pred["subjects"])
            or not np.array_equal(folds, central["folds"])
            or not np.array_equal(hb_g_dl, central["hb_g_dl"])
            or not np.array_equal(e1_pred["ridge"], central["full_plate"])):
        raise ValueError("E1 and central reference predictions are not aligned")
    if (len(subjects) != 114 or len(set(subjects.tolist())) != 114
            or Counter(labels.tolist()) != Counter({0: 95, 1: 19})
            or set(folds.tolist()) != {1, 2, 3, 4, 5}):
        raise ValueError("Local subject or class support changed")
    e1_rows = strict_csv(E1_OUTPUT / "eligible_subject_inputs.csv")
    e1_folds = strict_csv(E1_OUTPUT / "outer_subject_folds.csv")
    rows, local_audit = current_cohort(e1_rows, e1_folds)
    if [row["subject_id"] for row in rows] != subjects.tolist():
        raise ValueError("Current local cohort order differs from E1")
    shared_x, rendering = local_shared_features(rows)
    hb_g_l = hb_g_dl * 10
    public_range = np.column_stack((public_x.min(axis=0), public_x.max(axis=0)))
    out_of_range = (shared_x < public_range[:, 0]) | (shared_x > public_range[:, 1])
    if not np.isfinite(shared_x).all():
        raise ValueError("Local shared features are nonfinite")
    cross = output / "cross_dataset"
    cross.mkdir(mode=0o700)
    write_npz(cross / "local_shared_features.npz", subjects=subjects, folds=folds,
              hb_g_dl=hb_g_dl, labels=labels, sex=sex, shared21=shared_x)
    write_json(cross / "local_rendering_audit.json", rendering)
    write_json(cross / "readiness.json", {
        "status": "READY_FOR_EXPLORATORY_TRAINING",
        "public_subjects": 250, "local_subjects": 114,
        "local_anemia": int(labels.sum()), "local_non_anemia": int((1 - labels).sum()),
        "local_folds": {str(fold): {"subjects": int(np.sum(folds == fold)),
                                     "anemia": int(np.sum(labels[folds == fold]))}
                        for fold in range(1, 6)},
        "local_source_review_audit": local_audit,
        "preserved_e1_verification": e1_status["status"],
        "preserved_central_verification": roi_status["status"],
        "shared_feature_shape_public": list(public_x.shape),
        "shared_feature_shape_local": list(shared_x.shape),
        "shared_feature_policy": "central rectangle raw RGB percentile values, no skin or white reference",
        "local_feature_values_outside_public_observed_minmax": int(out_of_range.sum()),
        "local_feature_cells": int(out_of_range.size),
        "local_subjects_with_any_outside_public_feature": int(out_of_range.any(axis=1).sum()),
        "public_age_sex_per_record": "unavailable",
        "local_age_range": [min(int(r["age"]) for r in rows), max(int(r["age"]) for r in rows)],
        "local_median_age": float(np.median([int(r["age"]) for r in rows])),
        "public_hb_g_dl_range": [float(public_hb_g_l.min() / 10), float(public_hb_g_l.max() / 10)],
        "local_hb_g_dl_range": [float(hb_g_dl.min()), float(hb_g_dl.max())],
        "public_full42_transfer": "BLOCKED_PREPROCESSING: local white patch and middle-finger skin crop unavailable",
        "reduced_nail21_transfer": "READY_FOR_EXPLORATORY_TRAINING with unverified cross-camera color comparability",
    })
    print("shared 21-feature transfer readiness passed; tuning public-only model", flush=True)
    public_search = notebook_grid(public_x, public_hb_g_l)
    public_model = public_search.best_estimator_
    public_local_prediction_g_l = public_model.predict(shared_x)
    model_file = cross / "public_only_shared21.joblib"
    if model_file.exists():
        raise FileExistsError(model_file)
    joblib.dump(public_model, model_file, compress=3)
    model_file.chmod(0o600)
    write_json(cross / "public_only_selection.json", {
        "training_public_subjects": 250, "local_labels_used_for_selection": False,
        "alpha": float(public_search.best_params_["regressor__alpha"]),
        "l1_ratio": float(public_search.best_params_["regressor__l1_ratio"]),
        "public_inner_cv_rmse_g_l": float(-public_search.best_score_),
        "grid_candidates": 500, "folds": 7})
    if not np.isfinite(public_local_prediction_g_l).all():
        raise ValueError("Public-only local Hb predictions are nonfinite")
    local_prediction_g_l, local_selection = fit_local_regression_branch(
        "local_only", shared_x, hb_g_l, subjects, labels, folds, cross)
    adapted_prediction_g_l, adapted_selection = fit_local_regression_branch(
        "adapted", shared_x, hb_g_l, subjects, labels, folds, cross,
        public_x, public_hb_g_l)
    class_score, class_decision, class_threshold, class_selection = fit_local_classifier(
        shared_x, labels, subjects, folds, cross)
    predictions_g_dl = {
        "e1_ridge": e1_pred["ridge"],
        "central_rectangle": central["central_rectangle"],
        "public_only": public_local_prediction_g_l / 10,
        "local_only": local_prediction_g_l / 10,
        "adapted": adapted_prediction_g_l / 10,
    }
    prediction_scores = {name: clinical_cutoffs(sex) - value
                         for name, value in predictions_g_dl.items()}
    prediction_scores["direct_classifier"] = class_score
    prediction_decisions = {name: value > 0 for name, value in prediction_scores.items()
                            if name != "direct_classifier"}
    prediction_decisions["direct_classifier"] = class_decision.astype(bool)
    metrics = metric_bundle(hb_g_dl, sex, predictions_g_dl, class_score, class_decision)
    comparisons = paired_uncertainty(hb_g_dl, sex, predictions_g_dl,
                                     prediction_scores, prediction_decisions)
    write_npz(cross / "local_predictions.npz", subjects=subjects, folds=folds,
              hb_g_dl=hb_g_dl, labels=labels, sex=sex,
              e1_ridge=predictions_g_dl["e1_ridge"],
              central_rectangle=predictions_g_dl["central_rectangle"],
              public_only=predictions_g_dl["public_only"],
              local_only=predictions_g_dl["local_only"],
              adapted=predictions_g_dl["adapted"],
              direct_classifier_score=class_score,
              direct_classifier_decision=class_decision,
              direct_classifier_threshold=class_threshold)
    write_json(cross / "fold_selections.json", {
        "local_only": local_selection, "adapted": adapted_selection,
        "direct_classifier": class_selection})
    write_json(cross / "metrics.json", metrics)
    write_json(cross / "paired_uncertainty.json", comparisons)
    source_paths = [Path(__file__), Path(__file__).with_name("yakimov_public_replication.py"),
                    Path(__file__).with_name("local_nail_central_roi_experiment.py"),
                    Path(__file__).with_name("local_nail_hb_e1.py"),
                    Path(__file__).with_name("local_color_features.py")]
    write_json(cross / "run_environment.json", {
        "timestamp_Asia_Manila": datetime.now(ZoneInfo("Asia/Manila")).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "python": sys.version, "platform": platform.platform(),
        "package_versions": {name: importlib.metadata.version(name)
                             for name in ("numpy", "scipy", "pandas", "scikit-learn", "scikit-image", "joblib")},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "locked_protocol_sha256": LOCKED_PROTOCOL_SHA256,
        "execution_source_sha256": {str(path.resolve()): sha256(path) for path in source_paths},
        "public_archive_sha256": hash_file(ROOT / "data/raw/public/yakimov_25867432/data.zip"),
        "canonical_local_metadata_sha256": local_audit["canonical_source_snapshot"]["sha256"],
        "cohort": "same E1 114 eligible nail subjects and five folds",
        "public_baseline_model_scope": "full 42-feature notebook reproduction separate from shared 21-feature transfer",
    })
    summary = {name: {"mae": None if values["regression"] is None else values["regression"]["mae_g_dl"],
                      "sensitivity": values["screening"]["sensitivity"],
                      "specificity": values["screening"]["specificity"],
                      "detected": values["screening"]["anemia_detected"],
                      "false_positives": values["screening"]["false_positives"]}
               for name, values in metrics.items()}
    print(json.dumps(summary, indent=2), flush=True)
    return {"status": "PASS", "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
