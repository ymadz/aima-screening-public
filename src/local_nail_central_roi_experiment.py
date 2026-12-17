"""Matched central-60% ROI ablation for the local fingernail Hb study.

All row-level inputs, predictions, folds and image-derived visualizations are
written only to a fresh Git-ignored directory under data/processed/.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score)

from . import local_annotation_manifest as annotation
from . import local_color_features as color
from .local_eyelid_readiness import recompute_labels, require_private_output, write_csv
from .local_eyelid_validation import (checked_file, load_manual_pair, sha256,
                                      source_snapshot, strict_csv)
from .local_nail_hb_e1 import (DEFAULT_OUTPUT as E1_OUTPUT, ROOT, dump, inner_partitions,
                              regressor, select_regressor, fit_checked)
from .local_nail_hb_evaluation import (SEED, anemia_metrics, clinical_cutoffs,
                                       paired_mae, uncertainty)
from .verify_local_nail_hb_e1 import verify as verify_e1

DEFAULT_OUTPUT = ROOT / "data/processed/local_nail_central_roi_2026-10-22_v1"
DEFAULT_AUTHORIZATION = Path(
    "/Users/madz/.codex/attachments/6ad8093c-5def-47bc-af49-12329d650f8a/Pasted text.txt")
DEFAULT_PROTOCOL_URL = "https://www.nature.com/articles/s41597-024-03895-9"
DEFAULT_CODE_URL = "https://github.com/biophotonics-msu/photo-haemoglobin"
MODELS = ("central_rectangle", "central_rectangle_intersect_mask")
VARIANTS = ("full_plate", *MODELS)


def central_rectangle(mask: np.ndarray, fraction: float = 0.6) -> np.ndarray:
    """Return exact centered bbox slice geometry used by Yakimov's cut_image.

    The crop uses Python int truncation on the 20% and 80% offsets of the
    inclusive mask bounding box, matching `img[int(.2*h):int(.8*h), ...]`.
    """
    value = np.asarray(mask)
    if value.ndim != 2 or value.dtype != np.uint8 or not np.isin(value, (0, 255)).all():
        raise ValueError("Expected a two-dimensional binary 0/255 nail mask")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Central ROI fraction must be in (0, 1]")
    yy, xx = np.where(value == 255)
    if not len(yy):
        raise ValueError("Cannot crop an empty nail mask")
    y0, y1 = int(yy.min()), int(yy.max()) + 1
    x0, x1 = int(xx.min()), int(xx.max()) + 1
    height, width = y1 - y0, x1 - x0
    margin = (1.0 - fraction) / 2.0
    cy0, cy1 = y0 + int(margin * height), y0 + int((1.0 - margin) * height)
    cx0, cx1 = x0 + int(margin * width), x0 + int((1.0 - margin) * width)
    if cy1 <= cy0 or cx1 <= cx0:
        raise ValueError("Central rectangle is empty after integer crop rounding")
    rectangle = np.zeros_like(value)
    rectangle[cy0:cy1, cx0:cx1] = 255
    return rectangle


def roi_masks(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Construct a geometric rectangle and its approved-mask intersection."""
    rectangle = central_rectangle(mask, 0.6)
    intersected = np.where((mask == 255) & (rectangle == 255), 255, 0).astype(np.uint8)
    if not intersected.any():
        raise ValueError("Central rectangle contains no approved nail pixels")
    return rectangle, intersected, {
        "full_mask_pixels": int(np.count_nonzero(mask)),
        "rectangle_pixels": int(np.count_nonzero(rectangle)),
        "intersection_pixels": int(np.count_nonzero(intersected)),
        "bbox_width": int(np.where(mask == 255)[1].max() - np.where(mask == 255)[1].min() + 1),
        "bbox_height": int(np.where(mask == 255)[0].max() - np.where(mask == 255)[0].min() + 1),
    }


def features_for_roi(rgb: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Extract unchanged robust18 features from the selected pixels only."""
    return color.color_features(rgb, selected)["robust"]


def classification_metrics(hb: np.ndarray, prediction: np.ndarray,
                           sex: np.ndarray) -> dict[str, Any]:
    cutoffs = clinical_cutoffs(sex)
    truth = hb < cutoffs
    pred = prediction < cutoffs
    scores = cutoffs - prediction
    counts = anemia_metrics(hb, prediction, sex)
    return {
        **counts,
        "precision": float(precision_score(truth, pred, zero_division=0)),
        "f1": float(f1_score(truth, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "pr_auc_average_precision": float(average_precision_score(truth, scores)),
        "threshold_policy": "predicted Hb < sex-specific existing cutoff; M=13, F=12 g/dL",
    }


def _class_sample_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([rng.choice(np.flatnonzero(labels == c),
                                      np.count_nonzero(labels == c), replace=True)
                           for c in (False, True)])


def extended_metrics(hb: np.ndarray, prediction: np.ndarray, sex: np.ndarray,
                     replicates: int = 2000) -> dict[str, Any]:
    """Report E1-compatible regression intervals plus screening metrics/CIs."""
    base = {**uncertainty(hb, prediction, sex, replicates=replicates),
            **classification_metrics(hb, prediction, sex)}
    cutoffs = clinical_cutoffs(sex)
    truth = hb < cutoffs
    scores = cutoffs - prediction
    names = ("precision", "f1", "balanced_accuracy", "pr_auc_average_precision")
    rng = np.random.default_rng(SEED + 101)
    draws = {name: [] for name in names}
    for _ in range(replicates):
        idx = _class_sample_indices(truth, rng)
        y, pred = truth[idx], prediction[idx]
        cutoff = cutoffs[idx]
        decision = pred < cutoff
        score = cutoff - pred
        vals = {
            "precision": precision_score(y, decision, zero_division=0),
            "f1": f1_score(y, decision, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, decision),
            "pr_auc_average_precision": average_precision_score(y, score),
        }
        for name in names:
            draws[name].append(float(vals[name]))
    base["screening_intervals_95"] = {
        name: np.quantile(values, [0.025, 0.975]).tolist() for name, values in draws.items()}
    base["screening_interval_method"] = (
        "2,000 stratified subject bootstrap replicates, fixed observed anemia prevalence; "
        "conditional on out-of-fold predictions")
    return base


def paired_screening_differences(hb: np.ndarray, first: np.ndarray,
                                 second: np.ndarray, sex: np.ndarray,
                                 replicates: int = 2000) -> dict[str, Any]:
    """Paired subject-bootstrap contrasts; negative loss differences favor first."""
    labels = hb < clinical_cutoffs(sex)
    cutoffs = clinical_cutoffs(sex)
    delta_mae = np.abs(first - hb) - np.abs(second - hb)
    rng = np.random.default_rng(SEED + 202)
    metrics = ("sensitivity", "specificity", "precision", "f1", "balanced_accuracy",
               "roc_auc", "pr_auc_average_precision")
    delta_draws = {name: [] for name in metrics}
    for _ in range(replicates):
        idx = _class_sample_indices(labels, rng)
        y = labels[idx]
        cut = cutoffs[idx]
        p1, p2 = first[idx], second[idx]
        d1, d2 = p1 < cut, p2 < cut
        s1, s2 = cut - p1, cut - p2
        values1 = {
            "sensitivity": np.mean(d1[y]) if y.any() else np.nan,
            "specificity": np.mean(~d1[~y]) if (~y).any() else np.nan,
            "precision": precision_score(y, d1, zero_division=0),
            "f1": f1_score(y, d1, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, d1),
            "roc_auc": anemia_metrics(hb[idx], p1, sex[idx])["auroc"],
            "pr_auc_average_precision": average_precision_score(y, s1),
        }
        values2 = {
            "sensitivity": np.mean(d2[y]) if y.any() else np.nan,
            "specificity": np.mean(~d2[~y]) if (~y).any() else np.nan,
            "precision": precision_score(y, d2, zero_division=0),
            "f1": f1_score(y, d2, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, d2),
            "roc_auc": anemia_metrics(hb[idx], p2, sex[idx])["auroc"],
            "pr_auc_average_precision": average_precision_score(y, s2),
        }
        for name in metrics:
            delta_draws[name].append(float(values1[name] - values2[name]))
    paired = paired_mae(hb, first, second, replicates=replicates)
    paired["screening_metric_differences_first_minus_second"] = {
        name: {"estimate": float(np.nanmean(values)),
               "interval_95": np.nanquantile(values, [0.025, 0.975]).tolist()}
        for name, values in delta_draws.items()}
    return paired


def low_hb_diagnostics(hb: np.ndarray, prediction: np.ndarray,
                      sex: np.ndarray) -> dict[str, Any]:
    residual = prediction - hb
    low = hb < 10
    anemia = hb < clinical_cutoffs(sex)
    slope, intercept = np.polyfit(hb, prediction, 1)
    return {
        "prediction_min_g_dl": float(prediction.min()),
        "prediction_max_g_dl": float(prediction.max()),
        "prediction_sd_g_dl": float(prediction.std(ddof=0)),
        "observed_hb_sd_g_dl": float(hb.std(ddof=0)),
        "prediction_to_hb_sd_ratio": float(prediction.std(ddof=0) / hb.std(ddof=0)),
        "oof_prediction_on_hb_slope": float(slope),
        "oof_prediction_on_hb_intercept": float(intercept),
        "anemia_n": int(anemia.sum()),
        "anemia_mae_g_dl": float(np.abs(residual[anemia]).mean()) if anemia.any() else None,
        "anemia_bias_g_dl": float(residual[anemia].mean()) if anemia.any() else None,
        "hb_below_10_n": int(low.sum()),
        "hb_below_10_mae_g_dl": float(np.abs(residual[low]).mean()) if low.any() else None,
        "hb_below_10_bias_g_dl": float(residual[low].mean()) if low.any() else None,
        "hb_below_8_n": int(np.count_nonzero(hb < 8)),
        "hb_below_8_bias_g_dl": float(residual[hb < 8].mean()) if np.any(hb < 8) else None,
    }


def current_cohort(e1_rows: list[dict[str, str]], e1_folds: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Recheck canonical eligibility and human approval without rediscovering images."""
    snapshot = source_snapshot(annotation.FROZEN, annotation.PROVENANCE)
    rows, metadata, source_hash, _ = annotation.verify_metadata()
    if source_hash != snapshot["sha256"]:
        raise ValueError("Canonical metadata changed after its pre-read snapshot")
    cohort_path = annotation.DEFAULT_COHORT / "who_label_config.json"
    label_config = json.loads(cohort_path.read_text())
    eligibility, labels = recompute_labels(rows, label_config, source_hash)
    eligible = {r["subject_id"]: r for r in eligibility}
    manifest = strict_csv(annotation.ANNOTATIONS / "manifests/annotation_manifest.csv")
    inventory = strict_csv(annotation.ANNOTATIONS / "manifests/image_ready_inventory.csv")
    register = strict_csv(annotation.REVIEW_REGISTER)
    expected = {(sid, modality) for sid, row in metadata.items()
                for modality in ("eyelid", "nail") if row[f"raw_{modality}_file"]}
    keys = {(r["subject_id"], r["modality"]) for r in manifest}
    if len(keys) != len(manifest) or keys != expected or len(manifest) != 275:
        raise ValueError("Current annotation inventory differs from the verified 275 image references")
    approved = annotation.validate_review_register(
        register, {(r["subject_id"], r["modality"]): r for r in inventory}, expected, source_hash)
    annotation.verify_review_package_hashes(register)
    if approved != expected:
        raise ValueError("Current hash-linked anatomical approvals are incomplete")
    by_subject = {r["subject_id"]: r for r in manifest if r["modality"] == "nail"}
    if len(e1_rows) != 114 or len(e1_folds) != 114:
        raise ValueError("Sealed E1 cohort or fold count differs from 114")
    fold_map = {r["subject_id"]: r["fold"] for r in e1_folds}
    if len(fold_map) != 114:
        raise ValueError("E1 fold map has duplicate subject IDs")
    current = []
    for old in e1_rows:
        sid = old["subject_id"]
        now = by_subject.get(sid)
        if now is None or sid not in eligible or sid not in labels:
            raise ValueError("A sealed E1 subject is no longer eligible or linked")
        for field, old_field in (("original_image_filename", "original_image_filename"),
                                 ("source_image_path", "source_image_path"),
                                 ("original_source_sha256", "original_source_sha256"),
                                 ("annotation_image_path", "annotation_image_path"),
                                 ("annotation_image_sha256", "annotation_image_sha256"),
                                 ("roi_path", "roi_path"), ("roi_sha256", "roi_sha256"),
                                 ("mask_path", "mask_path"), ("mask_sha256", "mask_sha256")):
            if now[field] != old[old_field]:
                raise ValueError("Current source, TIFF, Fiji ROI or approved mask differs from sealed E1")
        if (now["annotation_status"] != "approved" or now["reviewed_status"] != "approved"
                or now["metadata_source_sha256"] != source_hash
                or old["derived_anemia_label"] != str(labels[sid])
                or old["normalized_hb_g_per_dl"] != eligible[sid]["normalized_hb_g_per_dl"]
                or old["sex"] != metadata[sid]["sex"]
                or old["age"] != metadata[sid]["age"]
                or old["outer_fold"] != fold_map[sid]):
            raise ValueError("Current label, eligibility, approval or fold differs from sealed E1")
        for pf, hf in (("source_image_path", "original_source_sha256"),
                       ("annotation_image_path", "annotation_image_sha256"),
                       ("roi_path", "roi_sha256"), ("mask_path", "mask_sha256")):
            checked_file(ROOT, now[pf], now[hf])
        current.append({**now, **old})
    audit = {"canonical_source_snapshot": snapshot,
             "label_config_sha256": sha256(cohort_path),
             "annotation_manifest_sha256": sha256(annotation.ANNOTATIONS / "manifests/annotation_manifest.csv"),
             "image_inventory_sha256": sha256(annotation.ANNOTATIONS / "manifests/image_ready_inventory.csv"),
             "anatomical_review_register_sha256": sha256(annotation.REVIEW_REGISTER),
             "approved_references": len(approved), "eligible_subjects": len(current),
             "anemia": sum(int(r["derived_anemia_label"]) for r in e1_rows),
             "non_anemia": sum(1 - int(r["derived_anemia_label"]) for r in e1_rows),
             "matched_outer_folds": True}
    return current, audit


def extract_features(data: list[dict[str, str]], e1_features: np.ndarray,
                     output: Path) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    matrices = {name: [] for name in VARIANTS}
    geometry, rendering = [], []
    for i, row in enumerate(data):
        _, managed, full_mask, render = color.render_pair(ROOT, row)
        full = features_for_roi(managed, full_mask)
        np.testing.assert_allclose(full, e1_features[i], rtol=0, atol=0,
                                   err_msg="Recomputed full-mask features differ from sealed E1")
        rectangle, intersected, dimensions = roi_masks(full_mask)
        rectangle_features = features_for_roi(managed, rectangle)
        intersection_features = features_for_roi(managed, intersected)
        matrices["full_plate"].append(full)
        matrices["central_rectangle"].append(rectangle_features)
        matrices["central_rectangle_intersect_mask"].append(intersection_features)
        geometry.append({"subject_id": row["subject_id"], "outer_fold": int(row["outer_fold"]), **dimensions,
                         "rectangle_fraction_of_bbox": 0.6,
                         "intersection_fraction_of_full_mask": dimensions["intersection_pixels"] / dimensions["full_mask_pixels"]})
        rendering.append({"subject_id": row["subject_id"], **render})
        if (i + 1) % 20 == 0:
            print(f"Extracted and parity-checked {i + 1}/114 participants", flush=True)
    packed = {k: np.asarray(v, dtype=np.float64) for k, v in matrices.items()}
    for value in packed.values():
        if value.shape != (114, 18) or not np.isfinite(value).all():
            raise ValueError("ROI feature matrix is empty, nonfinite or incorrectly shaped")
    write_csv(output / "roi_geometry.csv", geometry, list(geometry[0]))
    dump(output / "rendering_audit.json", rendering)
    np.savez_compressed(output / "features_by_roi.npz", subjects=np.array([r["subject_id"] for r in data]),
                        feature_names=np.array(color.ROBUST_NAMES), **packed)
    return packed, geometry, {"matrix_shape": [114, 18], "feature_names": list(color.ROBUST_NAMES),
        "full_plate_exactly_matches_sealed_e1": True,
        "central_crop_definition": "inclusive approved-mask bbox; Python int(.2*dimension):int(.8*dimension) row/column slices, as published cut_image",
        "central_rectangle_pixel_policy": "all decoded pixels inside selected rectangle; pixels outside the rectangle are excluded; no anatomical mask intersection",
        "intersection_pixel_policy": "central rectangle AND approved binary full-nail mask; only reviewed anatomical pixels selected",
        "color_preprocessing": "unchanged E1 native ICC-managed sRGB and robust18 extractor",
        "learned_preprocessing": "none during feature extraction; StandardScaler is fitted within each inner/outer training split"}


def make_gallery(data: list[dict[str, str]], geometry: list[dict[str, Any]], output: Path) -> list[int]:
    """Outcome-blind bbox-area quantile gallery; no patient IDs are displayed."""
    ordered = sorted(range(len(data)), key=lambda i: (
        int(geometry[i]["bbox_width"]) * int(geometry[i]["bbox_height"]), i))
    indices = sorted({ordered[round(q * (len(ordered) - 1))] for q in np.linspace(0, 1, 9)})
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    for panel, (ax, idx) in enumerate(zip(axes.ravel(), indices), 1):
        row = data[idx]
        image, mask = load_manual_pair(ROOT / row["annotation_image_path"], ROOT / row["mask_path"])
        rect, intersection, _ = roi_masks(mask)
        yy, xx = np.where(mask == 255)
        y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
        ax.imshow(image[y0:y1, x0:x1])
        crop = rect[y0:y1, x0:x1] == 255
        local_mask = mask[y0:y1, x0:x1] == 255
        ax.contour(crop.astype(float), levels=[0.5], colors=["#ff9f1c"], linewidths=1.5)
        ax.contour(local_mask.astype(float), levels=[0.5], colors=["#00d4ff"], linewidths=1.0)
        overlay = np.zeros((*crop.shape, 4), dtype=float)
        overlay[crop & local_mask] = (0.15, 0.9, 0.25, 0.4)
        ax.imshow(overlay)
        ax.set_title(f"Sample {panel}", fontsize=10)
        ax.axis("off")
    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], color="#ff9f1c", lw=1.8, label="Central bounding-box rectangle"),
        Line2D([0], [0], color="#00d4ff", lw=1.5, label="Approved full-mask boundary"),
        Line2D([0], [0], color="#26e640", lw=5, alpha=0.6, label="Rectangle ∩ approved mask"),
    ]
    fig.suptitle("Central 60% nail ROI: outcome-blind bbox-area samples", fontsize=14)
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    path = output / "central_roi_gallery.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return indices


def fit_nested_variant(name: str, features: np.ndarray, hb: np.ndarray,
                       labels: np.ndarray, subjects: np.ndarray, folds: np.ndarray,
                       output: Path) -> tuple[np.ndarray, dict[str, Any]]:
    predictions = np.full(len(hb), np.nan)
    per_fold = {}
    for fold in range(1, 6):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(subjects[train]) & set(subjects[test]):
            raise ValueError("Outer split contains a repeated subject")
        inner = inner_partitions(subjects[train], labels[train])
        params, search = select_regressor("ridge", features[train], hb[train], subjects[train], inner)
        model = fit_checked(regressor("ridge", params), features[train], hb[train])
        predictions[test] = model.predict(features[test])
        fold_dir = output / name / f"fold_{fold}"
        fold_dir.mkdir(parents=True, mode=0o700)
        joblib.dump(model, fold_dir / "ridge.joblib", compress=3)
        per_fold[str(fold)] = {
            "selected_params": params,
            "selected_candidate_inner_pooled_mae_g_dl": next(r["pooled_inner_mae_g_dl"] for r in search if r["params"] == params),
            "search": search,
            "training_subjects": subjects[train].tolist(),
            "evaluation_subjects": subjects[test].tolist(),
            "training_scaler_mean": model.named_steps["scale"].mean_.tolist(),
            "training_scaler_variance": model.named_steps["scale"].var_.tolist(),
            "training_scaler_sample_count": int(model.named_steps["scale"].n_samples_seen_),
        }
        dump(fold_dir / "selection.json", per_fold[str(fold)])
        print(f"{name} fold {fold}/5 complete; selected Ridge alpha={params['alpha']}", flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete outer predictions")
    return predictions, per_fold


def summarize_predictions(hb: np.ndarray, predictions: dict[str, np.ndarray],
                          sex: np.ndarray) -> dict[str, Any]:
    result = {}
    for name, pred in predictions.items():
        result[name] = {"regression": uncertainty(hb, pred, sex),
                        "screening": extended_metrics(hb, pred, sex),
                        "low_hb_diagnostics": low_hb_diagnostics(hb, pred, sex)}
        result[name]["regression"].update({
            "mae_g_dl": float(np.mean(np.abs(pred - hb))),
            "rmse_g_dl": float(np.sqrt(np.mean((pred - hb) ** 2))),
            "bias_prediction_minus_lab_g_dl": float(np.mean(pred - hb)),
            "r2": float(1 - np.sum((pred - hb) ** 2) / np.sum((hb - hb.mean()) ** 2)),
        })
    comparisons = {}
    for name in MODELS:
        comparisons[f"{name}_minus_full_plate"] = paired_screening_differences(
            hb, predictions[name], predictions["full_plate"], sex)
    result["paired_comparisons"] = comparisons
    return result


def write_predictions(output: Path, subjects: np.ndarray, folds: np.ndarray,
                      hb: np.ndarray, sex: np.ndarray, labels: np.ndarray,
                      predictions: dict[str, np.ndarray]) -> None:
    records = []
    cutoff = clinical_cutoffs(sex)
    for i, sid in enumerate(subjects):
        rec: dict[str, Any] = {"subject_id": sid, "outer_fold": int(folds[i]),
                                "lab_hb_g_dl": float(hb[i]), "sex_for_cutoff_only": sex[i],
                                "observed_anemia": int(labels[i])}
        for name, values in predictions.items():
            pred = float(values[i])
            rec[f"{name}_prediction_g_dl"] = pred
            rec[f"{name}_predicted_anemia"] = int(pred < cutoff[i])
            rec[f"{name}_signed_error_g_dl"] = pred - float(hb[i])
        rec["newly_detected_vs_full"] = {
            name: bool(labels[i] == 1 and predictions["full_plate"][i] >= cutoff[i]
                       and predictions[name][i] < cutoff[i]) for name in predictions if name != "full_plate"}
        records.append(rec)
    write_csv(output / "private_oof_predictions.csv", records, list(records[0]))
    np.savez_compressed(output / "oof_predictions.npz", subjects=subjects, folds=folds,
                        hb_g_dl=hb, labels=labels, sex=sex, **predictions)


def report_text(metrics: dict[str, Any], selections: dict[str, Any], gallery: list[int],
                cohort_audit: dict[str, Any], elapsed: float) -> str:
    lines = ["# NHB central 60% ROI comparison", "",
             "This matched internal five-fold subject CV compares E1's approved full-nail mask with the published geometric central 60% crop and an AIMA-specific intersection of that crop with the approved mask. No new manual annotation, public dataset, or threshold search was used.", "",
             "## Cohort and method", "",
             f"- N={cohort_audit['eligible_subjects']}: {cohort_audit['anemia']} anemia and {cohort_audit['non_anemia']} non-anemia; same sealed E1 subjects and outer folds.",
             "- Each central variant uses the same E1 robust18 features, ICC-managed color rendering, StandardScaler→Ridge, four-alpha E1 grid, three inner subject-group folds, pooled inner MAE selection, and five saved outer maps.",
             "- Full-plate predictions are the sealed E1 Ridge OOF predictions; recomputed full-mask features were required to match E1 exactly.",
             "- E1–E4 all used the full approved nail mask. The prior E1 design recorded only a geometry audit for mild erosion (no extracted features or model comparison); no earlier central-60% prediction ablation was found.",
             "- Yakimov's code applies int(0.2×height):int(0.8×height) and the same width slice to each nail bounding-box crop, then calculates RGB percentiles. The paper's bounding-box crop and central rectangle can retain background pixels inside that rectangle. B follows that published geometry. C intersects the same rectangle with AIMA's approved binary mask and is an AIMA-specific deviation.",
             "- The paper's published 42 features are RGB percentiles normalized by a white-reference patch. AIMA instead retains its established 18 robust LAB/RGB-ratio features and has no matching standardized white patch. This is a central-ROI geometry replication, not a full reproduction of the published model or feature pipeline.",
             "- The geometric rectangle does not identify the anatomical nail bed. No mask, ROI, original image, label, or fold was modified.",
             "", "## Results", "",
             "| ROI | MAE (95% conditional CI) | RMSE | R² | Bias | Sensitivity | TP / 19 | Specificity | Precision | F1 | Balanced accuracy | AUROC | PR-AUC / AP |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in VARIANTS:
        m, s = metrics[name]["regression"], metrics[name]["screening"]
        lo, hi = m["intervals_95"]["mae_g_dl"]
        tp = s["confusion_matrix_labels_0_1"][1][1]
        lines.append(f"| {name} | {m['mae_g_dl']:.4f} ({lo:.4f}–{hi:.4f}) | {m['rmse_g_dl']:.4f} | {m['r2']:.4f} | {m['bias_prediction_minus_lab_g_dl']:+.4f} | {s['sensitivity']:.3f} | {tp}/19 | {s['specificity']:.3f} | {s['precision']:.3f} | {s['f1']:.3f} | {s['balanced_accuracy']:.3f} | {s['auroc']:.3f} | {s['pr_auc_average_precision']:.3f} |")
    lines.extend(["", "Confusion matrices use `[[TN, FP], [FN, TP]]`. Sensitivity/specificity include Wilson 95% intervals in `metrics.json`; screening metrics also include conditional, class-stratified subject-bootstrap intervals. Regression confidence intervals condition on fixed out-of-fold predictions and do not include model refitting or experiment-selection uncertainty.", "",
                  "| ROI versus full plate | Paired MAE difference (95% CI) | Change in sensitivity (95% CI) | Change in balanced accuracy (95% CI) | Subjects with lower absolute error |",
                  "|---|---:|---:|---:|---:|"])
    for name in MODELS:
        pair = metrics["paired_comparisons"][f"{name}_minus_full_plate"]
        lo, hi = pair["interval_95"]
        sens = pair["screening_metric_differences_first_minus_second"]["sensitivity"]
        ba = pair["screening_metric_differences_first_minus_second"]["balanced_accuracy"]
        lines.append(f"| {name} | {pair['mae_first_minus_second_g_dl']:+.4f} ({lo:+.4f}–{hi:+.4f}) | {sens['estimate']:+.3f} ({sens['interval_95'][0]:+.3f}–{sens['interval_95'][1]:+.3f}) | {ba['estimate']:+.3f} ({ba['interval_95'][0]:+.3f}–{ba['interval_95'][1]:+.3f}) | {pair['first_lower_absolute_error_subjects']}/114 |")
    lines.extend(["", "## Low-Hb behavior and interpretation", "",
                  "The full diagnostics in `metrics.json` report prediction range, prediction/Hb SD ratio, prediction-on-Hb slope, anemia-subset bias/MAE, and Hb<10 / Hb<8 errors. `private_oof_predictions.csv` records which anemia cases each crop newly detects or misses, without changing the fixed sex-specific cutoffs. No alternate screening threshold was selected.", "",
                  "No claim of improved clinical performance follows from this small, internally cross-validated cohort. Paired intervals and the small positive class matter more than the single lowest point estimate. A central crop that improves prediction does not establish that it captures nail-bed anatomy.", "",
                  "## Visual QC and reproducibility", "",
                  "`central_roi_gallery.png` shows nine outcome-blind cases selected at quantiles of bounding-box area (orange=central rectangle, cyan=approved full-mask boundary, green=rectangle/mask intersection). `features_by_roi.npz`, `roi_geometry.csv`, `rendering_audit.json`, outer fold models, inner search traces, OOF predictions and checksums are in the private ignored bundle.",
                  f"Run time: {elapsed:.1f} seconds. No public data were downloaded or trained on. No commit was created.", "",
                  "The source implementation follows the published `cut_image` geometry in the [Yakimov Usage Notes notebook](https://github.com/biophotonics-msu/photo-haemoglobin/blob/main/Usage%20Notes.ipynb); AIMA's masked intersection and robust18 feature pipeline are documented deviations.", ""])
    return "\n".join(lines)


def run(output: Path = DEFAULT_OUTPUT, authorization: Path = DEFAULT_AUTHORIZATION) -> dict[str, Any]:
    started = time.monotonic()
    output = require_private_output(output)
    if not authorization.is_file():
        raise ValueError("The user-provided experiment request is unavailable")
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    try:
        # Replay E1 before consuming its cohort, features, predictions, or folds.
        e1_verification = verify_e1(E1_OUTPUT)
        if e1_verification["status"] != "PASS":
            raise ValueError("Sealed E1 reproduction failed")
        with np.load(E1_OUTPUT / "features.npz", allow_pickle=False) as cache:
            e1_features = cache["features"].copy()
            subjects, hb, labels, folds, sex = [cache[k].copy() for k in
                ("subjects", "hb_g_dl", "labels", "folds", "sex")]
        with np.load(E1_OUTPUT / "predictions.npz", allow_pickle=False) as cache:
            if not np.array_equal(cache["subjects"], subjects):
                raise ValueError("E1 prediction order differs from its feature order")
            full_predictions = cache["ridge"].copy()
        e1_rows = strict_csv(E1_OUTPUT / "eligible_subject_inputs.csv")
        e1_folds = strict_csv(E1_OUTPUT / "outer_subject_folds.csv")
        data, cohort_audit = current_cohort(e1_rows, e1_folds)
        np.testing.assert_array_equal([r["subject_id"] for r in data], subjects)
        np.testing.assert_allclose([float(r["normalized_hb_g_per_dl"]) for r in data], hb, rtol=0, atol=0)
        np.testing.assert_array_equal([int(r["derived_anemia_label"]) for r in data], labels)
        np.testing.assert_array_equal([r["sex"] for r in data], sex)
        np.testing.assert_array_equal([int(r["outer_fold"]) for r in data], folds)
        if (len(subjects) != 114 or Counter(labels.tolist()) != Counter({0: 95, 1: 19})
                or np.any(~np.isin(folds, [1, 2, 3, 4, 5]))):
            raise ValueError("Cohort/fold/class support differs from E1")
        protected = {str(p.resolve()): sha256(p) for p in (ROOT / "data/processed").rglob("*")
                     if p.is_file() and not p.is_relative_to(output)}
        code_paths = [Path(__file__), Path(__file__).with_name("local_nail_hb_e1.py"),
                      Path(__file__).with_name("local_nail_hb_evaluation.py"),
                      Path(__file__).with_name("verify_local_nail_hb_e1.py"),
                      Path(__file__).with_name("local_color_features.py"),
                      Path(__file__).with_name("local_annotation_manifest.py"),
                      Path(__file__).with_name("local_eyelid_validation.py"),
                      Path(__file__).with_name("local_eyelid_readiness.py")]
        code_hashes = {str(p.resolve()): sha256(p) for p in code_paths}
        np.savez_compressed(output / "e1_reference.npz", subjects=subjects, hb_g_dl=hb,
                            labels=labels, folds=folds, sex=sex, ridge_oof=full_predictions,
                            full_plate_features=e1_features)
        dump(output / "request_and_protocol.json", {
            "authorization_path": str(authorization.resolve()),
            "authorization_sha256": sha256(authorization),
            "request_text": authorization.read_text(encoding="utf-8"),
            "published_paper_url": DEFAULT_PROTOCOL_URL,
            "published_code_url": DEFAULT_CODE_URL,
            "published_code_verified": {
                "repository": "biophotonics-msu/photo-haemoglobin",
                "file": "Usage Notes.ipynb",
                "cut_image_code": "img[int(low*h):int(high*h), int(low*w):int(high*w), :]",
                "defaults": {"low": 0.2, "high": 0.8},
                "subsequent_features": "RGB percentiles of central crop; normalized to white-background reference in paper pipeline",
                "AIMA_deviations": ["existing robust18 feature definitions", "ICC-managed local color pipeline", "no standardized white-reference patch used", "variant C intersects central rectangle with approved full-nail mask"],
            }})
        dump(output / "cohort_audit.json", cohort_audit)
        dump(output / "sealed_e1_verification.json", e1_verification)
        dump(output / "run_environment.json", {
            "python": sys.version, "platform": platform.platform(),
            "packages": {n: importlib.metadata.version(n) for n in
                         ("numpy", "scikit-learn", "scipy", "joblib", "pillow", "tifffile", "matplotlib", "opencv-python")},
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "timestamp_Asia_Manila": datetime.now(ZoneInfo("Asia/Manila")).isoformat(),
            "seed": SEED, "execution": "serial CPU", "protected_processed_file_count": len(protected),
            "code_sha256": code_hashes,
        })
        packed, geometry, feature_audit = extract_features(data, e1_features, output)
        gallery_indices = make_gallery(data, geometry, output)
        predictions = {"full_plate": full_predictions}
        selections = {}
        for name in MODELS:
            predictions[name], selections[name] = fit_nested_variant(
                name, packed[name], hb, labels, subjects, folds, output)
        metrics = summarize_predictions(hb, predictions, sex)
        dump(output / "metrics.json", metrics)
        dump(output / "feature_validation.json", feature_audit)
        dump(output / "fold_selections.json", selections)
        write_predictions(output, subjects, folds, hb, sex, labels, predictions)
        verification = {"status": "PASS", "subject_count": len(subjects),
            "anemia_subjects": int(labels.sum()), "outer_folds": 5, "inner_folds_per_outer": 3,
            "e1_baseline_predictions_reused_without_refitting": True,
            "full_plate_features_match_e1_exactly": True,
            "same_subjects_and_folds_for_all_rois": True,
            "all_scalers_training_only": True,
            "new_models": 10, "per_roi_finite_oof_predictions": {k: bool(np.isfinite(v).all()) for k, v in predictions.items()},
            "roi_pixel_counts_positive": all(r["rectangle_pixels"] > 0 and r["intersection_pixels"] > 0 for r in geometry),
            "gallery_data_indices_outcome_blind_bbox_area_quantiles": gallery_indices,
            "protected_processed_artifacts_unchanged": len(protected),
            "execution_source_files_unchanged": len(code_hashes),
            "no_public_data_used": True, "no_annotation_or_original_changed": True,
            "no_threshold_tuning": True, "no_full_cohort_model": True,
            "elapsed_seconds": round(time.monotonic() - started, 3)}
        dump(output / "verification.json", verification)
        (output / "report.md").write_text(report_text(metrics, selections, gallery_indices,
                                                      cohort_audit, verification["elapsed_seconds"]))
        for path in output.rglob("*"):
            if path.is_dir():
                path.chmod(0o700)
            elif path.is_file():
                path.chmod(0o600)
        protected_count = 0
        for path_text, digest in protected.items():
            path = Path(path_text)
            if not path.is_file() or sha256(path) != digest:
                raise ValueError("A previous processed result changed during the central ROI run")
            protected_count += 1
        for path_text, digest in code_hashes.items():
            path = Path(path_text)
            if sha256(path) != digest:
                raise ValueError("An execution source changed during the run")
        checksums = {str(p.relative_to(output)): sha256(p) for p in output.rglob("*")
                     if p.is_file() and p.name != "checksum_manifest.json"}
        dump(output / "checksum_manifest.json", checksums)
        print(json.dumps({"status": "COMPLETE", "output": str(output),
                          "verification": verification,
                          "pooled": {k: {"mae_g_dl": metrics[k]["regression"]["mae_g_dl"],
                                        "sensitivity": metrics[k]["screening"]["sensitivity"],
                                        "specificity": metrics[k]["screening"]["specificity"],
                                        "auroc": metrics[k]["screening"]["auroc"]} for k in VARIANTS}},
                         indent=2), flush=True)
        return metrics
    except Exception as error:
        (output / "BLOCKED.json").write_text(json.dumps({"status": "BLOCKED",
            "error_type": type(error).__name__, "reason": str(error),
            "historical_artifacts_preserved": True}, indent=2) + "\n")
        (output / "BLOCKED.json").chmod(0o600)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    args = parser.parse_args()
    run(args.output, args.authorization)


if __name__ == "__main__":
    main()
