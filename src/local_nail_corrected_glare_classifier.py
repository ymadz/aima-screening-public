"""Matched exploratory direct anemia classification with corrected nail ROIs.

Arm C excludes automatically generated, unapproved glare candidates. It is a
candidate-exclusion sensitivity analysis, not validated glare removal.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_curve, roc_curve

from . import local_color_features as color
from .central_nail_roi_review import sha256
from .local_eyelid_validation import strict_csv
from .local_nail_central_roi_experiment import E1_OUTPUT, central_rectangle, current_cohort
from .local_nail_hb_evaluation import clinical_cutoffs
from .local_nail_hb_e1 import ROOT
from .local_nail_patch_direct_classifier import complete_metrics, patch_features
from .nail_glare_candidates import (DEFAULT_OUTPUT as GLARE_OUTPUT, audit_central,
                                    load_manifest, verify as verify_glare)
from .verify_yakimov_nail_transfer import verify as verify_baseline
from .yakimov_nail_transfer import (BOOTSTRAPS, CLASSIFIER_C, MIN_INNER_SPECIFICITY,
                                    SEED, fit_local_classifier)
from .yakimov_public_replication import (OUTPUT as BASELINE_OUTPUT, hash_file,
                                          write_json, write_npz)

OUTPUT = ROOT / "data/processed/local_nail_corrected_glare_direct_2026-10-24_v2"
ARMS = ("original_rectangle", "corrected_roi", "corrected_candidate_exclusion")
METRIC_KEYS = ("sensitivity", "specificity", "auroc", "average_precision",
               "balanced_accuracy", "precision", "f1_score")
MIN_RETAINED_PIXELS = 500
MIN_RETAINED_FRACTION = 0.80


def lab_medians(managed: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Quantized CIELAB diagnostic only; never a classifier input."""
    encoded = cv2.cvtColor(np.ascontiguousarray(managed), cv2.COLOR_RGB2LAB)
    medians = np.median(encoded[selected].astype(np.float64), axis=0)
    medians[0] *= 100 / 255
    medians[1:] -= 128
    return medians


def extract_features(rows: list[dict[str, str]], source_items: dict[str, dict],
                     historical_x: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict]]:
    """Verify original-feature parity and change only the pixel selection."""
    features: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}
    lab: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS[1:]}
    records = []
    for index, row in enumerate(rows):
        subject = row["subject_id"]
        item = source_items[subject]
        if (item["annotation_image_sha256"] != row["annotation_image_sha256"]
                or item["source_image_sha256"] != row["original_source_sha256"]
                or item["full_nail_mask_sha256"] != row["mask_sha256"]
                or item["original_image_filename"] != row["original_image_filename"]):
            raise ValueError(f"Corrected ROI/source cohort linkage differs: {subject}")
        _, managed, approved, rendering = color.render_pair(ROOT, row)
        with Image.open(item["central_mask_path"]) as image:
            corrected = np.asarray(image, dtype=np.uint8)
        with Image.open(GLARE_OUTPUT / item["candidate_mask_path"]) as image:
            glare = np.asarray(image, dtype=np.uint8)
        if (corrected.shape != approved.shape or glare.shape != approved.shape
                or not np.isin(corrected, (0, 255)).all()
                or not np.isin(glare, (0, 255)).all()
                or np.any((corrected == 255) & (approved == 0))
                or np.any((glare == 255) & (corrected == 0))):
            raise ValueError(f"Corrected/glare mask geometry invalid: {subject}")
        original = central_rectangle(approved)
        yy, xx = np.nonzero(original)
        box = managed[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        raw_original = np.concatenate([np.percentile(box[:, :, channel].ravel(),
                                                      (5, 15, 25, 50, 75, 85, 95))
                                       for channel in range(3)]).astype(np.float64)
        if not np.array_equal(raw_original, historical_x[index]):
            raise ValueError(f"Historical rectangle feature does not reproduce: {subject}")
        retained = (corrected == 255) & (glare == 0)
        roi_pixels, retained_pixels = int(np.count_nonzero(corrected)), int(np.count_nonzero(retained))
        removed = roi_pixels - retained_pixels
        retained_fraction = retained_pixels / roi_pixels
        if retained_pixels < MIN_RETAINED_PIXELS or retained_fraction < MIN_RETAINED_FRACTION:
            raise ValueError(f"Insufficient remaining corrected ROI pixels: {subject}")
        features[ARMS[0]].append(raw_original)
        features[ARMS[1]].append(patch_features(managed, corrected))
        features[ARMS[2]].append(patch_features(managed, retained.astype(np.uint8) * 255))
        lab[ARMS[1]].append(lab_medians(managed, corrected == 255))
        lab[ARMS[2]].append(lab_medians(managed, retained))
        records.append({"subject_id": subject, "original_image_filename": item["original_image_filename"],
                        "corrected_roi_pixels": roi_pixels, "candidate_pixels": removed,
                        "candidate_fraction": removed / roi_pixels,
                        "retained_pixels": retained_pixels, "retained_fraction": retained_fraction,
                        "glare_status": "generated_unreviewed_candidate",
                        "central_review_status": item["central_review_status"],
                        "central_revision_sha256": item["central_revision_sha256"],
                        "central_mask_sha256": item["central_mask_sha256"],
                        "candidate_mask_sha256": item["candidate_mask_sha256"],
                        "rendering": rendering})
        if (index + 1) % 20 == 0:
            print(f"checked features {index + 1}/{len(rows)}", flush=True)
    matrices = {key: np.asarray(value, dtype=np.float64) for key, value in features.items()}
    medians = {key: np.asarray(value, dtype=np.float64) for key, value in lab.items()}
    if any(value.shape != (len(rows), 21) or not np.isfinite(value).all()
           for value in matrices.values()):
        raise ValueError("Feature matrix invalid")
    return matrices, medians, records


def paired_interval(labels: np.ndarray, first_prob: np.ndarray, first_dec: np.ndarray,
                    second_prob: np.ndarray, second_dec: np.ndarray) -> dict[str, Any]:
    """Class-stratified subject bootstrap of fixed paired outer-OOF results."""
    first, second = (complete_metrics(labels, first_prob, first_dec),
                     complete_metrics(labels, second_prob, second_dec))
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(labels == value) for value in (0, 1)]
    draws = {key: [] for key in METRIC_KEYS}
    for _ in range(BOOTSTRAPS):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        a = complete_metrics(labels[indices], first_prob[indices], first_dec[indices])
        b = complete_metrics(labels[indices], second_prob[indices], second_dec[indices])
        for key in METRIC_KEYS:
            draws[key].append(a[key] - b[key])
    return {"method": "2000 class-stratified subject bootstrap draws of fixed paired outer-OOF predictions",
            "limitation": "Conditional on the reused cohort, chosen methods and folds; no model refits or independent test",
            "first_minus_second": {key: {"point": float(first[key] - second[key]),
                                         "conditional_95_interval": np.quantile(draws[key], [0.025, 0.975]).tolist()}
                                   for key in METRIC_KEYS}}


def error_categories(subjects: np.ndarray, labels: np.ndarray,
                     first: np.ndarray, second: np.ndarray) -> dict[str, list[str]]:
    return {
        "anemia_detected_by_both": subjects[(labels == 1) & (first == 1) & (second == 1)].tolist(),
        "anemia_newly_detected_by_first": subjects[(labels == 1) & (first == 1) & (second == 0)].tolist(),
        "anemia_previously_detected_now_missed": subjects[(labels == 1) & (first == 0) & (second == 1)].tolist(),
        "false_positives_in_both": subjects[(labels == 0) & (first == 1) & (second == 1)].tolist(),
        "new_false_positives_in_first": subjects[(labels == 0) & (first == 1) & (second == 0)].tolist(),
        "resolved_false_positives_in_first": subjects[(labels == 0) & (first == 0) & (second == 1)].tolist(),
    }


def comparison_figure(path: Path, labels: np.ndarray, scores: dict[str, np.ndarray],
                      metrics: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    names = {ARMS[0]: "Original rectangle", ARMS[1]: "Corrected ROI",
             ARMS[2]: "Corrected + candidate exclusion"}
    colors = {ARMS[0]: "#275b92", ARMS[1]: "#14815e", ARMS[2]: "#ac3776"}
    for arm in ARMS:
        fpr, tpr, _ = roc_curve(labels, scores[arm])
        precision, recall, _ = precision_recall_curve(labels, scores[arm])
        axes[0].plot(fpr, tpr, color=colors[arm], label=f"{names[arm]} ({metrics[arm]['auroc']:.3f})")
        axes[1].plot(recall, precision, color=colors[arm], label=f"{names[arm]} ({metrics[arm]['average_precision']:.3f})")
        matrix = np.asarray(metrics[arm]["confusion_matrix_labels_0_1"])
        axes[2].bar(np.arange(4) + (ARMS.index(arm) - 1) * 0.25,
                    [matrix[1, 1], matrix[1, 0], matrix[0, 1], matrix[0, 0]],
                    0.25, color=colors[arm], label=names[arm])
    axes[0].plot([0, 1], [0, 1], ":", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="Outer OOF ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Outer OOF precision–recall")
    axes[2].set_xticks(range(4), ["TP", "FN", "FP", "TN"])
    axes[2].set(title="Held-out decisions", ylabel="Subjects")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("AIMA direct binary anemia classification: matched 113 subjects, 18 anemia; candidate exclusion unapproved")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    path.chmod(0o600)


def run(output: Path = OUTPUT) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite experiment output: {output}")
    baseline_check = verify_baseline(BASELINE_OUTPUT)
    if baseline_check["status"] != "PASS":
        raise ValueError("Historical classifier replay failed")
    central_rows, central_audit = audit_central()
    glare_check = verify_glare(GLARE_OUTPUT)
    if len(central_rows) != 113 or glare_check["candidates_verified"] != 113:
        raise ValueError("Expected 113 completed central ROI/candidate pairs")
    glare_manifest = load_manifest(GLARE_OUTPUT)
    by_subject = {item["subject_id"]: item for item in glare_manifest["items"]}
    if set(by_subject) != {row["subject_id"] for row in central_rows}:
        raise ValueError("Glare proposals and completed corrected ROIs differ")
    if any((GLARE_OUTPUT / reviewer / "revisions").exists() for reviewer in ("reviewer_a", "reviewer_b")):
        raise ValueError("Unexpected glare-review revisions; candidate-only analysis status unclear")
    base_folder = BASELINE_OUTPUT / "cross_dataset"
    with np.load(base_folder / "local_predictions.npz", allow_pickle=False) as source:
        baseline = {key: source[key].copy() for key in source.files}
    with np.load(base_folder / "local_shared_features.npz", allow_pickle=False) as source:
        saved_x = source["shared21"].copy()
        if not np.array_equal(source["subjects"], baseline["subjects"]):
            raise ValueError("Historical feature and prediction subject order differs")
    all_subjects = baseline["subjects"]
    keep = np.array([subject in by_subject for subject in all_subjects], dtype=bool)
    missing = set(all_subjects[~keep].tolist())
    audited_missing = {item["subject_id"] for item in central_audit["not_completed"]}
    if keep.sum() != 113 or len(missing) != 1 or missing != audited_missing:
        raise ValueError("Unreviewed central ROI set changed; re-evaluate matched design")
    subjects, folds = all_subjects[keep], baseline["folds"][keep].astype(int)
    labels, hb, sex = baseline["labels"][keep].astype(int), baseline["hb_g_dl"][keep], baseline["sex"][keep]
    if (len(set(subjects.tolist())) != 113 or labels.sum() != 18
            or (labels == 0).sum() != 95 or set(folds.tolist()) != {1, 2, 3, 4, 5}
            or not np.array_equal(labels, (hb < clinical_cutoffs(sex)).astype(int))):
        raise ValueError("Matched subjects, labels or frozen folds differ")
    e1_rows = strict_csv(E1_OUTPUT / "eligible_subject_inputs.csv")
    e1_folds = strict_csv(E1_OUTPUT / "outer_subject_folds.csv")
    current, cohort_audit = current_cohort(e1_rows, e1_folds)
    if [row["subject_id"] for row in current] != all_subjects.tolist():
        raise ValueError("Current canonical cohort differs from historical classifier")
    row_map = {row["subject_id"]: row for row in current}
    matched_rows = [row_map[subject] for subject in subjects]
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    write_json(output / "experiment_config.json", {
        "prediction_target": "direct binary anemia; 1=anemia, 0=non-anemia; sex-specific Hb cutoffs",
        "matched_cohort": {"subjects": 113, "anemia": 18, "non_anemia": 95,
                           "excluded_subject_reason": "one anemia subject lacks a completed central ROI review"},
        "arms": {ARMS[0]: "original central 60% full-nail bounding rectangle, including possible off-nail pixels",
                 ARMS[1]: "human-reviewed central ROI pixels",
                 ARMS[2]: "same reviewed ROI after unapproved automatic glare-candidate pixels are excluded"},
        "historical_reference": "114-subject original rectangle result is context, not the matched refit",
        "color": "unchanged local_color_features.render_pair managed uint8 sRGB",
        "model_features": "channel-major raw RGB percentiles 5,15,25,50,75,85,95; NumPy default linear method",
        "lab_diagnostic": "OpenCV RGB2LAB uint8 medians L*,a*,b* for ROI comparison only; never model inputs",
        "classifier": "unchanged RobustScaler -> LogisticRegression(class_weight=balanced, solver=liblinear, max_iter=5000)",
        "C_grid": list(CLASSIFIER_C), "selection": "three inner subject-group folds; C minimizes pooled inner-OOF log loss",
        "threshold": "max inner-OOF sensitivity subject to specificity >=0.85; no held-out threshold selection",
        "outer_folds": "original five subject assignments projected onto 113 completed-review subjects",
        "inner_fold_note": "inner partitions regenerate from each 113-subject outer-training set; one positive removed",
        "candidate_status": "automatically generated; no manual glare review or approval; Arm C exploratory candidate-exclusion sensitivity analysis",
        "minimum_retained_pixels": MIN_RETAINED_PIXELS,
        "minimum_retained_fraction": MIN_RETAINED_FRACTION,
        "bootstrap_replicates": BOOTSTRAPS, "seed": SEED,
        "baseline_predictions_sha256": sha256(base_folder / "local_predictions.npz"),
        "baseline_features_sha256": sha256(base_folder / "local_shared_features.npz"),
        "central_review_manifest_sha256": central_audit["central_manifest_sha256"],
        "glare_manifest_sha256": sha256(GLARE_OUTPUT / "manifest.json"),
        "canonical_metadata_sha256": "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d",
    })
    write_json(output / "input_audit.json", {"baseline_verification": baseline_check,
                                            "central_review": central_audit,
                                            "glare_candidates": glare_check,
                                            "canonical_cohort": cohort_audit})
    matrices, lab, records = extract_features(matched_rows, by_subject, saved_x[keep])
    fractions = np.array([record["candidate_fraction"] for record in records])
    write_npz(output / "features.npz", subjects=subjects, folds=folds, labels=labels,
              hb_g_dl=hb, sex=sex, candidate_fraction=fractions,
              original_rectangle=matrices[ARMS[0]], corrected_roi=matrices[ARMS[1]],
              corrected_candidate_exclusion=matrices[ARMS[2]],
              corrected_lab_medians=lab[ARMS[1]], candidate_excluded_lab_medians=lab[ARMS[2]])
    write_json(output / "feature_provenance_private.json", records)
    rgb_change = np.abs(matrices[ARMS[2]] - matrices[ARMS[1]])
    lab_change = lab[ARMS[2]] - lab[ARMS[1]]
    per_subject_rgb_change = rgb_change.mean(axis=1)
    correlation = spearmanr(fractions, per_subject_rgb_change)
    write_json(output / "feature_diagnostics.json", {
        "candidate_images": int(np.sum(fractions > 0)),
        "median_excluded_fraction_all": float(np.median(fractions)),
        "median_excluded_fraction_nonzero": float(np.median(fractions[fractions > 0])),
        "range_excluded_fraction": [float(fractions.min()), float(fractions.max())],
        "images_excluding_more_than_5pct": int(np.sum(fractions > 0.05)),
        "images_below_retention_gate": 0,
        "RGB_model_feature_cells_changed_B_to_C": int(np.count_nonzero(rgb_change)),
        "RGB_model_feature_cells_total": int(rgb_change.size),
        "median_per_subject_mean_absolute_RGB_percentile_change": float(np.median(per_subject_rgb_change)),
        "median_per_subject_mean_absolute_RGB_percentile_change_nonzero_candidates": float(np.median(per_subject_rgb_change[fractions > 0])),
        "median_absolute_Lab_median_change_L_a_b": np.median(np.abs(lab_change), axis=0).tolist(),
        "maximum_absolute_Lab_median_change_L_a_b": np.max(np.abs(lab_change), axis=0).tolist(),
        "coverage_vs_mean_absolute_RGB_feature_change_spearman": float(correlation.statistic),
        "Lab_is_diagnostic_only": True,
    })
    probabilities, decisions, thresholds, selections = {}, {}, {}, {}
    for arm in ARMS:
        print(f"training {arm}", flush=True)
        probabilities[arm], decisions[arm], thresholds[arm], selections[arm] = fit_local_classifier(
            matrices[arm], labels, subjects, folds, output / "models" / arm)
    metrics = {arm: complete_metrics(labels, probabilities[arm], decisions[arm]) for arm in ARMS}
    metrics["historical_114_context"] = complete_metrics(
        baseline["labels"].astype(int), baseline["direct_classifier_score"],
        baseline["direct_classifier_decision"].astype(int))
    metrics["historical_predictions_restricted_to_matched_113_context"] = complete_metrics(
        labels, baseline["direct_classifier_score"][keep],
        baseline["direct_classifier_decision"][keep].astype(int))
    for arm in ARMS:
        metrics[arm]["held_out_specificity_meets_0_85"] = metrics[arm]["specificity"] >= MIN_INNER_SPECIFICITY
    write_json(output / "metrics.json", metrics)
    comparisons = {}
    for first, second in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[2], ARMS[0])):
        key = f"{first}_minus_{second}"
        comparisons[key] = paired_interval(labels, probabilities[first], decisions[first],
                                           probabilities[second], decisions[second])
        comparisons[key]["private_case_categories"] = error_categories(subjects, labels,
                                                                          decisions[first], decisions[second])
    write_json(output / "paired_comparisons_private.json", comparisons)
    write_npz(output / "subject_predictions.npz", subjects=subjects, folds=folds, labels=labels,
              **{f"{arm}_{name}": array for arm in ARMS
                 for name, array in (("probability", probabilities[arm]),
                                     ("decision", decisions[arm]), ("threshold", thresholds[arm]))})
    write_json(output / "fold_selections_private.json", selections)
    comparison_figure(output / "roc_pr_confusion.png", labels, probabilities, metrics)
    write_json(output / "run_environment.json", {
        "timestamp_Asia_Manila": datetime.now(ZoneInfo("Asia/Manila")).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "package_versions": {name: importlib.metadata.version(name)
                             for name in ("numpy", "scipy", "scikit-learn", "Pillow", "matplotlib", "joblib")},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: hash_file(ROOT / "src" / name) for name in
                          ("local_nail_corrected_glare_classifier.py", "yakimov_nail_transfer.py",
                           "local_color_features.py", "nail_glare_candidates.py")},
    })
    from .verify_local_nail_corrected_glare_classifier import verify
    replay = verify(output, check_checksums=False)
    write_json(output / "verification.json", replay)
    hashes = {path.relative_to(output).as_posix(): hash_file(path) for path in output.rglob("*")
              if path.is_file() and path.name != "artifact_hashes.json"}
    write_json(output / "artifact_hashes.json", hashes)
    return {"status": "PASS", "matched_subjects": len(subjects), "anemia": int(labels.sum()),
            "non_anemia": int((labels == 0).sum()), "candidate_images": int(np.sum(fractions > 0)),
            "metrics": {arm: metrics[arm] for arm in ARMS}, "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
