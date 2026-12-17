"""Matched direct binary anemia classifier using owner-reviewed geometric nail patches.

Reuses the Yakimov transfer experiment's direct classifier and frozen E1
cohort/folds. Only local feature pixel support changes. Patient-level outputs
are written to a new ignored, private bundle.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, precision_recall_curve, precision_score,
                             roc_auc_score, roc_curve)

from . import local_color_features as color
from .local_eyelid_validation import sha256, strict_csv
from .local_nail_central_roi_experiment import E1_OUTPUT, current_cohort
from .local_nail_hb_e1 import ROOT
from .verify_local_nail_patch_extraction import verify as verify_patches
from .yakimov_nail_transfer import (BOOTSTRAPS, SEED, fit_local_classifier,
                                    screening_metrics)
from .yakimov_public_replication import OUTPUT as BASELINE_OUTPUT, write_json, write_npz


PATCH_OUTPUT = ROOT / "data/raw/local/annotations/generated_patches/central_10pct_2026-10-22_v1"
OUTPUT = ROOT / "data/processed/local_nail_patch_direct_classifier_2026-10-22_v1"
PERCENTILES = (5, 15, 25, 50, 75, 85, 95)


def patch_features(managed: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """Original channel-major 21 raw RGB percentiles on selected pixels."""
    if (managed.ndim != 3 or managed.shape[2] != 3 or managed.dtype != np.uint8
            or patch.shape != managed.shape[:2] or patch.dtype != np.uint8
            or not np.isin(patch, (0, 255)).all() or not np.any(patch)):
        raise ValueError("Patch feature inputs have invalid shape, type, or pixels")
    selected = patch == 255
    values = np.concatenate([np.percentile(managed[:, :, channel][selected], PERCENTILES)
                             for channel in range(3)]).astype(np.float64)
    if values.shape != (21,) or not np.isfinite(values).all():
        raise ValueError("Patch features are not finite 21-vectors")
    return values


def complete_metrics(labels: np.ndarray, probability: np.ndarray,
                     decision: np.ndarray) -> dict[str, Any]:
    common = screening_metrics(labels, probability, decision)
    return {**common,
            "true_positives": common["anemia_detected"],
            "true_negatives": common["confusion_matrix_labels_0_1"][0][0],
            "false_negatives": common["confusion_matrix_labels_0_1"][1][0],
            "balanced_accuracy": float(balanced_accuracy_score(labels, decision)),
            "precision": float(precision_score(labels, decision, zero_division=0)),
            "f1_score": float(f1_score(labels, decision, zero_division=0))}


def paired_differences(labels: np.ndarray, new_prob: np.ndarray, new_dec: np.ndarray,
                       old_prob: np.ndarray, old_dec: np.ndarray) -> dict[str, Any]:
    """Class-stratified subject bootstrap conditional on saved OOF scores."""
    new = complete_metrics(labels, new_prob, new_dec)
    old = complete_metrics(labels, old_prob, old_dec)
    keys = ("sensitivity", "specificity", "auroc", "average_precision",
            "balanced_accuracy", "precision", "f1_score")
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(labels == cls) for cls in (0, 1)]
    draws = {key: [] for key in keys}
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        sampled_new = complete_metrics(labels[index], new_prob[index], new_dec[index])
        sampled_old = complete_metrics(labels[index], old_prob[index], old_dec[index])
        for key in keys:
            draws[key].append(sampled_new[key] - sampled_old[key])
    return {
        "method": "2000 class-stratified subject bootstrap replicates of fixed paired outer-OOF predictions",
        "limit": "Conditional on this reused cohort, model choices and folds; no model refits or independent validation",
        "patch_minus_prior": {key: {"point": float(new[key] - old[key]),
                                     "conditional_95_interval": np.quantile(draws[key], [0.025, 0.975]).tolist()}
                              for key in keys},
    }


def error_comparison(subjects: np.ndarray, labels: np.ndarray, folds: np.ndarray,
                     new_prob: np.ndarray, new_dec: np.ndarray,
                     old_prob: np.ndarray, old_dec: np.ndarray,
                     records: list[dict[str, Any]]) -> dict[str, Any]:
    cases = []
    for index, subject in enumerate(subjects):
        record = records[index]
        cases.append({"subject_id": str(subject), "fold": int(folds[index]), "anemia": int(labels[index]),
                      "patch_probability": float(new_prob[index]), "prior_probability": float(old_prob[index]),
                      "probability_change": float(new_prob[index] - old_prob[index]),
                      "patch_decision": int(new_dec[index]), "prior_decision": int(old_dec[index]),
                      "patch_flags": record["flags"],
                      "patch_area_fraction": record["area_fraction"],
                      "minimum_boundary_distance_pixels": record["minimum_boundary_distance_pixels"]})
    positives = [row for row in cases if row["anemia"] == 1]
    negatives = [row for row in cases if row["anemia"] == 0]
    categories = {
        "both_detected": [row["subject_id"] for row in positives if row["patch_decision"] and row["prior_decision"]],
        "newly_detected_by_patch": [row["subject_id"] for row in positives if row["patch_decision"] and not row["prior_decision"]],
        "previously_detected_now_missed": [row["subject_id"] for row in positives if not row["patch_decision"] and row["prior_decision"]],
        "missed_by_both": [row["subject_id"] for row in positives if not row["patch_decision"] and not row["prior_decision"]],
        "false_positive_both": [row["subject_id"] for row in negatives if row["patch_decision"] and row["prior_decision"]],
        "new_false_positives": [row["subject_id"] for row in negatives if row["patch_decision"] and not row["prior_decision"]],
        "resolved_false_positives": [row["subject_id"] for row in negatives if not row["patch_decision"] and row["prior_decision"]],
    }
    delta = np.abs(new_prob - old_prob)
    groups: dict[str, dict[str, Any]] = {}
    for flag in ("short_or_wide_plate", "longitudinal_axis_ambiguous"):
        selected = np.array([flag in row["flags"] for row in records], dtype=bool)
        groups[flag] = {"n_flagged": int(selected.sum()),
                        "median_absolute_probability_change_flagged": float(np.median(delta[selected])) if selected.any() else None,
                        "median_absolute_probability_change_unflagged": float(np.median(delta[~selected])) if (~selected).any() else None,
                        "positive_cases_flagged": int(np.sum(selected & (labels == 1))),
                        "patch_tp_flagged": int(np.sum(selected & (labels == 1) & (new_dec == 1))),
                        "prior_tp_flagged": int(np.sum(selected & (labels == 1) & (old_dec == 1)))}
    return {"categories": categories, "patient_level_private": cases,
            "median_absolute_probability_change": float(np.median(delta)),
            "count_absolute_change_at_least_0_10": int(np.sum(delta >= 0.10)),
            "mean_signed_probability_change": float(np.mean(new_prob - old_prob)),
            "quality_flag_descriptives": groups,
            "interpretation_limit": "Flag associations are descriptive, overlapping, and on only 19 anemia cases; no patch or threshold was adjusted"}


def comparison_figure(path: Path, labels: np.ndarray, new_prob: np.ndarray,
                      old_prob: np.ndarray, new_metrics: dict, old_metrics: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for name, prob, tone in (("prior rectangle", old_prob, "#2e6eaa"),
                             ("10% patch", new_prob, "#a32a76")):
        fpr, tpr, _ = roc_curve(labels, prob)
        precision, recall, _ = precision_recall_curve(labels, prob)
        axes[0, 0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(labels, prob):.3f})", color=tone)
        axes[0, 1].plot(recall, precision, label=f"{name} (AP {average_precision_score(labels, prob):.3f})", color=tone)
    axes[0, 0].plot([0, 1], [0, 1], ":", color="gray")
    axes[0, 0].set(xlabel="False positive rate", ylabel="Sensitivity", title="Outer OOF ROC")
    axes[0, 1].set(xlabel="Recall", ylabel="Precision", title="Outer OOF precision-recall")
    axes[0, 0].legend(); axes[0, 1].legend()
    colors = np.where(labels == 1, "#a32a76", "#777777")
    axes[1, 0].scatter(old_prob, new_prob, c=colors, s=22, alpha=0.8)
    axes[1, 0].plot([0, 1], [0, 1], ":", color="black")
    axes[1, 0].set(xlabel="Prior probability", ylabel="Patch probability", title="Paired subject probabilities", xlim=(0, 1), ylim=(0, 1))
    width = 0.35
    for index, (name, metrics, tone) in enumerate((("prior rectangle", old_metrics, "#2e6eaa"),
                                                    ("10% patch", new_metrics, "#a32a76"))):
        matrix = np.asarray(metrics["confusion_matrix_labels_0_1"])
        axes[1, 1].bar(np.arange(4) + (index - .5) * width, [matrix[1, 1], matrix[1, 0], matrix[0, 1], matrix[0, 0]],
                       width, label=name, color=tone)
    axes[1, 1].set_xticks(range(4), ["TP", "FN", "FP", "TN"])
    axes[1, 1].set(title="Held-out decisions", ylabel="Subjects")
    axes[1, 1].legend()
    fig.suptitle("AIMA direct anemia classification: same 114 subjects and outer folds")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    path.chmod(0o600)


def run(output: Path = OUTPUT) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite classifier output: {output}")
    patch_audit = verify_patches(PATCH_OUTPUT)
    if patch_audit["status"] != "PASS" or patch_audit["generated_roi_png_pairs_verified"] != 135:
        raise ValueError("Patch integrity audit failed")
    # Saved baseline was itself replayed separately before this run.
    baseline_folder = BASELINE_OUTPUT / "cross_dataset"
    baseline = np.load(baseline_folder / "local_predictions.npz", allow_pickle=False)
    baseline_features = np.load(baseline_folder / "local_shared_features.npz", allow_pickle=False)
    subjects = baseline["subjects"]
    folds, labels = baseline["folds"].astype(int), baseline["labels"].astype(int)
    if (len(subjects) != 114 or len(set(subjects.tolist())) != 114
            or Counter(labels.tolist()) != Counter({0: 95, 1: 19})
            or not np.array_equal(subjects, baseline_features["subjects"])
            or not np.array_equal(folds, baseline_features["folds"])):
        raise ValueError("Prior direct classifier cohort or folds changed")
    e1_rows = strict_csv(E1_OUTPUT / "eligible_subject_inputs.csv")
    e1_folds = strict_csv(E1_OUTPUT / "outer_subject_folds.csv")
    rows, cohort_audit = current_cohort(e1_rows, e1_folds)
    if [row["subject_id"] for row in rows] != subjects.tolist():
        raise ValueError("Current approved cohort differs from prior classifier")
    patch_records = json.loads((PATCH_OUTPUT / "records.json").read_text())
    by_subject = {row["subject_id"]: row for row in patch_records}
    if len(by_subject) != 135:
        raise ValueError("Patch records have duplicate subjects")
    for row in rows:
        patch = by_subject[row["subject_id"]]
        if (patch["status"] != "generated_unreviewed"
                or patch["source_image_sha256"] != row["original_source_sha256"]
                or patch["annotation_image_sha256"] != row["annotation_image_sha256"]
                or patch["approved_mask_sha256"] != row["mask_sha256"]
                or patch["approved_roi_sha256"] != row["roi_sha256"]
                or patch["original_image_filename"] != row["original_image_filename"]):
            raise ValueError(f"Patch linkage differs from sealed E1 cohort: {row['subject_id']}")
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    approval = [{"subject_id": row["subject_id"],
                 "original_image_filename": row["original_image_filename"],
                 "patch_roi_path": row["patch_roi_path"], "patch_roi_sha256": row["patch_roi_sha256"],
                 "patch_mask_path": row["patch_mask_path"], "patch_mask_sha256": row["patch_mask_sha256"],
                 "source_image_sha256": row["source_image_sha256"],
                 "annotation_image_sha256": row["annotation_image_sha256"],
                 "approved_full_nail_mask_sha256": row["approved_mask_sha256"],
                 "decision": "owner_accepted_geometric_placement_for_exploratory_comparison",
                 "decision_scope": "gallery_level_visual_review; not individual anatomical attached-bed certification",
                 "anatomical_attached_bed_status": "unverified",
                 "glare_free_edge_lunula_status": "not_individually_adjudicated",
                 "flags": row["flags"]} for row in patch_records]
    write_json(output / "patch_approval_manifest.json", {
        "owner_attestation": "I have visually reviewed the generated patch gallery and consider the placements acceptable for an exploratory experiment.",
        "attestation_source": "owner request in this chat, 2026-10-22 Asia/Manila",
        "scope": "geometric placement only; distinct from approved full-nail anatomy and attached nail-bed segmentation",
        "source_patch_records_sha256": sha256(PATCH_OUTPUT / "records.json"),
        "all_135_records": approval,
        "eligible_114_subject_ids": subjects.tolist(),
        "eligible_114_all_valid": True,
    })
    write_json(output / "experiment_config.json", {
        "target": "binary anemia; existing sex-specific Hb cutoffs; anemia=1, non-anemia=0",
        "cohort": "exact prior direct classifier 114 subjects, 19 anemia and 95 non-anemia",
        "outer_folds": "exact saved E1/Yakimov five subject folds",
        "only_changed_input": "21 raw RGB percentiles from approved-mask-derived 10% interior patch pixels instead of 60% full-mask bounding-box rectangle pixels",
        "prior_roi_note": "The prior direct classifier was a central 60% bounding-box rectangle including off-nail pixels, not the full approved mask",
        "color": "unchanged local_color_features.render_pair ICC-managed uint8 sRGB",
        "features": "channel-major R,G,B percentiles 5,15,25,50,75,85,95; NumPy default linear method; no second crop",
        "classifier": "unchanged RobustScaler -> LogisticRegression(class_weight=balanced, solver=liblinear, max_iter=5000)",
        "C_grid": [0.01, 0.1, 1.0, 10.0, 100.0],
        "selection": "same 3 inner subject-group folds; C by minimum pooled inner-OOF log loss; threshold by maximum inner-OOF sensitivity subject to specificity >=0.85; held-out folds never select threshold",
        "seed": SEED, "bootstrap_replicates": BOOTSTRAPS,
        "prior_bundle": str(BASELINE_OUTPUT.relative_to(ROOT)),
        "prior_predictions_sha256": sha256(baseline_folder / "local_predictions.npz"),
        "patch_summary_sha256": sha256(PATCH_OUTPUT / "summary.json"),
        "patch_verification": patch_audit,
        "cohort_audit": cohort_audit,
    })
    features = []
    rendering = []
    for index, row in enumerate(rows):
        patch_record = by_subject[row["subject_id"]]
        _, managed, approved_mask, audit = color.render_pair(ROOT, row)
        with Image.open(ROOT / patch_record["patch_mask_path"]) as source:
            patch_mask = np.asarray(source, dtype=np.uint8)
        if (patch_mask.shape != approved_mask.shape or np.any((patch_mask != 0) & (approved_mask == 0))
                or sha256(ROOT / patch_record["patch_mask_path"]) != patch_record["patch_mask_sha256"]):
            raise ValueError(f"Patch mask changed or misaligned: {row['subject_id']}")
        features.append(patch_features(managed, patch_mask))
        rendering.append({"subject_id": row["subject_id"], "patch_pixels": int(np.count_nonzero(patch_mask)),
                          "approved_nail_pixels": int(np.count_nonzero(approved_mask)), **audit})
        if (index + 1) % 20 == 0:
            print(f"patch features {index + 1}/114", flush=True)
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.shape != (114, 21) or not np.isfinite(matrix).all():
        raise ValueError("Patch feature matrix invalid")
    write_npz(output / "patch_features.npz", subjects=subjects, folds=folds, labels=labels, shared21=matrix)
    write_json(output / "feature_rendering_audit.json", rendering)
    probability, decision, threshold, selections = fit_local_classifier(matrix, labels, subjects, folds, output)
    old_prob = baseline["direct_classifier_score"]
    old_dec = baseline["direct_classifier_decision"].astype(int)
    old_threshold = baseline["direct_classifier_threshold"]
    new_metrics = complete_metrics(labels, probability, decision)
    old_metrics = complete_metrics(labels, old_prob, old_dec)
    paired = paired_differences(labels, probability, decision, old_prob, old_dec)
    errors = error_comparison(subjects, labels, folds, probability, decision, old_prob, old_dec,
                              [by_subject[str(subject)] for subject in subjects])
    write_npz(output / "subject_predictions.npz", subjects=subjects, folds=folds, labels=labels,
              patch_probability=probability, patch_decision=decision, patch_threshold=threshold,
              prior_probability=old_prob, prior_decision=old_dec, prior_threshold=old_threshold)
    write_json(output / "fold_selections.json", selections)
    write_json(output / "metrics.json", {"patch": new_metrics, "prior_rectangle": old_metrics,
                                         "paired_differences": paired})
    write_json(output / "error_comparison_private.json", errors)
    comparison_figure(output / "comparison.png", labels, probability, old_prob, new_metrics, old_metrics)
    write_json(output / "run_environment.json", {
        "timestamp_Asia_Manila": datetime.now(ZoneInfo("Asia/Manila")).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "Pillow", "matplotlib", "joblib")},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_hashes": {path.name: sha256(path) for path in (Path(__file__), Path(color.__file__),
                         ROOT / "src/yakimov_nail_transfer.py")},
        "baseline_predictions_sha256": sha256(baseline_folder / "local_predictions.npz"),
        "patch_records_sha256": sha256(PATCH_OUTPUT / "records.json"),
    })
    result = {"status": "PASS", "subjects": len(subjects),
              "patch": new_metrics, "prior_rectangle": old_metrics,
              "paired_differences": paired["patch_minus_prior"]}
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
