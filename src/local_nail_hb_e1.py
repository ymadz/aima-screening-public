"""Approved NHB-E1: deterministic full-nail robust18 nested Hb regression.

Run with Python 3.10 from the repository root. Outputs are exclusively private,
new versioned bundles; historical results and annotations are read-only.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import itertools
import json
import platform
import shutil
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
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import local_annotation_manifest as annotation
from . import local_color_features as color
from .local_eyelid_readiness import recompute_labels, require_private_output, write_csv
from .local_eyelid_validation import (
    audit_folds, checked_file, load_manual_pair, perceptual_hash,
    require_duplicate_clearance, sha256, source_snapshot, strict_csv,
)
from .local_nail_hb_evaluation import SEED, clinical_cutoffs, evaluate, paired_mae

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/processed/local_nail_hb_audit_2026-10-14_v1"
DEFAULT_OUTPUT = ROOT / "data/processed/local_nail_hb_e1_color_regression_2026-10-14_v2"
ORIGINS = {
    Path("/Users/madz/Documents/aima-screening-exp03-transfer/src/eyelid_transfer_data.py"):
        ("19579f89c7a22982b05e6341037405cc09a3f8e3f35c3c49ff0856ff685bf1ef",
         ("convert_srgb", "dng_preview", "local_pixels")),
    Path("/Users/madz/Documents/aima-screening-exp04-color/src/eyelid_color_data.py"):
        ("6459167efdbd11192e15d74da811e99ee38bca312f7084389ad050a77407284f",
         ("ROBUST_NAMES", "REGIONAL_NAMES", "FEATURE_SETS", "PREPROCESSING",
          "FEATURE_DEFINITIONS", "color_features", "render_pair")),
}
RIDGE_GRID = [{"alpha": a} for a in (.1, 1.0, 10.0, 100.0)]
ELASTIC_GRID = [{"alpha": a, "l1_ratio": r} for a in (.01, .1, 1.0) for r in (.1, .5, .9)]
MODELS = ("training_mean", "training_median", "ridge", "elastic_net")


def dump(path: Path, value: Any) -> None:
    """Never overwrite an existing research artifact; prohibit NaN JSON."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def node_map(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text())
    result = {}
    for node in tree.body:
        name = node.name if isinstance(node, ast.FunctionDef) else (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name:
            result[name] = ast.dump(node, include_attributes=False)
    return result


def verify_reused_helpers() -> dict[str, Any]:
    """Verify unchanged validated implementations, rather than similar rewrites."""
    current = node_map(ROOT / "src/local_color_features.py")
    evidence = {}
    for origin, (digest, names) in ORIGINS.items():
        if not origin.is_file() or sha256(origin) != digest:
            raise ValueError("Validated helper origin changed or unavailable")
        previous = node_map(origin)
        if any(current[name] != previous[name] for name in names):
            raise ValueError("Color implementation differs from the approved validated helper")
        evidence[str(origin)] = {"sha256": digest, "AST_identical_components": list(names)}
    old_lab = Path("/Users/madz/Documents/aima-screening-exp04-color/src/local_eyelid_classifier.py")
    if node_map(old_lab)["extract_masked_lab"] != node_map(ROOT / "src/local_eyelid_classifier.py")["extract_masked_lab"]:
        raise ValueError("Original six LAB statistics changed")
    return evidence


def verify_hashes(records: dict[str, str]) -> int:
    for name, digest in records.items():
        path = Path(name)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError("Protected input or historical artifact changed; see private fingerprint list")
    return len(records)


def feature_matrix(values: np.ndarray, names: list[str]) -> np.ndarray:
    """An explicit schema excludes targets, demographics, IDs, and QC columns."""
    values = np.asarray(values, dtype=np.float64)
    if tuple(names) != color.ROBUST_NAMES or values.ndim != 2 or values.shape[1] != 18:
        raise ValueError("E1 permits only the unchanged robust18 feature schema")
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Empty or nonfinite color features; no imputation")
    return values


def inner_partitions(subjects: np.ndarray, labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate inner maps using outer-training subjects only, not outer targets."""
    subjects, labels = np.asarray(subjects), np.asarray(labels)
    if subjects.ndim != 1 or subjects.shape != labels.shape or len(set(subjects)) != len(subjects):
        raise ValueError("E1 requires one feature row per unique subject")
    if set(labels) != {0, 1}:
        raise ValueError("Both anemia classes are required in inner development")
    # sklearn 1.7.2 shuffle=True permutes group class-count rows but fails to
    # remap groups_inv (upstream #32478). Retain the intended seeded shuffle
    # by bijectively encoding groups with the inverse seeded permutation, then
    # run the unchanged greedy SGKF algorithm without its broken shuffle.
    # This is equivalent to the upstream group-index correction: no research
    # stratification rule, subject identity, seed or outer assignment changes.
    unique, inverse = np.unique(subjects, return_inverse=True)
    permutation = np.random.RandomState(SEED).permutation(len(unique))
    corrected_groups = np.argsort(permutation)[inverse]
    result = list(StratifiedGroupKFold(3, shuffle=False).split(subjects, labels, corrected_groups))
    coverage = np.zeros(len(subjects), dtype=int)
    for train, validation in result:
        if set(subjects[train]) & set(subjects[validation]) or set(labels[train]) != {0, 1} or set(labels[validation]) != {0, 1}:
            raise ValueError("Inner subject separation or class support failed")
        if set(train) | set(validation) != set(range(len(subjects))):
            raise ValueError("Inner split coverage differs from outer training")
        coverage[validation] += 1
    if not np.all(coverage == 1):
        raise ValueError("Inner validation subjects are repeated or missing")
    return result


def regressor(name: str, params: dict[str, float]) -> Pipeline:
    if name == "ridge":
        model = Ridge(**params, fit_intercept=True, solver="svd")
    elif name == "elastic_net":
        model = ElasticNet(**params, fit_intercept=True, max_iter=20000,
                           tol=1e-4, selection="cyclic", random_state=SEED)
    else:
        raise ValueError("Unapproved E1 model")
    return Pipeline([("scale", StandardScaler()), ("regression", model)])


def fit_checked(model: Any, features: np.ndarray, hb: np.ndarray) -> Any:
    if not np.isfinite(hb).all():
        raise ValueError("Nonfinite training Hb")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, hb)
    if isinstance(model, Pipeline):
        scale = model.named_steps["scale"]
        np.testing.assert_allclose(scale.mean_, features.mean(axis=0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(scale.var_, features.var(axis=0), rtol=0, atol=1e-12)
        if scale.n_samples_seen_ != len(hb):
            raise ValueError("Scaler was fitted outside the training partition")
    return model


def select_regressor(name: str, features: np.ndarray, hb: np.ndarray, subjects: np.ndarray,
                     splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """This function has no outer-evaluation Hb argument or access to it."""
    candidates = RIDGE_GRID if name == "ridge" else ELASTIC_GRID
    search = []
    for index, params in enumerate(candidates):
        inner_prediction = np.full(len(hb), np.nan)
        traces = []
        for inner_fold, (train, validation) in enumerate(splits, 1):
            if set(subjects[train]) & set(subjects[validation]):
                raise ValueError("Training and inner evaluation subjects overlap")
            fitted = fit_checked(regressor(name, params), features[train], hb[train])
            inner_prediction[validation] = fitted.predict(features[validation])
            scale = fitted.named_steps["scale"]
            traces.append({
                "inner_fold": inner_fold, "training_subjects": subjects[train].tolist(),
                "validation_subjects": subjects[validation].tolist(),
                "scaler_mean": scale.mean_.tolist(), "scaler_variance": scale.var_.tolist(),
                "scaler_scale": scale.scale_.tolist(), "n_training": len(train),
                "validation_mae_g_dl": float(np.abs(inner_prediction[validation] - hb[validation]).mean()),
                "validation_predictions_g_dl": inner_prediction[validation].tolist(),
                "n_iter": int(getattr(fitted.named_steps["regression"], "n_iter_", 0) or 0),
            })
        if not np.isfinite(inner_prediction).all():
            raise ValueError("Incomplete inner cross-fitted predictions")
        search.append({"candidate_index": index, "params": params,
                       "pooled_inner_mae_g_dl": float(np.abs(inner_prediction - hb).mean()), "fits": traces})
    # Exact minimum, deterministic predefined candidate order on equal values.
    best = min(search, key=lambda r: (r["pooled_inner_mae_g_dl"], r["candidate_index"]))
    return best["params"], search


def fit_outer_fold(features: np.ndarray, hb: np.ndarray, labels: np.ndarray, subjects: np.ndarray,
                   evaluation_features: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Accept ONLY training Hb; output predictions before any outer scoring."""
    splits = inner_partitions(subjects, labels)
    fitted, prediction, details = {}, {}, {"inner_partitions": [], "selected_params": {}, "search": {}}
    for i, (train, validation) in enumerate(splits, 1):
        details["inner_partitions"].append({"inner_fold": i, "training_subjects": subjects[train].tolist(),
                                            "validation_subjects": subjects[validation].tolist()})
    for name, strategy in (("training_mean", "mean"), ("training_median", "median")):
        fitted[name] = fit_checked(DummyRegressor(strategy=strategy), features, hb)
        prediction[name] = fitted[name].predict(evaluation_features)
    for name in ("ridge", "elastic_net"):
        params, search = select_regressor(name, features, hb, subjects, splits)
        details["selected_params"][name] = params
        details["search"][name] = search
        fitted[name] = fit_checked(regressor(name, params), features, hb)
        prediction[name] = fitted[name].predict(evaluation_features)
    return fitted, prediction, details


def feature_definitions() -> list[dict[str, str]]:
    definitions = []
    for name in color.ROBUST_NAMES:
        if name.startswith("mean_"):
            method = "Arithmetic mean of masked quantized CIELAB channel"
        elif name.startswith("std_"):
            method = "Population SD (ddof=0) of masked quantized CIELAB channel"
        elif name == "median_log_red_green":
            method = "Linear q50 of natural log((R+1)/(G+1)) on gamma-encoded uint8 RGB"
        elif name == "iqr_log_red_green":
            method = "Linear q75 minus q25 of natural log((R+1)/(G+1))"
        else:
            prefix = name.split("_")[0]
            method = {"median": "Linear q50", "iqr": "Linear q75 minus q25", "p10": "Linear q10", "p90": "Linear q90"}[prefix] + " of masked quantized CIELAB channel"
        definitions.append({"name": name, "method": method,
                            "units": "dimensionless log ratio" if "log_" in name else "L*: encoded*100/255; a*,b*: encoded-128"})
    return definitions


def preflight(output: Path, authorization: Path) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, str]]:
    """Fresh canonical audit and exact approved-mask/identity/fold checks, no fit."""
    snapshot = source_snapshot(annotation.FROZEN, annotation.PROVENANCE)
    dump(output / "canonical_source_snapshot.json", snapshot)
    protocol = Path("/Users/madz/Downloads/Research Protocol_Proposal with Cover Page.pdf")
    dump(output / "protocol_reference_snapshot.json", {"path": str(protocol), "sha256": sha256(protocol),
         "mtime": datetime.fromtimestamp(protocol.stat().st_mtime, ZoneInfo("Asia/Manila")).isoformat()})
    # Historical proposal/blank reviews remain immutable; current decisions are separate.
    sealed = json.loads((AUDIT / "checksum_manifest.json").read_text())
    protected = {str((AUDIT / name).resolve()): digest for name, digest in sealed.items()}
    protected[str(AUDIT / "checksum_manifest.json")] = sha256(AUDIT / "checksum_manifest.json")
    summary = json.loads((AUDIT / "audit_summary.json").read_text())
    protected.update(summary["historical_source_hashes"])
    protected.update(json.loads((AUDIT / "historical_files_before.json").read_text()))
    # Include any later preserved artifacts, including the stopped E1 v1.
    for path in (ROOT / "data/processed").rglob("*"):
        if path.is_file() and not path.is_relative_to(output):
            protected.setdefault(str(path.resolve()), sha256(path))
    verify_hashes(protected)
    print(f"Verified {len(protected)} protected input/historical/audit files", flush=True)
    dump(output / "protected_files_before.json", protected)
    reuse = verify_reused_helpers()
    dump(output / "validated_helper_provenance.json", reuse)
    authorization_text = authorization.read_text()
    if not ("all 25 flagged image similarity pairs" in authorization_text
            and "confirmed that they represent distinct subjects" in authorization_text
            and "authorized to implement, train, evaluate, and document E1" in authorization_text
            and "Do not proceed to E2" in authorization_text):
        raise ValueError("The provided owner authorization does not cover this experiment")
    (output / "owner_request.txt").write_text(authorization_text)
    candidates = strict_csv(AUDIT / "nail_similarity_candidates.csv")
    blank = strict_csv(AUDIT / "nail_similarity_review_blank.csv")
    if len(candidates) != 25:
        raise ValueError("Owner-reviewed similarity set changed")
    confirmed = [{**row, "decision": "distinct_sources", "reviewer": "study_owner", "reviewed_on": "2026-10-14",
                  "evidence_note": "Owner reviewed all 25 pairs, including 14 cross-fold pairs, and confirmed distinct subjects; exact statement in owner_request.txt."}
                 for row in blank]
    require_duplicate_clearance(candidates, confirmed)
    write_csv(output / "nail_similarity_review_confirmed_2026-10-14.csv", confirmed, list(confirmed[0]))
    dump(output / "owner_decisions.json", {"review_type": "owner_confirmed_identity_review",
         "owner_statement": authorization_text.splitlines()[0], "owner_request_sha256": sha256(authorization),
         "candidate_csv_sha256": sha256(AUDIT / "nail_similarity_candidates.csv"),
         "confirmed_review_sha256": sha256(output / "nail_similarity_review_confirmed_2026-10-14.csv"),
         "all_pairs_distinct_sources": 25, "cross_proposed_fold_pairs_cleared": 14,
         "merged_or_reassigned_subjects": 0, "approved_scope": "E1_only_full_mask_robust18_mean_median_nested_Ridge_ElasticNet"})
    rows, metadata, source_hash, _ = annotation.verify_metadata()
    drive = annotation.FROZEN.with_name("AIMA Patients Metadata - original Drive export.csv")
    provenance = json.loads(annotation.PROVENANCE.read_text())
    if sha256(drive) != provenance["original_drive_export_sha256"] or strict_csv(drive) != rows:
        raise ValueError("Preserved Drive export differs from canonical metadata")
    label_path = annotation.DEFAULT_COHORT / "who_label_config.json"
    label_config = json.loads(label_path.read_text())
    eligibility, labels = recompute_labels(rows, label_config, source_hash)
    by_eligibility = {row["subject_id"]: row for row in eligibility}
    old_cohort, _ = annotation.read_cohort(annotation.DEFAULT_COHORT, source_hash)
    if any(old_cohort[sid]["derived_anemia_label"] != str(labels.get(sid, "")) for sid in metadata):
        raise ValueError("Previous cohort labels contradict canonical policy")
    manifest = strict_csv(annotation.ANNOTATIONS / "manifests/annotation_manifest.csv")
    inventory = strict_csv(annotation.ANNOTATIONS / "manifests/image_ready_inventory.csv")
    register = strict_csv(annotation.REVIEW_REGISTER)
    expected = {(sid, modality) for sid, row in metadata.items() for modality in ("eyelid", "nail") if row[f"raw_{modality}_file"]}
    keys = {(row["subject_id"], row["modality"]) for row in manifest}
    if len(keys) != len(manifest) or keys != expected or len(manifest) != 275:
        raise ValueError("Canonical annotation coverage or subject uniqueness changed")
    approved = annotation.validate_review_register(register, {(r["subject_id"], r["modality"]): r for r in inventory}, expected, source_hash)
    annotation.verify_review_package_hashes(register)
    if approved != expected:
        raise ValueError("Missing hash-linked human anatomical approval")
    nails = [r for r in manifest if r["modality"] == "nail"]
    incoming = Counter(p.name for p in (annotation.RAW / "incoming").iterdir() if p.is_file())
    selected, full, crop, sources, pixels = [], {}, {}, [], []
    prepared = {r["subject_id"]: r for r in strict_csv(AUDIT / "candidate_nail_inputs.csv")}
    exclusions = Counter()
    for i, row in enumerate(nails, 1):
        sid = row["subject_id"]
        if (row["original_image_filename"] != metadata[sid]["raw_nail_file"]
                or Path(row["source_image_path"]).name != metadata[sid]["raw_nail_file"]
                or incoming[row["original_image_filename"]] != 1
                or row["annotation_status"] != "approved" or row["reviewed_status"] != "approved"
                or row["metadata_source_sha256"] != source_hash
                or row["derived_anemia_label"] != str(labels.get(sid, ""))):
            raise ValueError("Nail source linkage, approval, or clinical provenance differs")
        for path_field, hash_field in (("source_image_path", "original_source_sha256"), ("annotation_image_path", "annotation_image_sha256"),
                                       ("roi_path", "roi_sha256"), ("mask_path", "mask_sha256")):
            checked_file(ROOT, row[path_field], row[hash_field])
            prepared_hash = "source_image_sha256" if hash_field == "original_source_sha256" else hash_field
            if prepared[sid][path_field] != row[path_field] or prepared[sid][prepared_hash] != row[hash_field]:
                raise ValueError("Previously audited nail input changed")
        rgb, mask = load_manual_pair(ROOT / row["annotation_image_path"], ROOT / row["mask_path"])
        full[sid] = perceptual_hash(rgb)
        yy, xx = np.where(mask == 255)
        crop[sid] = perceptual_hash(rgb[yy.min():yy.max()+1, xx.min():xx.max()+1])
        sources.append(row["original_source_sha256"])
        pixels.append(hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest())
        e = by_eligibility[sid]
        if str(e["normalized_hb_g_per_dl"]) != prepared[sid]["normalized_hb_g_per_dl"] or str(e["derived_anemia_label"]) != prepared[sid]["derived_anemia_label"]:
            raise ValueError("Canonical Hb or eligibility differs from audit")
        if sid in labels:
            selected.append({**row, "normalized_hb_g_per_dl": e["normalized_hb_g_per_dl"],
                             "sex": metadata[sid]["sex"], "age": metadata[sid]["age"],
                             "primary_recorded_hb_column": e["primary_recorded_hb_column"],
                             "primary_recorded_hb_value": e["primary_recorded_hb_value"],
                             "lab_hb_g_per_l_original": metadata[sid]["lab_hb_g_per_l"],
                             "lab_hb_g_per_dl_original": metadata[sid]["lab_hb_g_per_dl"],
                             "pregnancy_status_source": label_config["pregnancy_status_source"]})
        else:
            exclusions[e["exclusion_reasons"]] += 1
        if i % 25 == 0:
            print(f"Verified {i}/135 full approved nail inputs", flush=True)
    if len(set(sources)) != len(sources) or len(set(pixels)) != len(pixels):
        raise ValueError("Exact nail duplicate requires identity decision")
    pairs = set()
    for a, b in itertools.combinations(sorted(full), 2):
        if np.count_nonzero(full[a] != full[b]) <= 6 or np.count_nonzero(crop[a] != crop[b]) <= 6:
            pairs.add((a, b))
    if pairs != {(r["subject_id_a"], r["subject_id_b"]) for r in candidates}:
        raise ValueError("Fresh similarity findings differ from owner-reviewed candidates")
    selected.sort(key=lambda r: r["subject_id"])
    subjects = {r["subject_id"] for r in selected}
    old_folds_path = ROOT / "data/processed/local_eyelid_classification_2026-10-10_v1/subject_folds.csv"
    folds = [r for r in strict_csv(old_folds_path) if r["subject_id"] in subjects]
    if folds != strict_csv(AUDIT / "proposed_outer_folds.csv"):
        raise ValueError("Existing projected outer assignments differ from approved proposal")
    if subjects != {r["subject_id"] for r in strict_csv(AUDIT / "proposed_common_evaluation_subjects.csv")}:
        raise ValueError("Eligible subject set differs from approved proposal")
    fold_summary = audit_folds({sid: labels[sid] for sid in subjects}, folds)
    if [(fold_summary[str(i)]["subjects"], fold_summary[str(i)]["anemia"]) for i in range(1, 6)] != [(23, 4), (23, 4), (22, 4), (23, 4), (23, 3)]:
        raise ValueError("Approved outer class support changed")
    fold_map = {r["subject_id"]: r["fold"] for r in folds}
    for r in selected:
        r["outer_fold"] = fold_map[r["subject_id"]]
    hb = np.array([float(r["normalized_hb_g_per_dl"]) for r in selected])
    counts = Counter(labels[sid] for sid in subjects)
    if len(nails) != 135 or len(selected) != 114 or counts != Counter({0: 95, 1: 19}) or (hb.min(), hb.max()) != (5.9, 18.4):
        raise ValueError("Approved cohort counts or Hb range changed")
    write_csv(output / "eligible_subject_inputs.csv", selected, list(selected[0]))
    write_csv(output / "all_subject_eligibility.csv", eligibility, list(eligibility[0]))
    write_csv(output / "outer_subject_folds.csv", folds, list(folds[0]))
    dump(output / "who_label_config.json", label_config)
    dataset = {"status": "READY_FOR_EXPLORATORY_TRAINING", "approved_nails": 135,
               "nails_with_numeric_lab_hb": sum(bool(by_eligibility[r["subject_id"]]["normalized_hb_g_per_dl"]) for r in nails),
               "subjects": 114, "anemia": 19, "non_anemia": 95, "exclusions": dict(exclusions),
               "hb_range_g_dl": [float(hb.min()), float(hb.max())], "hb_mean_g_dl": float(hb.mean()),
               "hb_median_g_dl": float(np.median(hb)), "fold_counts": fold_summary,
               "exact_source_duplicates": 0, "exact_decoded_duplicates": 0,
               "similarity_pairs_owner_cleared": len(pairs), "protected_file_count": len(protected),
               "source": snapshot, "canonical_schema_Hb_units_age_sex_references_prior_manifest": "passed",
               "approved_masks_unchanged_since_ROI_pixel_equality_audit": True,
               "CBC_scope": summary["CBC_verification_scope"], "pregnancy_attestation": label_config["pregnancy_status_source"],
               "independent_test_subjects": 0, "features": 18, "anatomy": "full_approved_nail_plate"}
    dump(output / "dataset_validation.json", dataset)
    return dataset, selected, protected


def coefficients(model: Pipeline, names: tuple[str, ...], fold: int, model_name: str) -> list[dict[str, Any]]:
    scaler, linear = model.named_steps["scale"], model.named_steps["regression"]
    raw_coef = linear.coef_ / scaler.scale_
    raw_intercept = float(linear.intercept_ - raw_coef @ scaler.mean_)
    return [{"outer_fold": fold, "model": model_name, "feature": name,
             "coefficient_g_dl_per_training_SD": float(linear.coef_[i]),
             "coefficient_g_dl_per_original_unit": float(raw_coef[i]),
             "training_mean": float(scaler.mean_[i]), "training_SD": float(scaler.scale_[i]),
             "standardized_intercept_g_dl": float(linear.intercept_), "original_scale_intercept_g_dl": raw_intercept}
            for i, name in enumerate(names)]


def verify_models(output: Path, data: list[dict[str, str]], features: np.ndarray,
                  predictions: dict[str, np.ndarray]) -> dict[str, Any]:
    """Reproduce saved OOF predictions and validate every recorded fitting map."""
    subjects = np.array([r["subject_id"] for r in data])
    hb = np.array([float(r["normalized_hb_g_per_dl"]) for r in data])
    folds = np.array([int(r["outer_fold"]) for r in data])
    lookup = {s: i for i, s in enumerate(subjects)}
    checked_search_fits = 0
    for fold in range(1, 6):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        details = json.loads((output / f"fold_{fold}/selection.json").read_text())
        if set(details["training_subjects"]) != set(subjects[train]) or set(details["evaluation_subjects"]) != set(subjects[test]):
            raise ValueError("Saved outer subject map differs")
        for name in MODELS:
            model = joblib.load(output / f"fold_{fold}/{name}.joblib")
            np.testing.assert_allclose(model.predict(features[test]), predictions[name][test], rtol=0, atol=1e-12)
            if name.startswith("training_"):
                expected = np.mean(hb[train]) if name == "training_mean" else np.median(hb[train])
                np.testing.assert_allclose(predictions[name][test], expected, rtol=0, atol=1e-12)
            else:
                np.testing.assert_allclose(model.named_steps["scale"].mean_, features[train].mean(axis=0), rtol=0, atol=1e-12)
                np.testing.assert_allclose(model.named_steps["scale"].var_, features[train].var(axis=0), rtol=0, atol=1e-12)
                best = min(details["search"][name], key=lambda r: (r["pooled_inner_mae_g_dl"], r["candidate_index"]))
                if details["selected_params"][name] != best["params"]:
                    raise ValueError("Model selection differs from the saved inner MAE search")
                for key, value in best["params"].items():
                    if model.named_steps["regression"].get_params()[key] != value:
                        raise ValueError("Saved model has different selected parameters")
                for candidate in details["search"][name]:
                    pooled_errors = []
                    validation_ids = []
                    for trace in candidate["fits"]:
                        t, v = trace["training_subjects"], trace["validation_subjects"]
                        if set(t) & set(v) or (set(t) | set(v)) != set(subjects[train]) or (set(t) | set(v)) & set(subjects[test]):
                            raise ValueError("Inner/outer subject contamination")
                        ti, vi = [lookup[s] for s in t], [lookup[s] for s in v]
                        np.testing.assert_allclose(trace["scaler_mean"], features[ti].mean(axis=0), rtol=0, atol=1e-12)
                        np.testing.assert_allclose(trace["scaler_variance"], features[ti].var(axis=0), rtol=0, atol=1e-12)
                        err = np.abs(np.array(trace["validation_predictions_g_dl"]) - hb[vi])
                        np.testing.assert_allclose(trace["validation_mae_g_dl"], err.mean(), rtol=0, atol=1e-12)
                        pooled_errors.extend(err.tolist())
                        validation_ids.extend(v)
                        checked_search_fits += 1
                    if len(validation_ids) != len(train) or set(validation_ids) != set(subjects[train]):
                        raise ValueError("Inner OOF coverage incomplete or repeated")
                    np.testing.assert_allclose(candidate["pooled_inner_mae_g_dl"], np.mean(pooled_errors), rtol=0, atol=1e-12)
    return {"saved_outer_models_reproduced": 20, "inner_candidate_fits_scaler_subjects_scores_verified": checked_search_fits,
            "subjects_with_exactly_one_outer_prediction_per_model": len(subjects),
            "outer_Hb_unavailable_to_selection_function": True, "training_only_scaling_and_baselines": True}


def figures(output: Path, hb: np.ndarray, predictions: dict[str, np.ndarray], coefficients_rows: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), MODELS):
        ax.scatter(hb, predictions[name], s=24, alpha=.8)
        ax.plot([5, 19], [5, 19], "--", color="gray")
        ax.set(title=name.replace("_", " "), xlabel="Laboratory Hb (g/dL)", ylabel="OOF predicted Hb (g/dL)", xlim=(5, 19), ylim=(5, 19))
    fig.suptitle("NHB-E1: 114 subjects, internal nested cross-validation")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"predicted_vs_actual.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in MODELS:
        error = predictions[name] - hb
        axes[0].hist(error, bins=np.arange(-7, 9, .5), histtype="step", linewidth=1.7, label=name)
        axes[1].scatter(hb, error, s=18, alpha=.6, label=name)
    axes[0].set(xlabel="OOF prediction minus laboratory Hb (g/dL)", ylabel="Subjects", title="Prediction error distribution")
    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set(xlabel="Laboratory Hb (g/dL)", ylabel="Signed error (g/dL)", title="Error by true Hb")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"prediction_errors.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    for ax, model in zip(axes, ("ridge", "elastic_net")):
        values = np.array([[next(r["coefficient_g_dl_per_training_SD"] for r in coefficients_rows
                                   if r["model"] == model and r["outer_fold"] == fold and r["feature"] == f)
                            for f in color.ROBUST_NAMES] for fold in range(1, 6)])
        positions = np.arange(18)
        ax.barh(positions, values.mean(axis=0), xerr=values.std(axis=0), alpha=.8)
        ax.axvline(0, color="gray", linestyle="--")
        ax.set(title=model.replace("_", " "), xlabel="Hb coefficient per training SD (g/dL)", yticks=positions, yticklabels=color.ROBUST_NAMES)
    axes[0].invert_yaxis()
    fig.suptitle("Fold coefficient mean ± SD; descriptive, not a confidence interval")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"regression_coefficients.{suffix}", dpi=180)
    plt.close(fig)


def research_report(output: Path, result: dict[str, Any], coefficient_rows: list[dict[str, Any]]) -> None:
    """Write aggregate interpretation; patient failures stay in the private ledger."""
    pooled = result["pooled"]
    summary = {}
    for model in ("ridge", "elastic_net"):
        summary[model] = []
        for name in color.ROBUST_NAMES:
            values = np.array([r["coefficient_g_dl_per_training_SD"] for r in coefficient_rows
                               if r["model"] == model and r["feature"] == name])
            summary[model].append({"feature": name, "mean_g_dl_per_training_SD": float(values.mean()),
                                   "SD_across_folds": float(values.std()), "range": [float(values.min()), float(values.max())],
                                   "positive_folds": int((values > 0).sum()), "negative_folds": int((values < 0).sum()),
                                   "nonzero_folds": int((values != 0).sum())})
    dump(output / "coefficient_summary.json", summary)
    lines = ["# NHB-E1 — fingernail color Hb regression", "",
             "Completed owner-approved exploratory regression on 114 subjects using 18 unchanged validated color features. "
             "135 anatomical nail masks are approved; 20 subjects lack Hb and one is outside the existing age policy. "
             "Cohort: 19 anemia / 95 non-anemia, 57 women / 57 men; Hb 5.9–18.4 g/dL. "
             "All 25 similarity pairs (14 cross-fold) are owner-confirmed distinct subjects. No subject was merged or reassigned.", "",
             "## Methods and reproducibility", "",
             "The exact Exp3/Exp4 renderer and robust18 implementation are reused, with recorded AST equivalence and source hashes. "
             "Native TIFF geometry and full approved masks remain unchanged. Effective original DNG preview ICC is used only after "
             "pixel equality; other TIFFs retain their recorded ICC for actual relative-colorimetric conversion to sRGB. "
             "Glare, lunula and distal free edge remain selected; no erosion, nail-bed extraction, enhancement or feature selection. "
             "ICC conversion is not physical color calibration.", "",
             "Five historical subject folds are projected unchanged onto 114 subjects (23/23/22/23/23; anemia 4/4/4/4/3). "
             "Each outer training set has three inner StratifiedGroupKFold partitions (seed 20261014), "
             "with the known scikit-learn 1.7.2 shuffle group-index mapping corrected. "
             "Each candidate fits StandardScaler only on its inner training rows. Pooled inner MAE selects regularization; "
             "selected pipelines refit on outer training only. Outer Hb is unavailable to fitting/selection functions. "
             "Mean and median controls use outer-training Hb only. Every subject receives exactly one outer prediction per approach. "
             "Ridge alpha grid: 0.1/1/10/100; deterministic SVD. Elastic Net alpha: 0.01/0.1/1, l1 ratio: 0.1/0.5/0.9; "
             "cyclic updates, max_iter=20000, tol=1e-4. No convergence warnings were accepted.", "",
             "**These are internal nested cross-validation estimates. There is no untouched Hb test cohort or external test.** "
             "No final all-subject deployment model was fitted. E2–E5 and segmentation were not run.", "",
             "## Pooled out-of-fold results", "",
             "| Approach | MAE (95% conditional CI) | RMSE | Bias, predicted−lab | R² | Sensitivity | Specificity | AUROC |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in MODELS:
        m = pooled[name]
        lo, hi = m["intervals_95"]["mae_g_dl"]
        lines.append(f"| {name} | {m['mae_g_dl']:.4f} ({lo:.4f}–{hi:.4f}) | {m['rmse_g_dl']:.4f} | "
                     f"{m['bias_prediction_minus_lab_g_dl']:+.4f} | {m['r2']:.4f} | {m['sensitivity']:.3f} | "
                     f"{m['specificity']:.3f} | {m['auroc']:.3f} |")
    lines.extend(["", "All Hb errors are g/dL. Full RMSE/bias/AUROC intervals, Wilson sensitivity/specificity intervals, "
                  "confusion counts, per-fold metrics and sex/Hb/anemia subgroups are in metrics.json. "
                  "Anemia is strict predicted Hb <13 for M, <12 for owner-attested non-pregnant F, ages 15–65. "
                  "No cutoff was tuned. Sex is used for the clinical rule/subgroups only, never as a predictor. "
                  "AUROC ranks cutoff−predicted Hb; cross-sex/fold constant-control AUROC can differ from 0.5 without image information.", "",
                  "## Paired MAE comparisons", "", "Negative differences favor the first model; paired subject bootstrap, 2,000 replicates.", "",
                  "| First minus second | MAE difference | Conditional 95% CI |", "| --- | --- | --- |"])
    for name, pair in result["paired_MAE_comparisons"].items():
        lo, hi = pair["interval_95"]
        lines.append(f"| {name} | {pair['mae_first_minus_second_g_dl']:+.4f} | {lo:+.4f} to {hi:+.4f} |")
    best = result["lowest_pooled_MAE_model_descriptive"]
    improved = [n for n in ("ridge", "elastic_net") if all(pooled[n]["mae_g_dl"] < pooled[b]["mae_g_dl"] for b in MODELS[:2])]
    lines.extend(["", f"The lowest observed pooled MAE is **{best}**; this is a descriptive comparison, not an independently selected deployment model.",
                  "Both-control improvement: " + (", ".join(improved) if improved else "neither regression model") + ". "
                  "The primary hypothesis requires improvement over both training-mean and training-median controls. "
                  "A conditional paired interval crossing zero does not establish a stable improvement. "
                  "There is no approved minimum clinically meaningful MAE gain; these data cannot establish clinical utility.", "",
                  "## Selected parameters", "", "| Outer fold | Ridge alpha | Elastic Net alpha | Elastic Net l1 ratio |", "| --- | --- | --- | --- |"])
    for fold, selected in result["selected_hyperparameters_by_outer_fold"].items():
        lines.append(f"| {fold} | {selected['ridge']['alpha']} | {selected['elastic_net']['alpha']} | {selected['elastic_net']['l1_ratio']} |")
    lines.extend(["", "## Failures and coefficient interpretation", "",
                  "| True-Hb subgroup | n | Ridge MAE / bias | Elastic Net MAE / bias |", "| --- | --- | --- | --- |"])
    for group in ("anemia", "non_anemia", "Hb_below_8", "Hb_8_to_below_10", "Hb_10_to_below_12", "Hb_15_or_above"):
        if group in result["subgroups"]:
            g = result["subgroups"][group]
            lines.append(f"| {group} | {g['ridge']['n']} | {g['ridge']['mae_g_dl']:.3f} / {g['ridge']['bias_prediction_minus_lab_g_dl']:+.3f} | "
                         f"{g['elastic_net']['mae_g_dl']:.3f} / {g['elastic_net']['bias_prediction_minus_lab_g_dl']:+.3f} |")
    lines.extend(["", "Inspect positive bias at low Hb and false-negative counts alongside overall MAE. "
                  "Sparse low-Hb subgroups are descriptive and cannot establish severity-specific performance. "
                  "All 456 subject/model residuals and failure flags remain in private_failure_analysis.csv. "
                  "No target, mask or partition was changed after observing failures.", "",
                  "regression_coefficients.csv reports every selected fold coefficient in original units and per training SD; "
                  "coefficient_summary.json records signs, ranges and sparsity across folds. The figure shows fold mean ± SD, not confidence intervals. "
                  "LAB means, medians and quantiles are correlated; coefficient signs/magnitude are conditional on this feature basis and shrinkage. "
                  "They are not causal biomarkers or a post-hoc feature-selection rule.", "",
                  "## Limits and E2 recommendation", "",
                  "114 subjects, only 19 anemia cases, limited low-Hb support, capture/tone-curve variability and naturally white nail structures "
                  "limit signal interpretation. Frozen Sheet laboratory fields/units/provenance are verified, but primary CBC reports, assay details "
                  "and image-to-CBC timing are unavailable. Non-pregnancy is an owner attestation outside the Sheet. "
                  "WHO cutoffs are unadjusted; absent altitude/smoking fields were not guessed. "
                  "2,000 bootstrap resamples condition on saved OOF predictions; regression sampling is unstratified and AUROC sampling fixes class prevalence. "
                  "Intervals exclude model-refit/search, overlapping training sets, repeated-cohort development and laboratory uncertainty. "
                  "Several earlier eyelid experiments used these subjects. No clinical validation or diagnostic readiness is claimed.", "",
                  "A separately authorized E2 can test whether the predefined conservative four-candidate LightGBM L1 grid captures nonlinear "
                  "relationships missed by the linear models. Keep the same 114 subjects, exact 18 features, full-mask color policy, outer/inner maps "
                  "and mean/median/E1 comparators. Assess low-Hb signed error and paired MAE gains, not accuracy alone. "
                  "E1 outcomes must not justify widening E2 search or changing folds/features/cutoffs silently. "
                  "If E1 fails to improve over the median, E2 remains a bounded exploratory nonlinear hypothesis, with limited expected evidence. "
                  "Data acquisition and a new independent cohort are needed before stronger claims. E2 was not run.", "",
                  "## Artifacts", "", "experiment_config.json, reproducibility.json, validated_helper_provenance.json, dataset_validation.json, "
                  "feature_validation.json, rendering_audit.json, outer_subject_folds.csv, fold_*/selection.json, hyperparameter_search.csv, "
                  "20 fold models, private_oof_predictions.csv, metrics.json, coefficient outputs and figures, private failure ledger and verification.json. "
                  "All patient-derived records remain in the ignored private experiment directory. Source and historical fingerprints are verified before/after execution.", ""])
    (output / "report.md").write_text("\n".join(lines))


def run(output: Path, authorization: Path) -> dict[str, Any]:
    started = time.monotonic()
    output = require_private_output(output)
    free = shutil.disk_usage(ROOT).free
    if free < 256 * 2**20:
        raise ValueError("Insufficient free disk space for the bounded E1 artifact budget")
    output.mkdir(parents=True)
    try:
        dataset, data, protected = preflight(output, authorization)
        config = {
            "experiment": "NHB-E1", "status": "OWNER_APPROVED", "date": "2026-10-14",
            "source_design": "docs/experiments/local-nail-hb-design-2026-10-14.md",
            "source_design_sha256_at_adoption": sha256(ROOT / "docs/experiments/local-nail-hb-design-2026-10-14.md"),
            "owner_request_sha256": sha256(authorization), "seed": SEED, "subjects": 114,
            "outer_folds": 5, "inner_folds": 3, "inner_split": "StratifiedGroupKFold; subject groups; anemia strata; corrected seeded group-index mapping",
            "splitter_implementation_correction": "sklearn 1.7.2 upstream #32478; bijective inverse seeded group permutation plus shuffle=False; same intended SGKF greedy algorithm and seed",
            "splitter_issue_url": "https://github.com/scikit-learn/scikit-learn/issues/32478",
            "prior_attempt": "2026-10-14_v1 stopped at outer fold 2 before its fitting: inner validation lacked anemia; artifacts preserved; no v1 metrics used for selection",
            "outer_folds_sha256": sha256(output / "outer_subject_folds.csv"),
            "selection": "pooled inner OOF MAE; exact ties follow candidate order",
            "feature_names": list(color.ROBUST_NAMES), "feature_definitions": feature_definitions(),
            "feature_definition_source": color.FEATURE_DEFINITIONS["robust"],
            "preprocessing": color.PREPROCESSING, "active_color_policy": "B",
            "anatomy": "full approved native nail plate; includes lunula and distal white free edge",
            "glare": "retained", "erosion": False, "nail_bed_extraction": False,
            "predictor_metadata_columns": [], "target_scaling": False,
            "models": list(MODELS), "ridge_grid": RIDGE_GRID, "ridge_solver": "svd",
            "elastic_net_grid": ELASTIC_GRID, "elastic_net_max_iter": 20000,
            "elastic_net_tol": 1e-4, "elastic_net_selection": "cyclic",
            "scaler": "StandardScaler fit separately on each inner/outer training partition",
            "bootstrap_replicates": 2000, "cutoffs": {"M": 13.0, "F_owner_attested_nonpregnant": 12.0},
            "strict_less_than": True, "evaluation_scope": "internal development CV; no independent test",
            "not_run": ["E2", "E3", "E4", "E5", "segmentation", "fixed_Ridge_anchor", "six_feature_control", "ablations"],
        }
        dump(output / "experiment_config.json", config)
        code_paths = [ROOT / "src/local_nail_hb_e1.py", ROOT / "src/local_nail_hb_evaluation.py", ROOT / "src/local_color_features.py",
                      ROOT / "src/local_eyelid_classifier.py", ROOT / "src/local_eyelid_validation.py", ROOT / "src/local_eyelid_readiness.py",
                      ROOT / "src/local_annotation_manifest.py", ROOT / "src/local_who2024_cohort.py", ROOT / "tests/test_local_nail_hb_e1.py"]
        code_hashes = {str(p): sha256(p) for p in code_paths}
        (output / "source_snapshot").mkdir()
        for path in code_paths:
            shutil.copy2(path, output / "source_snapshot" / path.name)
        for origin in ORIGINS:
            shutil.copy2(origin, output / "source_snapshot" / ("historical_" + origin.name))
        environment = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                       "packages": {n: importlib.metadata.version(n) for n in ("numpy", "scikit-learn", "scipy", "joblib", "pillow", "tifffile", "matplotlib", "opencv-python")},
                       "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                       "git_status_before": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                       "code_sha256": code_hashes, "free_disk_bytes_before": free,
                       "timestamp": datetime.now(ZoneInfo("Asia/Manila")).isoformat(), "fit_execution": "serial CPU"}
        dump(output / "reproducibility.json", environment)
        collected, rendering = [], []
        for i, row in enumerate(data, 1):
            _, managed, mask, evidence = color.render_pair(ROOT, row)
            collected.append(color.color_features(managed, mask)["robust"])
            rendering.append({"subject_id": row["subject_id"], **evidence})
            if i % 20 == 0:
                print(f"Extracted {i}/114 native managed robust18 nail inputs", flush=True)
        features = feature_matrix(np.array(collected), list(color.ROBUST_NAMES))
        subjects = np.array([r["subject_id"] for r in data])
        hb = np.array([float(r["normalized_hb_g_per_dl"]) for r in data])
        labels = np.array([int(r["derived_anemia_label"]) for r in data])
        folds = np.array([int(r["outer_fold"]) for r in data])
        sex = np.array([r["sex"] for r in data])
        np.testing.assert_array_equal(labels, (hb < clinical_cutoffs(sex)).astype(int))
        np.savez_compressed(output / "features.npz", subjects=subjects, features=features,
                            feature_names=np.array(color.ROBUST_NAMES), hb_g_dl=hb, labels=labels, folds=folds, sex=sex)
        dump(output / "rendering_audit.json", rendering)
        dump(output / "feature_validation.json", {"shape": list(features.shape), "dtype": str(features.dtype),
             "finite": True, "exact_validated_helper_AST": True, "selected_feature_set": "robust18_only",
             "learned_global_preprocessing": False, "mask_geometry": "unchanged native full approved anatomy",
             "color_policy_counts": dict(Counter(r["color_policy"] for r in rendering)),
             "input_profile_counts": dict(Counter(r["input_profile"] for r in rendering)),
             "constant_columns": [color.ROBUST_NAMES[i] for i in np.flatnonzero(features.var(axis=0) == 0)],
             "features_npz_sha256": sha256(output / "features.npz")})
        predictions = {name: np.full(len(hb), np.nan) for name in MODELS}
        coefficient_rows, search_rows, selections, fold_metrics = [], [], {}, {}
        for fold in range(1, 6):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            if set(subjects[train]) & set(subjects[test]):
                raise ValueError("Outer subject leakage")
            fitted, predicted, details = fit_outer_fold(features[train], hb[train], labels[train], subjects[train], features[test])
            directory = output / f"fold_{fold}"
            directory.mkdir()
            details.update(training_subjects=subjects[train].tolist(), evaluation_subjects=subjects[test].tolist())
            dump(directory / "selection.json", details)
            selections[str(fold)] = details["selected_params"]
            for name in MODELS:
                joblib.dump(fitted[name], directory / f"{name}.joblib")
                predictions[name][test] = predicted[name]
                if name in ("ridge", "elastic_net"):
                    coefficient_rows.extend(coefficients(fitted[name], color.ROBUST_NAMES, fold, name))
                    search_rows.extend({"outer_fold": fold, "model": name, "candidate_index": r["candidate_index"],
                                        "params_json": json.dumps(r["params"], sort_keys=True), "pooled_inner_mae_g_dl": r["pooled_inner_mae_g_dl"],
                                        "selected": r["params"] == details["selected_params"][name]} for r in details["search"][name])
            fold_metrics[str(fold)] = {name: evaluate(hb[test], predictions[name][test], sex[test]) for name in MODELS}
            print(f"Completed outer fold {fold}: {len(train)} training / {len(test)} evaluation subjects; selected {details['selected_params']}", flush=True)
        if any(not np.isfinite(p).all() for p in predictions.values()):
            raise ValueError("Incomplete outer OOF predictions")
        np.savez_compressed(output / "predictions.npz", subjects=subjects, **predictions)
        records = [{"subject_id": sid, "outer_fold": int(folds[i]), "lab_hb_g_dl": float(hb[i]), "sex_for_cutoff_only": sex[i],
                    "observed_anemia": int(labels[i]), **{f"{n}_prediction_g_dl": float(predictions[n][i]) for n in MODELS},
                    **{f"{n}_signed_error_g_dl": float(predictions[n][i] - hb[i]) for n in MODELS}}
                   for i, sid in enumerate(subjects)]
        write_csv(output / "private_oof_predictions.csv", records, list(records[0]))
        write_csv(output / "regression_coefficients.csv", coefficient_rows, list(coefficient_rows[0]))
        write_csv(output / "hyperparameter_search.csv", search_rows, list(search_rows[0]))
        dump(output / "selected_hyperparameters.json", selections)
        print("Calculating pooled metrics and conditional subject intervals", flush=True)
        pooled = {name: evaluate(hb, predictions[name], sex, with_intervals=True) for name in MODELS}
        paired = {f"{a}_minus_{b}": paired_mae(hb, predictions[a], predictions[b])
                  for a, b in (("ridge", "training_mean"), ("ridge", "training_median"),
                               ("elastic_net", "training_mean"), ("elastic_net", "training_median"),
                               ("ridge", "elastic_net"), ("training_mean", "training_median"))}
        subgroups = {}
        selections_subgroup = {"anemia": labels == 1, "non_anemia": labels == 0,
                               "Hb_below_8": hb < 8, "Hb_8_to_below_10": (hb >= 8) & (hb < 10),
                               "Hb_10_to_below_12": (hb >= 10) & (hb < 12), "Hb_12_to_below_13": (hb >= 12) & (hb < 13),
                               "Hb_13_to_below_15": (hb >= 13) & (hb < 15), "Hb_15_or_above": hb >= 15,
                               "female": sex == "F", "male": sex == "M"}
        for group, idx in selections_subgroup.items():
            if idx.any():
                subgroups[group] = {name: evaluate(hb[idx], p[idx], sex[idx]) for name, p in predictions.items()}
        failure_rows = []
        for i, sid in enumerate(subjects):
            for name in MODELS:
                error = float(predictions[name][i] - hb[i])
                predicted_anemia = bool(predictions[name][i] < clinical_cutoffs(sex)[i])
                failure_rows.append({"subject_id": sid, "outer_fold": int(folds[i]), "model": name,
                                     "lab_hb_g_dl": float(hb[i]), "predicted_hb_g_dl": float(predictions[name][i]),
                                     "signed_error_g_dl": error, "absolute_error_g_dl": abs(error),
                                     "low_hb_below_10": bool(hb[i] < 10), "false_negative": bool(labels[i] == 1 and not predicted_anemia),
                                     "false_positive": bool(labels[i] == 0 and predicted_anemia),
                                     "source_mask_profile_integrity": "passed"})
        failure_rows.sort(key=lambda r: r["absolute_error_g_dl"], reverse=True)
        write_csv(output / "private_failure_analysis.csv", failure_rows, list(failure_rows[0]))
        result = {"experiment": "NHB-E1", "evaluation_scope": "internal nested five-fold subject CV; no independent test",
                  "primary_metric": "pooled OOF MAE g/dL", "pooled": pooled, "per_fold": fold_metrics,
                  "paired_MAE_comparisons": paired, "subgroups": subgroups,
                  "lowest_pooled_MAE_model_descriptive": min(pooled, key=lambda n: pooled[n]["mae_g_dl"]),
                  "best_regression_model_descriptive": min(("ridge", "elastic_net"), key=lambda n: pooled[n]["mae_g_dl"]),
                  "selected_hyperparameters_by_outer_fold": selections}
        dump(output / "metrics.json", result)
        figures(output, hb, predictions, coefficient_rows)
        research_report(output, result, coefficient_rows)
        verification = verify_models(output, data, features, predictions)
        verification.update({"status": "PASS", "protected_files_unchanged": verify_hashes(protected),
                             "experiment_code_hashes_unchanged": verify_hashes(code_hashes), "no_full_cohort_deployment_fit": True,
                             "no_annotation_or_historical_output_changes": True,
                             "elapsed_seconds": round(time.monotonic() - started, 3),
                             "free_disk_bytes_after": shutil.disk_usage(ROOT).free,
                             "artifact_bytes_before_final_report": sum(p.stat().st_size for p in output.rglob("*") if p.is_file())})
        dump(output / "verification.json", verification)
        print(json.dumps({"status": "COMPLETE", "pooled": {n: {k: pooled[n][k] for k in ("mae_g_dl", "rmse_g_dl", "bias_prediction_minus_lab_g_dl")} for n in MODELS},
                          "verification": verification}, indent=2), flush=True)
        return result
    except Exception as error:
        dump(output / "BLOCKED.json", {"status": "BLOCKED", "error_type": type(error).__name__, "reason": str(error),
                                       "historical_artifacts_preserved": True, "continue_other_experiments": False})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--owner-request", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.owner_request)


if __name__ == "__main__":
    main()
