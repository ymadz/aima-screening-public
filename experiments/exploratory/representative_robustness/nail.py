"""Reconstruct reviewed nail inputs and execute the original saved A0/S2 heads."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from PIL import Image
import torch
from torchvision.models import mobilenet_v3_small

from shared import ROOT, Site, apply, assert_replay, patient_seed


NAUG = ROOT / "data/processed/image_augmentation_2026-10-28_v1"
CONDITION = NAUG / "conditions/nail_A0_S2_20261028"
NOISE = ROOT / "data/processed/noise_robustness_2026-11-06_v1/study_nail_v2"
ANNOTATIONS = ROOT / "data/raw/local/annotations"
REVIEWS = ANNOTATIONS / "reviews/central_60pct_2026-10-22_v1"
WEIGHTS_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
Gate = Callable[..., Path]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _array_sha(values: np.ndarray) -> str:
    return hashlib.sha256(values.tobytes()).hexdigest()


def _ledger(gate: Gate, experiment_manifest: Path, artifact_ledger: Path) -> dict:
    manifest = _read_json(gate(experiment_manifest))
    relative = artifact_ledger.relative_to(ROOT).as_posix()
    expected = next(item["sha256"] for item in manifest["hash_manifests"]
                    if item["path"] == relative)
    return _read_json(gate(artifact_ledger, expected))


def _saved_file(path: Path, base: Path, ledger: dict, gate: Gate) -> Path:
    expected = ledger[path.relative_to(base).as_posix()]
    return gate(path, expected["sha256"] if isinstance(expected, dict) else expected)


def _normalize(rgb: np.ndarray) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return ((rgb - mean) / std).transpose(0, 3, 1, 2).copy()


def _network(gate: Gate) -> torch.nn.Module:
    checkpoint = gate(Path.home() / ".cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth",
                      WEIGHTS_SHA256)
    source = mobilenet_v3_small(weights=None)
    source.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return torch.nn.Sequential(source.features, source.avgpool, torch.nn.Flatten(1)).eval().requires_grad_(False)


def _embed(network: torch.nn.Module, rgb: np.ndarray) -> np.ndarray:
    tensors = torch.from_numpy(_normalize(rgb))
    with torch.inference_mode():
        features = np.concatenate([network(batch).numpy() for batch in tensors.split(16)])
    if features.shape != (len(rgb), 576) or not np.isfinite(features).all():
        raise ValueError("Invalid frozen nail embedding")
    return features.astype(np.float64)


def _predict(model: dict, features: np.ndarray) -> np.ndarray:
    projected = model["pca"].transform(model["embedding_scaler"].transform(features))
    return model["classifier"].predict_proba(model["scaler"].transform(projected))[:, 1]


def _fresh_canvases(subjects: np.ndarray, folds: np.ndarray, saved_rgb: np.ndarray,
                    saved_masks: np.ndarray, gate: Gate, ledger: dict) -> tuple[np.ndarray, np.ndarray]:
    """Use the exact native ICC path, reviewed central polygons and historical canvas."""
    def saved(path: str) -> Path:
        return _saved_file(NAUG / path, NAUG, ledger, gate)

    inventory = {Path(row["path"]).resolve(): row["sha256"]
                 for row in _read_json(saved("audit/input_source_inventory.json"))}
    provenance = {row["subject_id"]: row for row in _read_json(saved("audit/input_provenance_private.json"))
                  if row["site"] == "nail"}
    if set(provenance) != set(subjects):
        raise ValueError("Frozen nail input provenance has different participants")

    def source(path: Path, expected: str | None = None) -> Path:
        recorded_hash = inventory.get(path.resolve())
        if recorded_hash is None or (expected is not None and recorded_hash != expected):
            raise ValueError(f"Nail input differs from its frozen inventory: {path}")
        return gate(path, recorded_hash)

    candidate_path = source(REVIEWS / "candidate_manifest.json")
    candidates = {row["subject_id"]: row for row in _read_json(candidate_path)["items"]}
    anatomy = {row["subject_id"]: row for row in
               _read_csv(source(ANNOTATIONS / "manifests/annotation_manifest.csv"))
               if row["modality"] == "nail"}
    review_register = {row["subject_id"]: row for row in
                       _read_csv(source(ANNOTATIONS / "manifests/anatomical_review_register.csv"))
                       if row["modality"] == "nail"}

    # Execute only the established geometry module. Its CLI and the augmentation
    # training entry point are unnecessary to the saved-model evaluation.
    canvas_path = saved("augmentation.py")
    geometry: dict = {}
    exec(compile(canvas_path.read_text(encoding="utf-8"), str(canvas_path), "exec"), geometry)
    from src.central_nail_roi_review import verify_export
    from src.local_color_features import local_pixels

    canvases = np.empty_like(saved_rgb)
    masks = np.empty_like(saved_masks)
    for i, sid in enumerate(subjects):
        row, item, approved = anatomy[sid], candidates[sid], review_register[sid]
        previous = provenance[sid]
        if (row["annotation_status"] != "approved" or row["reviewed_status"] != "approved"
                or approved["review_status"] != "approved" or not approved["reviewer"]
                or item["historical_outer_fold"] != int(folds[i])
                or previous["fold"] != int(folds[i])
                or previous["source"] != row["source_image_path"]
                or previous["source_sha256"] != row["original_source_sha256"]
                or previous["anatomical_mask_sha256"] != row["mask_sha256"]):
            raise ValueError(f"Nail approval, source or fold linkage differs: {sid}")
        for field, key, historical_field, historical_key in (
            ("source_image_path", "original_source_sha256", "source_image_path", "source_image_sha256"),
            ("annotation_image_path", "annotation_image_sha256", "annotation_image_path", "annotation_image_sha256"),
            ("mask_path", "mask_sha256", "full_nail_mask_path", "full_nail_mask_sha256"),
            ("roi_path", "roi_sha256", "full_nail_roi_path", "full_nail_roi_sha256"),
        ):
            if (row[field] != item[historical_field] or row[key] != item[historical_key]
                    or (key in approved and approved[key] != row[key])):
                raise ValueError(f"Nail anatomy does not match central review: {sid} {key}")
            source(ROOT / row[field], row[key])
        revisions = sorted((REVIEWS / "reviewer_a/revisions").glob(f"{sid}_*.json"))
        if not revisions:
            raise ValueError(f"Nail participant lacks a completed central review: {sid}")
        revision_path = source(revisions[-1])
        revision = _read_json(revision_path)
        if (revision["subject_id"] != sid or revision["reviewer"] != "reviewer_a"
                or revision["review"]["status"] not in {"accepted_unchanged", "corrected"}
                or any(revision[key] != item[key] for key in ("source_image_sha256", "annotation_image_sha256",
                       "full_nail_mask_sha256", "full_nail_roi_sha256"))):
            raise ValueError(f"Nail central review lineage differs: {sid}")
        exports = revision_path.with_suffix(".exports")
        if revision["exports"]["directory"] != exports.name:
            raise ValueError(f"Nail central review has inconsistent exports: {sid}")
        roi_path = source(exports / "reviewed.roi", revision["exports"]["reviewed.roi"])
        mask_path = source(exports / "reviewed_mask.png", revision["exports"]["reviewed_mask.png"])
        verify_export(roi_path, mask_path, revision["review"]["points"], item["width"], item["height"])
        with Image.open(mask_path) as mask_file:
            selected = np.asarray(mask_file)
        rgb, full_mask, rendering = local_pixels(ROOT, row)
        if (_array_sha(selected) != previous["selected_mask_sha256"]
                or np.any((selected > 0) & (full_mask == 0)) or rendering != previous["rendering"]):
            raise ValueError(f"Nail input rendering or reviewed central mask differs: {sid}")
        image, mask = geometry["canvas"](rgb, selected)
        if _array_sha(image) != previous["tensor_sha256"]:
            raise ValueError(f"Fresh nail A0 canvas differs from its original hash: {sid}")
        np.testing.assert_array_equal(image, saved_rgb[i])
        np.testing.assert_array_equal(mask, saved_masks[i])
        canvases[i], masks[i] = image, mask
    return canvases, masks


def load(gate: Gate) -> Site:
    """Recreate every clean nail canvas and replay five original saved estimators."""
    ledger = _ledger(gate, ROOT / "experiments/nail/n_aug/manifest.json", NAUG / "bundle_hashes.json")

    def saved(path: Path) -> Path:
        return _saved_file(path, NAUG, ledger, gate)

    with np.load(saved(NAUG / "nail_inputs_private.npz"), allow_pickle=False) as data:
        subjects, labels, folds, saved_rgb, saved_masks = (
            data[name] for name in ("subjects", "labels", "folds", "rgb", "masks"))
    with np.load(saved(CONDITION / "predictions_private.npz"), allow_pickle=False) as stored:
        for name, values in zip(("subjects", "labels", "folds"), (subjects, labels, folds)):
            np.testing.assert_array_equal(stored[name], values)
        scores, thresholds = stored["score"], stored["threshold"]
        np.testing.assert_array_equal(stored["decision"], scores >= thresholds)
    if len(subjects) != 113 or len(set(subjects)) != len(subjects) or int(labels.sum()) != 18:
        raise ValueError("Original85 nail participant scope differs")

    # Verify source hashes recorded for the threshold rule and color path.
    manifest = _read_json(gate(ROOT / "experiments/nail/n_aug/manifest.json"))
    code_pins = {item["path"]: item["sha256"] for item in manifest["source_provenance"]["files"]}
    for name in ("src/local_color_features.py", "src/multimodal_fusion_sensitivity.py"):
        gate(ROOT / name, code_pins[name])
    from src.multimodal_fusion_sensitivity import choose_cutoff

    scopes = _read_json(saved(CONDITION / "scopes_private.json"))
    originals = np.load(saved(NAUG / "feature_cache/nail_original.npy"), allow_pickle=False)
    models = []
    cached_scores = np.full(len(subjects), np.nan)
    for fold, scope in enumerate(scopes, 1):
        test = folds == fold
        train_ids = subjects[~test].tolist()
        if (scope["fold"] != fold or scope["train_subjects"] != train_ids
                or scope["held_out_subjects"] != subjects[test].tolist()
                or not scope["original_only_inference"]
                or scope["training_view_features_sha256"] is not None
                or scope["training_original_features_sha256"] != _array_sha(originals[~test])):
            raise ValueError(f"Original85 nail outer-fold scope differs: fold {fold}")
        seen = []
        for inner in scope["inner"]:
            training, held = set(inner["train_subjects"]), set(inner["held_out_subjects"])
            if (training & held or training | held != set(train_ids)
                    or inner["preprocessing_independent_patients"] != len(training)):
                raise ValueError(f"Original85 nail inner-fold scope differs: fold {fold}")
            seen.extend(inner["held_out_subjects"])
        if len(scope["inner"]) != 3 or sorted(seen) != sorted(train_ids):
            raise ValueError(f"Original85 nail inner folds lack unique held-out coverage: fold {fold}")
        verified = choose_cutoff(labels[~test], np.asarray(scope["inner_oof_scores"]),
                                 minimum_specificity=0.85, maximum_referral=1.0)
        if verified != scope["primary_cutoff"]:
            raise ValueError(f"Original85 nail inner cutoff differs: fold {fold}")
        np.testing.assert_array_equal(thresholds[test], np.full(int(test.sum()), verified["threshold"]))
        model = joblib.load(saved(CONDITION / f"fold_{fold}.joblib"))
        if (model["embedding_scaler"].n_samples_seen_ != len(train_ids)
                or model["pca"].n_samples_ != len(train_ids)
                or model["pca"].n_components_ != 8
                or model["scaler"].n_samples_seen_ != len(train_ids)
                or model["classifier"].C != 0.1):
            raise ValueError(f"Original85 nail saved head differs: fold {fold}")
        cached_scores[test] = _predict(model, originals[test])
        models.append(model)
    cached_error = assert_replay(cached_scores, scores, thresholds, 1e-12)
    rgb, masks = _fresh_canvases(subjects, folds, saved_rgb, saved_masks, gate, ledger)
    network = _network(gate)
    features = _embed(network, rgb)
    np.testing.assert_allclose(features, originals, atol=1e-5, rtol=0)
    clean_scores = np.full(len(subjects), np.nan)
    for fold, model in enumerate(models, 1):
        test = folds == fold
        clean_scores[test] = _predict(model, features[test])
    fresh_error = assert_replay(clean_scores, scores, thresholds, 1e-6)
    receipt = {
        "mode": "saved_model_replay",
        "fresh_native_canvases": len(subjects),
        "clean_embedding_max_abs_error": float(np.max(np.abs(features - originals))),
        "fresh_score_max_abs_error": fresh_error,
        "cached_score_max_abs_error": cached_error,
        "clean_decisions_identical": True,
        "reviewed_central_masks_and_a0_canvases_identical": True,
        "outer_and_inner_scopes_verified": True,
        "original85_fold_cutoffs_rederived_from_saved_inner_scores": [
            scope["primary_cutoff"]["threshold"] for scope in scopes],
    }
    return Site(subjects, labels, folds, features, originals, scores, thresholds, models, _predict,
                {"rgb": rgb, "masks": masks, "network": network}, receipt)


def degrade(site: Site, kind: str, amount: float | int, seed: int | None) -> np.ndarray:
    """Stress only reviewed tissue in the original RGB canvas before normalization."""
    rgb, masks = site.payload["rgb"], site.payload["masks"]
    modified = np.empty_like(rgb)
    for i, sid in enumerate(site.subjects):
        stable_seed = patient_seed(seed, str(sid), "cnn", kind) if kind == "gaussian" else None
        modified[i] = apply(rgb[i], masks[i], kind, amount, stable_seed)
    return _embed(site.payload["network"], modified)


def historical(gate: Gate, kind: str, level_index: int, seed: int | None) -> dict[str, np.ndarray]:
    """Read the independently registered saved-head comparator after fresh inference."""
    ledger = _ledger(gate, ROOT / "experiments/exploratory/noise_robustness/manifest.json",
                     NOISE / "bundle_hashes.json")
    filename = "clean" if kind == "clean" else f"{kind}_l{level_index}_s{seed or 20261206}"
    path = NOISE / "nail/experiment_a_original_models" / f"{filename}.npz"
    with np.load(_saved_file(path, NOISE, ledger, gate), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}
