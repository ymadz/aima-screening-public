"""Replay the original-rendering E4 representative on held-out eyelid images."""
from __future__ import annotations

import ast
import csv
import hashlib
import importlib
import json
from pathlib import Path
from typing import Callable

import cv2
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from shared import DESIGN, METADATA_SHA, ROOT, Site, apply, assert_replay, patient_seed, score_site
from src.local_color_features import color_features
from src.local_eyelid_validation import load_manual_pair, validate_eyelid_link

CANDIDATE = "A_robust_lgb_balanced"
HISTORICAL_HOME = ROOT / "experiments/eyelid/e4"
ANNOTATIONS = ROOT / "data/raw/local/annotations/manifests"
SOURCE_PATH = Path("src/eyelid_color_models.py")
INPUT_FIELDS = {
    "source_image_path": "original_source_sha256",
    "annotation_image_path": "annotation_image_sha256",
    "roi_path": "roi_sha256",
    "mask_path": "mask_sha256",
}
EvidenceGate = Callable[..., Path]


def _checked_source(
    gate: EvidenceGate, path: Path, provenance: dict[str, str],
) -> Path:
    return gate(HISTORICAL_HOME / "source_snapshot" / path, provenance[str(path)])


def _function_node(path: Path, function: str) -> str:
    return next(ast.dump(node) for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == function)


def _source_model_module(gate: EvidenceGate, manifest: dict) -> None:
    """Resolve the checkpoint's column transformer to its sealed implementation."""
    import src

    provenance = {item["git_path"]: item["sha256"] for item in manifest["source_provenance"]["files"]}
    model_source = _checked_source(gate, SOURCE_PATH, provenance)
    parity = [
        ("color_features", "local_color_features.py", "eyelid_color_data.py"),
        ("extract_masked_lab", "local_eyelid_classifier.py", "local_eyelid_classifier.py"),
        ("validate_arrays", "local_eyelid_validation.py", "local_eyelid_validation.py"),
        ("load_manual_pair", "local_eyelid_validation.py", "local_eyelid_validation.py"),
    ]
    for name, current, original in parity:
        current_path = gate(ROOT / "src" / current)
        original_path = _checked_source(gate, Path("src") / original, provenance)
        if _function_node(current_path, name) != _function_node(original_path, name):
            raise ValueError(f"E4 feature or rendering implementation changed: {name}")
    if str(model_source.parent) not in src.__path__:
        src.__path__.append(str(model_source.parent))
    loaded = importlib.import_module("src.eyelid_color_models")
    if Path(loaded.__file__).resolve() != model_source:
        raise ValueError("E4 checkpoint transformer resolved to an unexpected source")


def _index(rows: list[dict], modality: str = "eyelid") -> dict[str, dict]:
    chosen = [row for row in rows if row.get("modality", modality) == modality]
    indexed = {row["subject_id"]: row for row in chosen}
    if len(chosen) != len(indexed):
        raise ValueError("Duplicate subject in E4 input, fold or approval evidence")
    return indexed


def _predict(model: Pipeline, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


def load(gate: EvidenceGate) -> Site:
    """Hash sealed inputs, reproduce features, and compare saved-model predictions."""
    manifest = json.loads(gate(HISTORICAL_HOME / "manifest.json").read_text())
    _source_model_module(gate, manifest)
    bundle = ROOT / manifest["artifact_root"]
    (ledger_ref,) = manifest["hash_manifests"]
    ledger = json.loads(gate(ROOT / ledger_ref["path"], ledger_ref["sha256"]).read_text())

    def sealed(name: str) -> Path:
        return gate(bundle / name, ledger[name])

    config = json.loads(sealed("experiment_config.json").read_text())
    cutoff = config["design"]["fixed_threshold"]
    if cutoff != 0.5 or config["canonical_source_snapshot_before_read"]["sha256"] != METADATA_SHA:
        raise ValueError("Original E4 cutoff or metadata provenance differs")
    with np.load(sealed("features.npz"), allow_pickle=False) as data:
        subjects, labels, folds, saved_features = (
            data[name].copy() for name in ("subjects", "labels", "folds", "A_robust")
        )
    with np.load(sealed("candidate_predictions.npz"), allow_pickle=False) as data:
        scores = data[CANDIDATE].copy()
    with sealed("subject_folds.csv").open(newline="") as handle:
        assignments = _index(list(csv.DictReader(handle)))
    historical = _index(json.loads(sealed("diagnostics/fresh_verified_inputs.json").read_text()))
    rendering = _index(json.loads(sealed("rendering_audit_private.json").read_text()))
    with gate(ANNOTATIONS / "annotation_manifest.csv").open(newline="") as handle:
        current = _index(list(csv.DictReader(handle)))
    with gate(ANNOTATIONS / "anatomical_review_register.csv").open(newline="") as handle:
        reviews = _index(list(csv.DictReader(handle)))
    if (len(set(subjects)) != len(subjects) or set(folds) != set(range(1, 6))
            or set(subjects) != assignments.keys() or set(subjects) != historical.keys()
            or set(subjects) != rendering.keys()
            or [len(labels), int(labels.sum()), int((labels == 0).sum())] != DESIGN["cohorts"]["eyelid"]):
        raise ValueError("Original E4 cohort or five-fold partition differs")

    cv2.setNumThreads(1)
    features = np.empty_like(saved_features)
    native = []
    for i, sid in enumerate(subjects):
        original = historical[sid]
        annotation = current[sid]
        review = reviews[sid]
        validate_eyelid_link(annotation, review, {
            "subject_id": sid, "raw_eyelid_file": original["original_image_filename"],
        }, METADATA_SHA)
        if (int(assignments[sid]["label"]) != labels[i] or int(assignments[sid]["fold"]) != folds[i]
                or int(original["derived_anemia_label"]) != labels[i]
                or original["metadata_source_sha256"] != METADATA_SHA
                or original["annotation_status"] != "approved" or original["reviewed_status"] != "approved"):
            raise ValueError(f"E4 original label, fold or approval differs at input index {i}")
        for field, hash_key in INPUT_FIELDS.items():
            if annotation[field] != original[field] or annotation[hash_key] != original[hash_key]:
                raise ValueError(f"E4 original image/ROI lineage differs at input index {i}: {field}")
            gate(ROOT / original[field], original[hash_key])
        rgb, mask = load_manual_pair(ROOT / original["annotation_image_path"], ROOT / original["mask_path"])
        if hashlib.sha256(rgb.tobytes()).hexdigest() != rendering[sid]["raw_decoded_sha256"]:
            raise ValueError(f"E4 decoded storage-RGB differs at input index {i}")
        features[i] = color_features(rgb, mask)["robust"]
        yy, xx = np.where(mask > 0)
        crop = np.s_[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        native_rgb, native_mask = rgb[crop].copy(), mask[crop].copy()
        np.testing.assert_array_equal(color_features(native_rgb, native_mask)["robust"], features[i])
        native.append((native_rgb, native_mask))
    np.testing.assert_array_equal(features, saved_features)

    models = []
    for fold in range(1, 6):
        held_out = folds == fold
        record = json.loads(sealed(f"fold_{fold}/selection.json").read_text())
        if (record["training_subjects"] != subjects[~held_out].tolist()
                or record["validation_subjects"] != subjects[held_out].tolist()
                or record["training_labels"] != labels[~held_out].tolist()):
            raise ValueError(f"E4 model training or held-out scope changed for fold {fold}")
        model = joblib.load(sealed(f"fold_{fold}/{CANDIDATE}/outer.joblib"))
        classifier = model.named_steps["classifier"]
        params = classifier.get_params()
        settings = {**config["design"]["lightgbm_parameters"], "class_weight": "balanced"}
        if (list(model.named_steps) != ["columns", "classifier"]
                or any(params.get(name) != expected for name, expected in settings.items())
                or list(model.named_steps["columns"].names) != config["feature_names"]["robust"]
                or classifier.classes_.tolist() != [0, 1]):
            raise ValueError(f"Saved E4 feature schema or LightGBM settings differ for fold {fold}")
        models.append(model)

    thresholds = np.full(len(labels), cutoff)
    receipt = {
        "status": "PASS",
        "mode": "saved-model replay from fresh held-out image features",
        "candidate": CANDIDATE,
        "fixed_threshold": cutoff,
        "subject_count": len(labels),
        "anemia_count": int(labels.sum()),
        "outer_folds": len(models),
        "fresh_feature_max_abs_error": float(np.max(np.abs(features - saved_features))),
        "clean_crop_feature_parity": True,
        "decisions_identical": True,
    }
    site = Site(subjects, labels, folds, features, saved_features, scores, thresholds,
                models, _predict, native, receipt)
    tolerance = DESIGN["clean_score_tolerance"]["eyelid"]
    receipt["cached_score_max_abs_error"] = assert_replay(score_site(site, saved_features),
                                                        scores, thresholds, tolerance)
    receipt["fresh_score_max_abs_error"] = assert_replay(score_site(site, features),
                                                       scores, thresholds, tolerance)
    return site


def degrade(site: Site, kind: str, amount: float | int, seed: int | None) -> np.ndarray:
    """Degrade original native RGB within the unchanged cropped anatomical mask."""
    vectors = np.empty_like(site.features)
    for i, (sid, (raw, mask)) in enumerate(zip(site.subjects, site.payload, strict=True)):
        applied_amount = amount * max(mask.shape) / 224 if kind == "blur" else amount
        stream = patient_seed(seed, sid, DESIGN["noise_streams"]["eyelid"], kind) if seed is not None else None
        degraded = apply(raw.astype(np.float32) / 255, mask, kind, applied_amount, stream)
        vectors[i] = color_features(np.rint(degraded * 255).astype(np.uint8), mask)["robust"]
    return vectors
