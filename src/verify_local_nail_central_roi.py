"""Read-only replay and integrity verifier for the private central ROI bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from .local_nail_central_roi_experiment import DEFAULT_OUTPUT, summarize_predictions


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify(bundle: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    """Verify bundle hashes, exact E1 parity and saved outer-model predictions."""
    manifest = json.loads((bundle / "checksum_manifest.json").read_text())
    files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()
             and p.name != "checksum_manifest.json"}
    if files != set(manifest):
        raise ValueError("Checksum manifest membership differs from bundle files")
    for relative, expected in manifest.items():
        if digest(bundle / relative) != expected:
            raise ValueError("Central ROI bundle checksum mismatch")

    reference = np.load(bundle / "e1_reference.npz", allow_pickle=False)
    features = np.load(bundle / "features_by_roi.npz", allow_pickle=False)
    saved = np.load(bundle / "oof_predictions.npz", allow_pickle=False)
    subjects = reference["subjects"]
    folds = reference["folds"]
    hb, labels, sex = reference["hb_g_dl"], reference["labels"], reference["sex"]
    if not np.array_equal(subjects, features["subjects"]) or not np.array_equal(subjects, saved["subjects"]):
        raise ValueError("Subject ordering differs across experiment artifacts")
    if not np.array_equal(folds, saved["folds"]) or not np.array_equal(hb, saved["hb_g_dl"]):
        raise ValueError("Fold or Hb labels differ across experiment artifacts")
    if not np.array_equal(features["full_plate"], reference["full_plate_features"]):
        raise ValueError("Full-mask features do not exactly reproduce E1")
    if not np.isfinite(features["central_rectangle"]).all() or not np.isfinite(
            features["central_rectangle_intersect_mask"]).all():
        raise ValueError("Central ROI features contain non-finite values")

    replays: dict[str, np.ndarray] = {}
    replayed_models = 0
    for name in ("central_rectangle", "central_rectangle_intersect_mask"):
        replay = np.full(len(subjects), np.nan)
        for fold in range(1, 6):
            detail = json.loads((bundle / "fold_selections.json").read_text())[name][str(fold)]
            train_ids = set(detail["training_subjects"])
            test_ids = set(detail["evaluation_subjects"])
            if train_ids & test_ids or train_ids | test_ids != set(subjects.tolist()):
                raise ValueError("Saved outer-fold subject map is invalid")
            train = np.flatnonzero(np.isin(subjects, list(train_ids)))
            test = np.flatnonzero(np.isin(subjects, list(test_ids)))
            if not np.all(folds[train] != fold) or not np.all(folds[test] == fold):
                raise ValueError("Saved subject maps disagree with frozen E1 folds")
            model = joblib.load(bundle / name / f"fold_{fold}" / "ridge.joblib")
            scaler = model.named_steps["scale"]
            matrix = features[name]
            if (not np.array_equal(scaler.mean_, matrix[train].mean(axis=0))
                    or not np.array_equal(scaler.var_, matrix[train].var(axis=0))
                    or scaler.n_samples_seen_ != len(train)):
                raise ValueError("Saved scaler is not fitted only on its outer training subjects")
            replay[test] = model.predict(matrix[test])
            replayed_models += 1
        if not np.isfinite(replay).all() or not np.array_equal(replay, saved[name]):
            raise ValueError("Saved model replay does not exactly match OOF predictions")
        replays[name] = replay

    predictions = {"full_plate": reference["ridge_oof"], **replays}
    metrics = summarize_predictions(hb, predictions, sex)
    recorded = json.loads((bundle / "metrics.json").read_text())
    for name, pred in predictions.items():
        point = metrics[name]["regression"]
        old = recorded[name]["regression"]
        for key, saved_key in (("mae_g_dl", "mae_g_dl"), ("rmse_g_dl", "rmse_g_dl"),
                               ("r2", "r2"),
                               ("bias_prediction_minus_lab_g_dl", "bias_prediction_minus_lab_g_dl")):
            if not np.isclose(point[key], old[saved_key], atol=1e-12, rtol=0):
                raise ValueError(f"Reported aggregate metric does not reproduce: {name}/{key}")
    return {
        "status": "PASS",
        "subjects": int(len(subjects)),
        "outer_folds": int(len(np.unique(folds))),
        "central_models_replayed": replayed_models,
        "full_mask_feature_parity": True,
        "training_only_scalers": True,
        "oof_predictions_exact": True,
        "aggregate_metrics_recomputed": True,
        "bundle_files_hash_verified": int(len(manifest)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(verify(args.bundle), indent=2))


if __name__ == "__main__":
    main()
