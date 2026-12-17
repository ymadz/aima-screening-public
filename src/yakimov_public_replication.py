"""Reproduce the Yakimov Usage Notes Elastic Net baseline from the public ZIP.

The sole source archive remains in ignored data/raw. Outputs contain no local
patient rows and are written only to the versioned ignored experiment bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import warnings
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import skimage.io as skio
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/public/yakimov_25867432"
OUTPUT = ROOT / "data/processed/yakimov_nail_transfer_2026-10-22_v1"
ARCHIVE_SIZE = 91_619_743
ARCHIVE_MD5 = "7bd86daf16c69e370173d9a7a92474b0"
NOTEBOOK_SHA256 = "849fc7c464e974561e8574d10823e8dc305ea2e4bfdfececf1ae1c1e434bcca6"
LEVELS = (5, 15, 25, 50, 75, 85, 95)
L1_RATIOS = (0.01, 0.1, 0.5, 0.9, 0.99)
PUBLIC_ALPHAS = np.logspace(-4, 4, num=100)


def hash_file(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    path.chmod(0o600)


def write_npz(path: Path, **values: np.ndarray) -> None:
    with path.open("xb") as handle:
        np.savez_compressed(handle, **values)
    path.chmod(0o600)


def central_percentiles(crop: np.ndarray) -> np.ndarray:
    """Notebook's int-truncated 20%:80% crop and channel-major percentiles."""
    if crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
        raise ValueError("Expected a nonempty 8-bit RGB bounding-box crop")
    height, width = crop.shape[:2]
    central = crop[int(0.2 * height):int(0.8 * height),
                   int(0.2 * width):int(0.8 * width), :]
    if not central.size:
        raise ValueError("Central 60% crop is empty")
    return np.concatenate([np.percentile(central[:, :, channel].ravel(), LEVELS)
                           for channel in range(3)]).astype(np.float64)


def checked_bbox(image: np.ndarray, box: list[int]) -> np.ndarray:
    if len(box) != 4 or any(type(x) is not int for x in box):
        raise ValueError("Public bounding box must have four integer coordinates")
    top, left, bottom, right = box
    if not (0 <= top < bottom <= image.shape[0] and 0 <= left < right <= image.shape[1]):
        raise ValueError("Public bounding box is outside its image")
    return image[top:bottom, left:right]


def extract_public() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Audit all 250 source rows and extract notebook and shared nail features."""
    archive = SOURCE / "data.zip"
    notebook = SOURCE / "Usage Notes.ipynb"
    if archive.stat().st_size != ARCHIVE_SIZE or hash_file(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("Public archive differs from Figshare file 49504041")
    if hash_file(notebook) != NOTEBOOK_SHA256:
        raise ValueError("Published Usage Notes notebook hash changed")
    with zipfile.ZipFile(archive) as source:
        bad_member = source.testzip()
        if bad_member is not None:
            raise ValueError("Public ZIP CRC check failed")
        metadata = pd.read_csv(io.BytesIO(source.read("metadata.csv")))
        columns = ["PATIENT_ID", "MEASUREMENT_DATE", "HB_LEVEL_GperL",
                   "NAIL_BOUNDING_BOXES", "SKIN_BOUNDING_BOXES"]
        if list(metadata.columns) != columns or len(metadata) != 250:
            raise ValueError("Public metadata schema or row count differs from publication")
        if metadata.isna().any().any() or metadata.PATIENT_ID.duplicated().any():
            raise ValueError("Public metadata has missing values or duplicate patient IDs")
        ids = metadata.PATIENT_ID.to_numpy(dtype=np.int64)
        hb = metadata.HB_LEVEL_GperL.to_numpy(dtype=np.float64)
        if not np.isfinite(hb).all() or np.min(hb) < 0:
            raise ValueError("Invalid public laboratory Hb")
        expected = {f"photo/{patient_id}.jpg" for patient_id in ids}
        photos = {name for name in source.namelist() if name.lower().endswith(".jpg")}
        missing = expected - photos
        extras = photos - expected
        if missing:
            raise ValueError("Public metadata has unresolved image references")
        nails, skins, white = [], [], []
        dimensions: Counter[str] = Counter()
        for index, row in metadata.iterrows():
            image = skio.imread(io.BytesIO(source.read(f"photo/{int(row.PATIENT_ID)}.jpg")))
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Public source image is not 8-bit RGB")
            dimensions[f"{image.shape[1]}x{image.shape[0]}"] += 1
            nail_boxes = json.loads(row.NAIL_BOUNDING_BOXES)
            skin_boxes = json.loads(row.SKIN_BOUNDING_BOXES)
            if len(nail_boxes) != 3 or len(skin_boxes) != 3:
                raise ValueError("Public image lacks three nail or skin boxes")
            nail = checked_bbox(image, nail_boxes[1])
            skin = checked_bbox(image, skin_boxes[1])
            reference = image[350:400, 300:350, :]
            if reference.shape != (50, 50, 3):
                raise ValueError("Published white reference crop is unavailable")
            reference_median = np.median(reference, axis=(0, 1))
            if np.any(reference_median <= 0):
                raise ValueError("Public white reference has a zero channel")
            nails.append(central_percentiles(nail))
            skins.append(central_percentiles(skin))
            white.append(reference_median)
            if (index + 1) % 50 == 0:
                print(f"public feature audit {index + 1}/250", flush=True)
    nail_raw = np.stack(nails)
    skin_raw = np.stack(skins)
    reference = np.stack(white)
    # Match the notebook's feature/channel order and per-image white division.
    channel = np.repeat(np.arange(3), len(LEVELS))
    full42 = np.column_stack((nail_raw / reference[:, channel],
                              skin_raw / reference[:, channel]))
    kde = stats.gaussian_kde(hb, bw_method=0.5)(hb)
    weights = 1.0 / kde
    weights /= weights.sum()
    chosen = np.random.RandomState(42).choice(ids, size=100, replace=False, p=weights)
    balanced = np.isin(ids, chosen)
    if balanced.sum() != 100 or not np.isfinite(full42).all():
        raise ValueError("Published feature or balanced-train construction failed")
    data = {"patient_ids": ids, "hb_g_l": hb, "full42": full42,
            "nail_raw21": nail_raw, "skin_raw21": skin_raw,
            "white_reference_rgb": reference, "balanced_train": balanced}
    audit = {
        "status": "PASS", "source_article_id": 25867432, "source_file_id": 49504041,
        "source_zip_path": str(archive.resolve()), "source_zip_sha256": hash_file(archive),
        "source_zip_md5": ARCHIVE_MD5, "source_zip_bytes": ARCHIVE_SIZE,
        "source_notebook_path": str(notebook.resolve()), "source_notebook_sha256": NOTEBOOK_SHA256,
        "license": "CC0; Figshare article 25867432 version 1", "subjects": len(ids),
        "unique_patient_ids": int(len(set(ids))), "metadata_rows_without_images": len(missing),
        "unlinked_extra_images": len(extras), "unlinked_extra_image_names": sorted(extras),
        "image_size_counts": dict(dimensions), "jpeg_icc_profile": "absent in all 250 linked JPEGs",
        "nail_boxes_per_patient": 3, "skin_boxes_per_patient": 3,
        "hb_g_l": {"min": float(hb.min()), "median": float(np.median(hb)),
                    "max": float(hb.max()), "below_120_count": int(np.count_nonzero(hb < 120))},
        "balanced_train_count": 100, "held_out_test_count": 150,
        "balanced_train_below_120_count": int(np.count_nonzero(hb[balanced] < 120)),
        "white_reference_rgb_median_range": [float(reference.min()), float(reference.max())],
        "full_feature_shape": list(full42.shape), "shared_nail_shape": list(nail_raw.shape),
        "metadata_row_age_sex": "not present; article provides only aggregate demographics",
    }
    return data, audit


def notebook_model(alpha: float | None = None, l1_ratio: float | None = None) -> Pipeline:
    params: dict[str, Any] = {"max_iter": 10000}
    if alpha is not None:
        params["alpha"] = alpha
    if l1_ratio is not None:
        params["l1_ratio"] = l1_ratio
    return Pipeline([("scaler", RobustScaler()), ("regressor", ElasticNet(**params))])


def notebook_grid(features: np.ndarray, hb_g_l: np.ndarray) -> GridSearchCV:
    """Use the executable notebook's 100-alpha grid and unshuffled 7-fold CV."""
    search = GridSearchCV(
        notebook_model(),
        param_grid={"regressor__l1_ratio": list(L1_RATIOS),
                    "regressor__alpha": PUBLIC_ALPHAS},
        cv=KFold(n_splits=7, shuffle=False),
        scoring="neg_root_mean_squared_error", return_train_score=True,
        n_jobs=1, error_score="raise", refit=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(features, hb_g_l)
    return search


def run(output: Path = OUTPUT) -> dict[str, Any]:
    if not (output / "locked_protocol.json").is_file():
        raise ValueError("Pre-fit experiment protocol is unavailable")
    public_dir = output / "public_replication"
    public_dir.mkdir(mode=0o700)
    data, audit = extract_public()
    write_npz(public_dir / "features.npz", **data)
    write_json(public_dir / "data_audit.json", audit)
    train = data["balanced_train"]
    x, y = data["full42"][train], data["hb_g_l"][train]
    print("public notebook grid: 500 candidates x 7 folds", flush=True)
    search = notebook_grid(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        validation_prediction = cross_val_predict(
            clone(search.best_estimator_), x, y,
            cv=KFold(n_splits=7, shuffle=False), n_jobs=1)
    test = ~train
    test_prediction = search.best_estimator_.predict(data["full42"][test])
    if not np.isfinite(validation_prediction).all() or not np.isfinite(test_prediction).all():
        raise ValueError("Published baseline produced nonfinite predictions")
    model_path = public_dir / "elastic_net_full42.joblib"
    if model_path.exists():
        raise FileExistsError(model_path)
    joblib.dump(search.best_estimator_, model_path, compress=3)
    model_path.chmod(0o600)
    write_npz(public_dir / "predictions.npz",
              train_patient_ids=data["patient_ids"][train], train_hb_g_l=y,
              train_cv_pred_g_l=validation_prediction,
              test_patient_ids=data["patient_ids"][test],
              test_hb_g_l=data["hb_g_l"][test], test_pred_g_l=test_prediction)
    grid_path = public_dir / "grid_results.csv"
    with grid_path.open("x", encoding="utf-8") as handle:
        pd.DataFrame(search.cv_results_).to_csv(handle, index=False)
    grid_path.chmod(0o600)
    result = {
        "status": "PASS", "reported_publication_validation_rmse_g_l_rounded": 24,
        "reported_publication_test_rmse_g_l_rounded": 20,
        "notebook_saved_best_cv_rmse_g_l": 23.85579019068387,
        "notebook_saved_best_alpha": 0.20565123083486536,
        "notebook_saved_best_l1_ratio": 0.9,
        "reproduced_best_alpha": float(search.best_params_["regressor__alpha"]),
        "reproduced_best_l1_ratio": float(search.best_params_["regressor__l1_ratio"]),
        "reproduced_best_cv_rmse_g_l": float(-search.best_score_),
        "balanced_validation_n": int(train.sum()), "held_out_test_n": int(test.sum()),
        "validation_rmse_g_l": float(root_mean_squared_error(y, validation_prediction)),
        "test_rmse_g_l": float(root_mean_squared_error(data["hb_g_l"][test], test_prediction)),
        "validation_mae_g_l": float(mean_absolute_error(y, validation_prediction)),
        "test_mae_g_l": float(mean_absolute_error(data["hb_g_l"][test], test_prediction)),
        "validation_r2": float(r2_score(y, validation_prediction)),
        "test_r2": float(r2_score(data["hb_g_l"][test], test_prediction)),
        "validation_bias_g_l": float(np.mean(validation_prediction - y)),
        "test_bias_g_l": float(np.mean(test_prediction - data["hb_g_l"][test])),
        "grid_candidates": 500, "inner_folds": 7,
        "grid_discrepancy": "Paper/notebook prose says 50 alpha steps; executable notebook uses 100 and 500 total candidates.",
        "sklearn_api_discrepancy": "Notebook mean_squared_error(..., squared=False) is removed in installed sklearn 1.7.2; neg_root_mean_squared_error is equivalent.",
        "validation_limitation": "Fixed best hyperparameters selected on all balanced training subjects before cross_val_predict; validation error is not nested CV.",
        "test_limitation": "Holdout membership is Hb-dependent because inverse-density sampling used all 250 Hb values; test concentrates nearer normal Hb.",
    }
    write_json(public_dir / "replication_metrics.json", result)
    print(json.dumps({k: result[k] for k in ("reproduced_best_alpha", "reproduced_best_l1_ratio",
          "validation_rmse_g_l", "test_rmse_g_l")}, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
