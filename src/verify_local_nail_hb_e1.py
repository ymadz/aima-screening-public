"""Reproduce and verify a sealed private NHB-E1 bundle without fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .local_eyelid_validation import sha256, strict_csv
from .local_nail_hb_e1 import DEFAULT_OUTPUT, MODELS, ROOT, inner_partitions, verify_hashes, verify_models
from .local_nail_hb_evaluation import anemia_metrics, paired_mae, uncertainty


def verify(output: Path) -> dict[str, Any]:
    """Require intact sealed artifacts and independently recalculate endpoints."""
    output = output.resolve()
    if not output.is_relative_to(ROOT / "data/processed"):
        raise ValueError("E1 bundle must remain in private processed storage")
    sealed = json.loads((output / "checksum_manifest.json").read_text())
    for relative, digest in sealed.items():
        path = (output / relative).resolve()
        if not path.is_relative_to(output) or not path.is_file() or sha256(path) != digest:
            raise ValueError("Experiment artifact checksum mismatch")
    actual_files = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file() and p.name != "checksum_manifest.json"}
    if actual_files != set(sealed):
        raise ValueError("Sealed artifact set has added or missing files")
    with np.load(output / "features.npz", allow_pickle=False) as cache:
        x, hb, subjects, folds, sex, labels = [cache[k] for k in ("features", "hb_g_dl", "subjects", "folds", "sex", "labels")]
        feature_names = cache["feature_names"]
    with np.load(output / "predictions.npz", allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["subjects"], subjects)
        predictions = {name: cache[name] for name in MODELS}
    data = strict_csv(output / "eligible_subject_inputs.csv")
    np.testing.assert_array_equal([r["subject_id"] for r in data], subjects)
    np.testing.assert_allclose([float(r["normalized_hb_g_per_dl"]) for r in data], hb, rtol=0, atol=0)
    np.testing.assert_array_equal([int(r["outer_fold"]) for r in data], folds)
    np.testing.assert_array_equal([r["sex"] for r in data], sex)
    config = json.loads((output / "experiment_config.json").read_text())
    np.testing.assert_array_equal(config["feature_names"], feature_names)
    if x.shape != (114, 18) or len(set(subjects)) != 114 or not np.isfinite(x).all():
        raise ValueError("Verified feature geometry or subject coverage differs")
    models = verify_models(output, data, x, predictions)
    metrics = json.loads((output / "metrics.json").read_text())
    for fold in range(1, 6):
        train = folds != fold
        selection = json.loads((output / f"fold_{fold}/selection.json").read_text())
        inner = inner_partitions(subjects[train], labels[train])
        for record, (t, v) in zip(selection["inner_partitions"], inner):
            if record["training_subjects"] != subjects[train][t].tolist() or record["validation_subjects"] != subjects[train][v].tolist():
                raise ValueError("Saved inner maps do not reproduce from the corrected seeded splitter")
    for name, prediction in predictions.items():
        recorded = metrics["pooled"][name]
        independent = {"mae_g_dl": mean_absolute_error(hb, prediction),
                       "rmse_g_dl": np.sqrt(mean_squared_error(hb, prediction)),
                       "bias_prediction_minus_lab_g_dl": np.mean(prediction - hb),
                       "r2": r2_score(hb, prediction)}
        for key, value in independent.items():
            np.testing.assert_allclose(recorded[key], value, rtol=0, atol=1e-12)
        for fold in range(1, 6):
            idx = folds == fold
            fold_record = metrics["per_fold"][str(fold)][name]
            for key, value in (("mae_g_dl", mean_absolute_error(hb[idx], prediction[idx])),
                               ("rmse_g_dl", np.sqrt(mean_squared_error(hb[idx], prediction[idx]))),
                               ("bias_prediction_minus_lab_g_dl", np.mean(prediction[idx] - hb[idx])),
                               ("r2", r2_score(hb[idx], prediction[idx]))):
                np.testing.assert_allclose(fold_record[key], value, rtol=0, atol=1e-12)
        clinical = anemia_metrics(hb, prediction, sex)
        if recorded["confusion_matrix_labels_0_1"] != clinical["confusion_matrix_labels_0_1"]:
            raise ValueError("Confusion counts differ")
        for key in ("sensitivity", "specificity", "auroc"):
            np.testing.assert_allclose(recorded[key], clinical[key], rtol=0, atol=1e-12)
        intervals = uncertainty(hb, prediction, sex)
        if recorded["intervals_95"] != intervals["intervals_95"] or recorded["auroc_stratified_interval_95"] != intervals["auroc_stratified_interval_95"]:
            raise ValueError("Conditional intervals do not reproduce")
    for key, value in metrics["paired_MAE_comparisons"].items():
        first, second = key.split("_minus_")
        if value != paired_mae(hb, predictions[first], predictions[second]):
            raise ValueError("Paired MAE interval does not reproduce")
    historical = verify_hashes(json.loads((output / "protected_files_before.json").read_text()))
    sources = verify_hashes(json.loads((output / "reproducibility.json").read_text())["code_sha256"])
    return {"status": "PASS", "sealed_artifacts": len(sealed), **models,
            "independent_metrics_and_all_paired_intervals_reproduced": True,
            "saved_inner_maps_reproduced_from_seed": True,
            "protected_files_unchanged": historical, "execution_source_files_unchanged": sources,
            "model_refitting": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
