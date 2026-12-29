"""Build the prototype's demonstration bundle from the 114-person refit (v2).

Same full-cohort fitting and cutoff rules as prototype/fit.py. Run after run.py and
robustness.py. The v1 bundle is left in place. Prints aggregates only.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import tempfile
import traceback
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("robust114", HERE / "robustness.py")
robust = importlib.util.module_from_spec(spec)
spec.loader.exec_module(robust)
refit, shared, m, ROOT = robust.refit, robust.shared, robust.refit.m, robust.ROOT

from prototype.fit import original_nail_fit  # noqa: E402
from prototype.inference import paired_fusion, standalone_nail  # noqa: E402
from prototype.runtime import register_eye  # noqa: E402

BUNDLE = ROOT / "prototype/artifacts/aima_prototype_fit_v2"
SEED = refit.SEEDS[0]


def curves(labels, score) -> dict:
    fp, tp, _ = roc_curve(labels, score)
    precision, recall, _ = precision_recall_curve(labels, score)
    return {"roc": list(zip(fp.tolist(), tp.tolist())), "pr": list(zip(recall.tolist(), precision.tolist()))}


def entry(labels, score, decision, interval, cutoffs) -> dict:
    values = m.metrics(labels, score, decision)
    values["average_precision"] = values.pop("ap")
    values |= {"n": len(labels), "n_anemia": int(labels.sum()), "n_non_anemia": int((labels == 0).sum())}
    return {"metrics": values, **curves(labels, score), "sensitivity_ci": interval, "cutoffs": cutoffs}


def intervals(path: Path, model: str) -> list[float]:
    with path.open(newline="") as handle:
        row, = [r for r in csv.DictReader(handle) if r["model"] == model and r["kind"] == "clean"
                and r["metric"] == "sensitivity" and r["model_seed"] in {"", str(SEED)}]
    return [float(row["ci_low"]), float(row["ci_high"])]


def main() -> None:
    os.umask(0o077)
    threadpool_limits(1)
    import torch
    torch.set_num_threads(1)
    if BUNDLE.exists():
        raise FileExistsError("Bundle already exists")
    import src  # the E4 transformer must resolve to its sealed snapshot
    for path in [p for p in src.__path__ if "exp05" in p]:
        src.__path__.remove(path)
    gate = shared.Gate()
    register_eye(gate)
    reviewed = sorted(i["subject_id"] for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"])
    with np.load(refit.AUG / "nail_inputs_private.npz", allow_pickle=False) as a:
        previous = a["subjects"].tolist()
    embeddings, _ = refit.embed_nails(reviewed)
    embeddings[[reviewed.index(s) for s in previous]] = np.load(
        refit.AUG / "feature_cache/nail_original.npy", allow_pickle=False)
    eye = robust.eye_code.load(gate)
    lookup = {s: i for i, s in enumerate(eye.subjects.tolist())}

    run = refit.OUT / "cohort114"
    with np.load(gate(run / "matched_private.npz"), allow_pickle=False) as a:
        subjects, y, folds = a["subjects"].tolist(), a["labels"], a["folds"]
        fused, decided = a[f"fusion_{SEED}_score"], a[f"fusion_{SEED}_decision"].astype(bool)
    with np.load(gate(run / "nail_original85_private.npz"), allow_pickle=False) as a:
        np.testing.assert_array_equal(a["subjects"], reviewed)
        nail_score, nail_decision = a["score"], a["decision"].astype(bool)
        nail_cut = a["threshold"]
    if subjects != reviewed or len(y) != 114 or int(y.sum()) != 19:
        raise ValueError("Refit scope differs")
    eye_index = np.asarray([lookup[s] for s in subjects])
    np.testing.assert_array_equal(eye.labels[eye_index], y)

    # The runtime single-case adapters must reproduce the saved held-out results first.
    errors = {}
    fold_nail = {f: joblib.load(gate(run / f"nail_original85_fold_{f}.joblib")) for f in range(1, 6)}
    fold_fused = {f: joblib.load(gate(run / f"fusion_seed_{SEED}_fold_{f}.joblib")) for f in range(1, 6)}
    nail_results = [standalone_nail(fold_nail[f], embeddings[i:i + 1], t)
                    for i, (f, t) in enumerate(zip(folds, nail_cut))]
    fused_results = [paired_fusion(fold_fused[f], eye.features[j:j + 1], embeddings[i:i + 1], 0.5)
                     for i, (j, f) in enumerate(zip(eye_index, folds))]
    for name, actual, reference in (("nail", nail_results, nail_score), ("fusion", fused_results, fused)):
        scores = np.asarray([r.score for r in actual])
        np.testing.assert_allclose(scores, reference, atol=1e-12, rtol=0)
        errors[name] = float(np.max(np.abs(scores - reference)))

    nail_policy = refit.nail_study.choose_cutoff(y, nail_score, minimum_specificity=.85, maximum_referral=1.)
    fusion_policy = m.thresholds(y, fused)["joint50"]
    eye_model = clone(eye.models[0]).fit(eye.features, eye.labels)
    nail_model = original_nail_fit(gate)(embeddings, None, y, np.empty((len(y), 0)), "S2")
    indices = np.arange(len(y))
    data = {"eye": eye.features[eye_index], "nail": embeddings, "y": y}
    engine = m.Engine(data, SEED, indices)
    fusion_model = engine.fit(fold_fused[1]["spec"], indices, np.array([], dtype=int))
    models = {"eyelid": eye_model, "nail": nail_model, "fusion": fusion_model}

    summary = json.loads((refit.OUT / "summary.json").read_text())["cohort114"]
    tables = robust.OUT / "cohort114/paired_bootstrap.csv"
    old_robust = json.loads(gate(ROOT / "experiments/exploratory/representative_robustness/manifest.json").read_text())
    old_ledger_path = gate(ROOT / old_robust["hash_manifests"][0]["path"], old_robust["hash_manifests"][0]["sha256"])
    old_table = old_ledger_path.parent / "paired_bootstrap.csv"
    evaluation = {
        "eyelid": entry(eye.labels, eye.reference_scores, eye.reference_scores >= eye.thresholds,
                        intervals(old_table, "eyelid"), [0.5] * 5),
        "nail": entry(y, nail_score, nail_decision, intervals(tables, "nail"),
                      summary["nail_original85"]["cutoffs"]),
        "fusion": entry(y, fused, decided, intervals(tables, "fusion"), summary[f"fusion_{SEED}"]["cutoffs"]),
    }

    with tempfile.TemporaryDirectory(dir=BUNDLE.parent, prefix=".prototype-fit-") as work:
        directory = Path(work) / "verified"
        directory.mkdir(mode=0o700)
        path = directory / "models.joblib"
        joblib.dump(models, path)
        loaded = joblib.load(path)

        def outputs(obj):
            return (obj["eyelid"].predict_proba(eye.features)[:, 1], robust.nail_code._predict(obj["nail"], embeddings),
                    m.predict(obj["fusion"], data, indices))
        for before, after in zip(outputs(models), outputs(loaded)):
            np.testing.assert_array_equal(before, after)
        (directory / "evaluation.json").write_text(json.dumps(evaluation) + "\n")
        (directory / "training_scopes_private.json").write_text(json.dumps(
            {"eyelid": eye.subjects.tolist(), "nail": subjects, "fusion": subjects,
             "matched_fit_scopes": engine.scopes}))
        (directory / "inputs_private.json").write_text(json.dumps(gate.records))
        manifest = {
            "purpose": "Thesis demonstration full-cohort fit, 114-person nail and fusion",
            "models_sha256": shared.sha256(path),
            "evaluation_sha256": shared.sha256(directory / "evaluation.json"),
            "cohorts": {"eyelid": [119, 19, 100], "nail": [114, 19, 95], "fusion": [114, 19, 95]},
            "thresholds": {"eyelid": .5, "nail": nail_policy["threshold"], "fusion": fusion_policy["threshold"]},
            "cutoff_basis": "Pooled five-fold subject-held-out scores for the fixed configurations",
            "seed": SEED, "adapter_max_abs_errors": errors, "serialization_exact": True,
            "fit_script_sha256": shared.sha256(Path(__file__)),
            "package_versions": {name: version(name) for name in (
                "numpy", "scikit-learn", "lightgbm", "joblib", "torch", "torchvision", "opencv-python", "pillow")}}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        gate.unchanged()
        directory.rename(BUNDLE)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
