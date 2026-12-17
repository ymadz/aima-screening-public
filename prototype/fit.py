"""One separately authorized full-cohort demo fit, after original held-out replay."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import ast
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prototype.runtime import BUNDLE, ROOT, Gate, augmentation_file, register_eye
from prototype.inference import paired_fusion, standalone_eyelid, standalone_nail
from experiments.fusion.dual_site_optimization import modeling
from src.evaluation.experiment_registry import sha256
from src.multimodal_fusion_sensitivity import choose_cutoff


def original_nail_fit(gate: Gate):
    # The historical CLI imports unrelated E5 training code at module scope.
    # Execute its two unchanged fit functions from the hash-verified source.
    path = augmentation_file(gate, "run_study.py")
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"fit", "class_weights"}]
    scope = dict(np=np, StandardScaler=StandardScaler, LogisticRegression=LogisticRegression, PCA=PCA)
    exec(compile(tree, str(path), "exec"), scope)
    return scope["fit"]


def run() -> None:
    if BUNDLE.exists():
        raise FileExistsError(f"Demo fit already exists at {BUNDLE}")
    gate = Gate()
    register_eye(gate)
    import eyelid
    import nail
    import torch
    import fusion
    from run import frozen_labels
    torch.set_num_threads(1)
    labels = frozen_labels(gate)
    eye = eyelid.load(gate)
    fing = nail.load(gate)
    paired = fusion.load(gate, eye, fing)
    for site in (eye, fing):
        np.testing.assert_array_equal(site.labels, [labels[s] for s in site.subjects])
    print("Source identity, participant scope and historical replay passed.", flush=True)
    seed = 20261029
    matched = paired.runs[seed]["fusion"]
    # Test the runtime single-case adapters before using them for a new fit.
    errors = {}
    for name, actual, reference, cutoffs in (
        ("eyelid", [standalone_eyelid(eye.models[f-1], x[None]) for x, f in zip(eye.features, eye.folds)],
         eye.reference_scores, eye.thresholds),
        ("nail", [standalone_nail(fing.models[f-1], x[None], t) for x, f, t in zip(fing.features, fing.folds, fing.thresholds)],
         fing.reference_scores, fing.thresholds),
        ("fusion", [paired_fusion(matched["models"][f], eye.features[i:i+1], fing.features[j:j+1], t)
                    for i, j, f, t in zip(paired.eye_index, paired.nail_index, paired.folds, matched["threshold"])],
         matched["score"], matched["threshold"]),
    ):
        scores = np.asarray([r.score for r in actual])
        np.testing.assert_allclose(scores, reference, atol=1e-12, rtol=0)
        np.testing.assert_array_equal([r.positive for r in actual], reference >= cutoffs)
        errors[name] = float(max(abs(scores-reference)))

    nail_policy = choose_cutoff(fing.labels, fing.reference_scores, minimum_specificity=.85, maximum_referral=1.)
    fusion_policy = modeling.thresholds(paired.labels, matched["score"])["joint50"]
    eye_model = clone(eye.models[0]).fit(eye.features, eye.labels)
    nail_model = original_nail_fit(gate)(fing.features, None, fing.labels, np.empty((len(fing.labels), 0)), "S2")
    indices = np.arange(len(paired.labels))
    data = {"eye": eye.features[paired.eye_index], "nail": fing.features[paired.nail_index], "y": paired.labels}
    engine = modeling.Engine(data, seed, indices)
    fusion_model = engine.fit(matched["models"][1]["spec"], indices, np.array([], dtype=int))
    models = {"eyelid": eye_model, "nail": nail_model, "fusion": fusion_model}
    bundle_parent = BUNDLE.parent
    with tempfile.TemporaryDirectory(dir=bundle_parent, prefix=".prototype-fit-") as work:
        directory = Path(work) / "verified"
        directory.mkdir(mode=0o700)
        path = directory / "models.joblib"
        joblib.dump(models, path)
        loaded = joblib.load(path)
        def outputs(obj):
            return (obj["eyelid"].predict_proba(eye.features)[:, 1], nail._predict(obj["nail"], fing.features),
                    modeling.predict(obj["fusion"], data, indices))
        for before, after in zip(outputs(models), outputs(loaded)):
            np.testing.assert_array_equal(before, after)
        scopes = {site: {"subjects": arm.subjects.tolist(), "cutoff_oof_folds": arm.folds.tolist()}
                  for site, arm in (("eyelid", eye), ("nail", fing), ("fusion", paired))}
        scopes["matched_fit_scopes"] = engine.scopes
        (directory / "training_scopes_private.json").write_text(json.dumps(scopes))
        (directory / "inputs_private.json").write_text(json.dumps(gate.records))
        manifest = {"purpose": "Thesis demonstration full-cohort fit", "models_sha256": sha256(path),
                    "cohorts": {"eyelid": [119,19,100], "nail": [113,18,95], "fusion": [113,18,95]},
                    "thresholds": {"eyelid": .5, "nail": nail_policy["threshold"], "fusion": fusion_policy["threshold"]},
                    "cutoff_basis": "Verified pooled five-fold subject-held-out scores for the fixed configurations",
                    "seed": seed, "historical_adapter_max_abs_errors": errors, "serialization_exact": True,
                    "input_files": len(gate.records), "parity_decisions_identical": True,
                    "fit_script_sha256": sha256(Path(__file__)), "package_versions": {
                        name: version(name) for name in ("numpy","scikit-learn","lightgbm","joblib","torch","torchvision","opencv-python","pillow")}}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        gate.unchanged()
        directory.rename(BUNDLE)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
