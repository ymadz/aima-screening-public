"""Compare the geometric mean with feature fusion, stacking and two new fusion methods on 114.

Follows design.json. Existing methods are refit and must equal the saved 114 fusion-search
predictions before the new methods are reported. Only aggregates are printed; participant-level
output stays in the ignored private run directory, which must not exist yet.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("refit114", ROOT / "experiments/fusion/cohort114_rerun/run.py")
refit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refit)
m, inputs = refit.m, refit.inputs

from experiments.fusion.alternative_fusion_114 import fusion_methods as f  # noqa: E402
from experiments.fusion.dual_site_optimization.analyze import bootstrap  # noqa: E402

OUT = ROOT / "data/processed/alternative_fusion_114_2026-12-18"
SAVED = ROOT / "data/processed/cohort114_rerun_2026-12-16/fusion_search/cohort114/oof_predictions_private.npz"
REFERENCE = "prob__e4__nail__geometric__raw__0.5"
EXISTING = (REFERENCE, "feature__hybrid_nail__lr2__balanced", "feature__embeddings__lr2__balanced",
            "stack__e4__nail__lr2__two__balanced", "base__e4", "base__nail")
NEW = ("likelihood_ratio", "two_kernel_svm")
REPORTED = ("accuracy", "sensitivity", "specificity", "auroc", "ap", "referral_rate", "joint50")


def cohort() -> dict:
    """The 114-person matched data, assembled as in cohort114_rerun/search.py (colour inputs not needed)."""
    people = refit.clinical()
    reviewed = sorted(i["subject_id"] for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"])
    with np.load(refit.gate(refit.AUG / "nail_inputs_private.npz"), allow_pickle=False) as a:
        previous = a["subjects"].tolist()
    if len(reviewed) != 114 or len(previous) != 113 or not set(previous) < set(reviewed):
        raise ValueError("Unexpected cohort membership")
    keep = [reviewed.index(s) for s in previous]
    embeddings, _ = refit.embed_nails(reviewed)
    embeddings[keep] = np.load(refit.gate(refit.AUG / "feature_cache/nail_original.npy"), allow_pickle=False)
    with refit.gate(inputs.E5 / "subject_folds.csv").open() as handle:
        order = [r["subject_id"] for r in refit.csv.DictReader(handle)]
    with np.load(refit.gate(inputs.E5 / "frozen_features.npz"), allow_pickle=False) as a:
        eye = a["cp_classification"].copy()
    return {"subjects": np.asarray(reviewed), "y": np.asarray([people[s][0] for s in reviewed]),
            "folds": np.asarray([people[s][1] for s in reviewed]),
            "eye": eye[[order.index(s) for s in reviewed]], "nail": embeddings}


def evaluate(data: dict, folder: Path) -> tuple[dict, dict]:
    y, folds = data["y"], data["folds"]
    specs = {k: next(s for s in m.specifications() if s["id"] == k) for k in EXISTING}
    names = (*EXISTING, *NEW)
    scores = {(n, s): np.full(len(y), np.nan) for n in names for s in refit.SEEDS}
    decisions = {(n, s): np.zeros(len(y), bool) for n in names for s in refit.SEEDS}
    cutoffs = {(n, s): [] for n in names for s in refit.SEEDS}
    betas = {s: [] for s in refit.SEEDS}
    for seed in refit.SEEDS:
        for fold in range(1, 6):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            engine = m.Engine(data, seed, train)
            lookup = {v: i for i, v in enumerate(train)}
            beta, beta_auroc = f.select_beta(engine, train)
            betas[seed].append({"fold": fold, "beta": beta, "inner_auroc": beta_auroc})
            methods = {k: (lambda a, b, spec=spec: engine.fit(spec, a, b), m.predict) for k, spec in specs.items()}
            methods["likelihood_ratio"] = (lambda a, b: f.fit_likelihood_ratio(engine, a, b), f.predict_likelihood_ratio)
            methods["two_kernel_svm"] = (lambda a, b: f.fit_two_kernel(engine, a, b, beta), f.predict_two_kernel)
            for name, (fit, predict) in methods.items():
                inner = np.full(len(train), np.nan)
                for a, b in engine.split(train):
                    inner[[lookup[v] for v in b]] = predict(fit(a, b), data, b)
                cutoff = m.thresholds(y[train], inner)["joint50"]["threshold"]
                model = fit(train, test)
                p = predict(model, data, test)
                scores[name, seed][test], decisions[name, seed][test] = p, p >= cutoff
                cutoffs[name, seed].append(cutoff)
                joblib.dump(model, folder / "models" / f"{name}_seed_{seed}_fold_{fold}.joblib", compress=3)
            print(f"seed {seed} fold {fold} done", flush=True)
    for value in scores.values():
        if not np.isfinite(value).all():
            raise ValueError("Incomplete held-out coverage")
    return {"scores": scores, "decisions": decisions, "cutoffs": cutoffs}, betas


def reproduction(data: dict, result: dict) -> dict:
    with np.load(refit.gate(SAVED), allow_pickle=False) as a:
        for key in ("subjects", "labels", "folds"):
            np.testing.assert_array_equal(a[key], data["y" if key == "labels" else key])
        methods, seeds, policies = a["methods"].tolist(), a["seeds"].tolist(), a["policies"].tolist()
        errors = {}
        for name in EXISTING:
            for seed in refit.SEEDS:
                si, ci = seeds.index(seed), methods.index(name)
                errors[f"{name}_{seed}"] = float(np.max(np.abs(a["scores"][si, ci] - result["scores"][name, seed])))
                np.testing.assert_array_equal(a["decisions"][si, ci, policies.index("joint50")],
                                              result["decisions"][name, seed])
    if max(errors.values()) > 1e-9:
        raise ValueError("Saved 114 fusion-search predictions were not reproduced")
    return {"max_score_error": max(errors.values()), "joint50_decisions_identical": True,
            "methods_checked": list(EXISTING)}


def summarize(y: np.ndarray, result: dict, betas: dict) -> dict:
    out = {"participants": int(len(y)), "anemia": int(y.sum()), "non_anemia": int((y == 0).sum()), "methods": {}}
    for name in (*EXISTING, *NEW):
        per_seed = {}
        for seed in refit.SEEDS:
            full = m.metrics(y, result["scores"][name, seed], result["decisions"][name, seed])
            per_seed[str(seed)] = {**{k: full[k] for k in (*REPORTED, "tp", "fn", "tn", "fp", "feasible")},
                                   "cutoffs": [float(c) for c in result["cutoffs"][name, seed]]}
        out["methods"][name] = {
            "per_seed": per_seed,
            "mean": {k: float(np.mean([v[k] for v in per_seed.values()])) for k in REPORTED},
            "sd": {k: float(np.std([v[k] for v in per_seed.values()], ddof=1)) for k in REPORTED},
            "feasible_all_seeds": all(v["feasible"] for v in per_seed.values())}
    out["two_kernel_beta"] = {str(s): v for s, v in betas.items()}
    named = {name: (np.asarray([result["scores"][name, s] for s in refit.SEEDS]),
                    np.asarray([result["decisions"][name, s] for s in refit.SEEDS])) for name in (*EXISTING, *NEW)}
    out["uncertainty"] = bootstrap(y, named, REFERENCE)
    return out


def main() -> None:
    os.umask(0o077)
    threadpool_limits(1)
    design = HERE / "design.json"
    design_sha = hashlib.sha256(design.read_bytes()).hexdigest()
    OUT.mkdir(parents=True)
    (OUT / "models").mkdir()
    data = cohort()
    result, betas = evaluate(data, OUT)
    check = reproduction(data, result)
    print("114 existing methods reproduced:", check, flush=True)
    summary = {"design_sha256": design_sha, "reproduction": check, **summarize(data["y"], result, betas)}
    np.savez_compressed(OUT / "predictions_private.npz", subjects=data["subjects"], labels=data["y"],
                        folds=data["folds"], seeds=np.asarray(refit.SEEDS),
                        **{f"{n}__{s}__{k}": result[k][n, s] for n in (*EXISTING, *NEW) for s in refit.SEEDS
                           for k in ("scores", "decisions")})
    (OUT / "input_fingerprints.json").write_text(json.dumps(refit.receipts, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, record in summary["methods"].items():
        mean = record["mean"]
        print(f"{name:40s} acc {mean['accuracy']:.4f} sens {mean['sensitivity']:.4f} "
              f"spec {mean['specificity']:.4f} auroc {mean['auroc']:.4f} ref {mean['referral_rate']:.4f} "
              f"feasible {record['feasible_all_seeds']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(fr.filename).name}:{fr.lineno}" for fr in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
