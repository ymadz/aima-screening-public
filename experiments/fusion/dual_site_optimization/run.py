"""Run the fixed matched-fold study; never select from outer held-out results."""
from __future__ import annotations
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.fusion.dual_site_optimization import inputs, modeling as m


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def select(scored: list[tuple[dict, dict]], policy: str = "joint50") -> dict:
    feasible = [(spec, record[policy]) for spec, record in scored if record[policy]["feasible"]]
    if not feasible:
        raise ValueError("No feasible training-only candidate")
    complexity = {"base": 0, "decision": 1, "prob": 2, "feature": 3, "stack": 4}
    return max(feasible, key=lambda item: (item[1]["objective"], item[1]["sensitivity"],
                                           item[1]["accuracy"], -complexity[item[0]["kind"]],
                                           -next(i for i, v in enumerate(scored) if v[0]["id"] == item[0]["id"])))[0]


def reproduce(data: dict, output: Path) -> dict:
    """Reproduce original native geometry endpoints before matched experiments."""
    output.mkdir()
    eye_pin = json.loads((inputs.E5 / "checksum_manifest.json").read_text())
    fingerprints = []
    def reference_gate(path: Path, expected: str) -> Path:
        stat = path.stat()
        record = {"path": str(path), "exists": True, "size": stat.st_size,
                  "mtime_ns": stat.st_mtime_ns, "sha256": inputs.digest(path)}
        fingerprints.append(record)
        write(output / "source_fingerprints.json", fingerprints)
        if record["sha256"] != expected:
            raise ValueError(f"Historical reproduction input changed: {path}")
        return path
    reference_gate(inputs.E5 / "oof_predictions.csv", eye_pin["oof_predictions.csv"])
    with np.load(inputs.E5 / "frozen_features.npz", allow_pickle=False) as a:
        eye = a["cp_classification"].copy()
    rows = list(csv.DictReader((inputs.E5 / "subject_folds.csv").open()))
    historical_data = {"eye": eye, "nail": np.zeros((119, 576)),
                       "y": np.asarray([int(r["label"]) for r in rows]),
                       "subjects": np.asarray([r["subject_id"] for r in rows])}
    historical_folds = np.asarray([int(r["fold"]) for r in rows])
    scores = np.full(119, np.nan)
    for fold in range(1, 6):
        tr, va = np.flatnonzero(historical_folds != fold), np.flatnonzero(historical_folds == fold)
        engine = m.Engine(historical_data, 20261011, tr)
        scores[va] = m.predict(engine.fit_base("eye", tr), historical_data, va)
    saved_rows = list(csv.DictReader((inputs.E5 / "oof_predictions.csv").open()))
    key = "cp_classification_C_probability"
    if key not in saved_rows[0]:
        key = next(k for k in saved_rows[0] if "cp_classification_C" in k and "prob" in k)
    saved_eye = np.asarray([float(r[key]) for r in saved_rows])
    np.testing.assert_allclose(scores, saved_eye, atol=1e-12, rtol=0)
    nail_scores = np.full(113, np.nan)
    for fold in range(1, 6):
        tr, va = np.flatnonzero(data["folds"] != fold), np.flatnonzero(data["folds"] == fold)
        engine = m.Engine(data, 20261029, tr)
        nail_scores[va] = m.predict(engine.fit_base("nail", tr), data, va)
    saved_path = inputs.AUG / "conditions/nail_A0_S2_20261028/predictions_private.npz"
    ledger = json.loads((inputs.AUG / "bundle_hashes.json").read_text())
    reference_gate(saved_path, ledger[saved_path.relative_to(inputs.AUG).as_posix()])
    with np.load(saved_path, allow_pickle=False) as a:
        saved_nail = a["score"].copy()
        np.testing.assert_array_equal(a["subjects"], data["subjects"])
    np.testing.assert_allclose(nail_scores, saved_nail, atol=1e-12, rtol=0)
    e4_pin = json.loads((inputs.E4 / "checksum_manifest.json").read_text())
    reference_gate(inputs.E4 / "candidate_predictions.npz", e4_pin["candidate_predictions.npz"])
    with np.load(inputs.E4 / "candidate_predictions.npz", allow_pickle=False) as a:
        saved_e4 = a["A_robust_lgb_balanced"].copy()
    e4_scores = np.full(119, np.nan)
    for fold in range(1, 6):
        tr, va = np.flatnonzero(historical_folds != fold), np.flatnonzero(historical_folds == fold)
        engine = m.Engine(historical_data, 20261011, tr)
        e4_scores[va] = m.predict(engine.fit_base("e4", tr), historical_data, va)
    np.testing.assert_allclose(e4_scores, saved_e4, atol=1e-12, rtol=0)
    result = {"status": "PASS", "scope": "Fresh classical heads on original cached deterministic features; no backbone training/image re-extraction.",
              "E5_C_119_max_score_error": float(np.max(np.abs(scores - saved_eye))),
              "N_AUG_A0_S2_113_max_score_error": float(np.max(np.abs(nail_scores - saved_nail))),
              "E4_exploratory_119_max_score_error": float(np.max(np.abs(e4_scores - saved_e4))),
              "historical_predictions_used_for_training_or_selection": False}
    np.savez_compressed(output / "reference_scores_private.npz", eye=scores, nail=nail_scores, e4=e4_scores)
    write(output / "receipt.json", result)
    return result


def evaluate(data: dict, output: Path, specs: list[dict], seeds: list[int], smoke: bool) -> dict:
    y, ids, folds = data["y"], data["subjects"], data["folds"]
    n, c, pcount = len(y), len(specs), len(m.POLICIES)
    all_scores = np.full((len(seeds), c, n), np.nan)
    decisions = np.zeros((len(seeds), c, pcount, n), dtype=bool)
    cutoffs = np.full((len(seeds), c, pcount, n), np.nan)
    selected_scores = np.full((len(seeds), pcount, n), np.nan)
    selected_decisions = np.zeros((len(seeds), pcount, n), dtype=bool)
    baseline_selected_scores = selected_scores.copy()
    baseline_selected_decisions = selected_decisions.copy()
    selection_audit, fold_metrics, condition_metrics = [], [], []
    start = time.monotonic()
    for si, seed in enumerate(seeds):
        for fold in ([1] if smoke else range(1, 6)):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            engine = m.Engine(data, seed, train)
            inner_splits = engine.split(train)
            lookup = {v: i for i, v in enumerate(train)}
            inner_matrix = np.full((c, len(train)), np.nan)
            scored = []
            folder = output / "models" / f"seed_{seed}" / f"fold_{fold}"
            folder.mkdir(parents=True)
            for ci, spec in enumerate(specs):
                for a, b in inner_splits:
                    model = engine.fit(spec, a, b)
                    inner_matrix[ci, [lookup[v] for v in b]] = m.predict(model, data, b)
                policies = m.thresholds(y[train], inner_matrix[ci], spec["kind"] == "decision")
                scored.append((spec, policies))
            # All architecture, calibration/weighting and cutoff choices precede outer inference.
            winners = {policy: select(scored, policy) for policy in m.POLICIES}
            base_winners = {policy: select([v for v in scored if v[0]["kind"] == "base"], policy)
                            for policy in m.POLICIES}
            for ci, (spec, policies) in enumerate(scored):
                model = engine.fit(spec, train, test)
                p = m.predict(model, data, test)
                all_scores[si, ci, test] = p
                for pi, policy in enumerate(m.POLICIES):
                    t = policies[policy]["threshold"]
                    cutoffs[si, ci, pi, test] = t
                    decisions[si, ci, pi, test] = p >= t
                    fold_metrics.append({"seed": seed, "fold": fold, "method": spec["id"],
                                         "policy": policy, **m.metrics(y[test], p, p >= t)})
                    if winners[policy]["id"] == spec["id"]:
                        selected_scores[si, pi, test] = p
                        selected_decisions[si, pi, test] = p >= t
                    if base_winners[policy]["id"] == spec["id"]:
                        baseline_selected_scores[si, pi, test] = p
                        baseline_selected_decisions[si, pi, test] = p >= t
                joblib.dump({"model": model, "thresholds": policies,
                             "training_subjects": ids[train], "evaluation_subjects": ids[test],
                             "seed": seed, "fold": fold, "spec": spec}, folder / f"{ci:03d}.joblib", compress=3)
            audit = {"seed": seed, "fold": fold, "training_subjects": ids[train].tolist(),
                     "held_out_subjects": ids[test].tolist(),
                     "inner_splits": [{"train": ids[a].tolist(), "validation": ids[b].tolist()} for a, b in inner_splits],
                     "winners": {k: v["id"] for k, v in winners.items()},
                     "baseline_winners": {k: v["id"] for k, v in base_winners.items()},
                     "inner_selection": [{"method": spec["id"], "policies": policies} for spec, policies in scored]}
            selection_audit.append(audit)
            write(output / "scopes" / f"seed_{seed}_fold_{fold}.json", engine.scopes)
            np.savez_compressed(output / "scopes" / f"seed_{seed}_fold_{fold}_inner_private.npz",
                                training_indices=train, inner_scores=inner_matrix)
            print(f"seed={seed} outer_fold={fold} complete; {c} methods; "
                  f"cached base fits={len(engine.models)}; elapsed={time.monotonic() - start:.1f}s", flush=True)
        evaluated = folds == 1 if smoke else np.ones(n, dtype=bool)
        if not np.isfinite(all_scores[si, :, evaluated]).all() or not np.isfinite(selected_scores[si, :, evaluated]).all():
            raise ValueError("Incomplete held-out prediction coverage")
        for ci, spec in enumerate(specs):
            for pi, policy in enumerate(m.POLICIES):
                condition_metrics.append({"seed": seed, "method": spec["id"], "kind": spec["kind"], "policy": policy,
                                          **m.metrics(y[evaluated], all_scores[si, ci, evaluated], decisions[si, ci, pi, evaluated])})
                if spec["kind"] == "base":
                    condition_metrics.append({"seed": seed, "method": spec["id"], "kind": "base", "policy": "fixed50",
                                              **m.metrics(y[evaluated], all_scores[si, ci, evaluated], all_scores[si, ci, evaluated] >= .5)})
        for pi, policy in enumerate(m.POLICIES):
            for name, ps, ds in (("nested_selected", selected_scores, selected_decisions),
                                  ("nested_best_individual", baseline_selected_scores, baseline_selected_decisions)):
                condition_metrics.append({"seed": seed, "method": name, "kind": "selection_procedure", "policy": policy,
                                          **m.metrics(y[evaluated], ps[si, pi, evaluated], ds[si, pi, evaluated])})
    np.savez_compressed(output / "oof_predictions_private.npz", subjects=ids, labels=y, folds=folds,
                        seeds=seeds, methods=[s["id"] for s in specs], policies=m.POLICIES,
                        scores=all_scores, decisions=decisions, thresholds=cutoffs,
                        nested_scores=selected_scores, nested_decisions=selected_decisions,
                        baseline_selected_scores=baseline_selected_scores,
                        baseline_selected_decisions=baseline_selected_decisions)
    write(output / "selection_audit_private.json", selection_audit)
    write(output / "metrics.json", condition_metrics)
    write(output / "fold_metrics.json", fold_metrics)
    result = {"status": "SMOKE_PASS" if smoke else "COMPLETED",
              "subjects": n, "anemia": int(y.sum()), "non_anemia": int((y == 0).sum()),
              "methods": c, "policies": list(m.POLICIES), "seeds": seeds,
              "outer_folds": 1 if smoke else 5, "seconds": time.monotonic() - start,
              "outer_labels_used_for_selection": False}
    write(output / "completion.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to((ROOT / "data/processed").resolve()):
        raise ValueError("Require a new private output directory")
    if subprocess.run(["git", "check-ignore", "-q", str(output / "metrics.json")], cwd=ROOT).returncode:
        raise ValueError("Clinical output must remain ignored")
    os.umask(0o077)
    output.mkdir(parents=True)
    threadpool_limits(1)
    data = inputs.load(output, args.decision.resolve())
    specs = m.specifications()
    if args.smoke:
        wanted = [s for s in specs if s["kind"] == "base"]
        wanted += [next(s for s in specs if s["kind"] == kind and s.get("a", "eye") == "eye"
                        and s.get("b", "nail") == "nail" and (kind != "stack" or s["model"] == "lr2"))
                   for kind in ("decision", "prob", "feature", "stack")]
        wanted += [next(s for s in specs if s["kind"] == "prob" and s["calibration"] == "sigmoid")]
        specs = wanted
    seeds = [20261029] if args.smoke else [20261029, 20261030, 20261031]
    configuration = {"specifications": specs, "seeds": seeds, "inner_folds": 3,
                     "outer_folds": "unchanged five patient folds", "constraints": {"specificity": .7, "referral_rate": .4},
                     "policies": m.POLICIES, "primary_policy": "joint50",
                     "selection": "Full-pipeline inner OOF validation; independently choose method and threshold inside each outer training fold.",
                     "score_convention": "Probabilities where supported; sigmoid of uncalibrated ridge/SVM margin is a ranking score, not a calibrated probability.",
                     "source_sha256": {p.name: inputs.digest(p) for p in Path(__file__).parent.glob("*.py")}}
    write(output / "configuration.json", configuration)
    write(output / "environment.json", {"python": sys.version, "platform": platform.platform(),
          "packages": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "scikit-learn", "lightgbm", "joblib")},
          "argv": sys.argv, "threads": 1, "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    for p in Path(__file__).parent.glob("*.py"):
        shutil.copy2(p, snapshot / p.name)
    shutil.copy2(args.decision, output / "owner_provenance_decision.json")
    print(json.dumps(reproduce(data, output / "baseline_reproduction")), flush=True)
    print(json.dumps(evaluate(data, output, specs, seeds, args.smoke)), flush=True)


if __name__ == "__main__":
    main()
