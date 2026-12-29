"""Execute only saved-model inference on new, private experiment outputs."""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib import import_module, metadata
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from zoneinfo import ZoneInfo

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from shared import (DESIGN, HOME, METADATA_SHA, ROOT, Gate, assert_replay,
                    conditions, score_site, sha256, verify_design, write_json)
from evaluate import (Prediction, as_key, export, metrics, paired,
                      scenario_controls, write_csv)

SITES = ("eyelid", "nail")
PRIVATE = ROOT / "data/processed"
PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib", "lightgbm", "torch",
            "torchvision", "Pillow", "opencv-python", "matplotlib", "threadpoolctl")


def timestamp():
    return datetime.now(ZoneInfo("Asia/Manila")).isoformat(timespec="seconds")


def frozen_labels(gate):
    from src import local_annotation_manifest as annotation
    from src.local_eyelid_readiness import recompute_labels

    gate(annotation.FROZEN, METADATA_SHA)
    for path in (annotation.PROVENANCE, annotation.PRIOR_MANIFEST):
        gate(path)
    policy = gate(PRIVATE / "local_cohort_who2024_2026-10-08/who_label_config.json")
    rows, _, source_hash, _ = annotation.verify_metadata()
    _, labels = recompute_labels(rows, json.loads(policy.read_text()), source_hash)
    return labels


def check_clean(name, arm, score, thresholds, labels, expected):
    if len(set(arm.subjects)) != len(arm.subjects) or set(arm.folds) != set(range(1, 6)):
        raise ValueError(f"Invalid held-out participants or folds for {name}")
    np.testing.assert_array_equal(arm.labels, [labels[subject] for subject in arm.subjects])
    reference = metrics(arm.labels, score, thresholds, np.ones((1, len(arm.labels)), dtype=int))
    computed = {key: value[0].item() for key, value in reference.items()}
    n = len(arm.labels)
    positives = int(arm.labels.sum())
    group = name if name in SITES else "matched"
    if [n, positives, n - positives] != DESIGN["cohorts"][group]:
        raise ValueError(f"Unexpected clean cohort for {name}")
    if expected is not None:
        np.testing.assert_array_equal([computed[key] for key in ("tp", "fn", "fp", "tn")], expected)
    return {"n": n, "n_anemia": positives, "n_non_anemia": n - positives, **computed}


def report_errors(errors, name, operation):
    errors[name] = {"stage": operation, "traceback": traceback.format_exc()}
    print(f"{name}: {operation} blocked\n{errors[name]['traceback']}", flush=True)


def run(out, clean_only):
    verify_design()
    if not out.is_relative_to(PRIVATE.resolve()) or out == PRIVATE.resolve():
        raise ValueError("Choose an unused directory under ignored data/processed")
    if subprocess.run(["git", "check-ignore", "-q", str(out)], cwd=ROOT).returncode != 0:
        raise ValueError("Output must be ignored by Git")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot = out / "source_snapshot"
    snapshot.mkdir()
    modules = sorted([*HOME.glob("*.py"), HOME / "DESIGN.md", HOME / "design.json"])
    for path in modules:
        shutil.copy2(path, snapshot)
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    write_json(out / "execution.json", {
        "started_at": timestamp(), "argv": [sys.executable, *sys.argv], "cwd": str(Path.cwd()),
        "head_at_execution": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": sys.version, "platform": platform.platform(), "packages": packages,
        "source_hashes": {p.name: sha256(snapshot / p.name) for p in modules},
        "uses_saved_models": True, "fits_models": False, "threads": 1,
    })
    gate = Gate()
    labels = frozen_labels(gate)
    receipts, errors, results, sites, scorers = {}, {}, {}, {}, {}
    for name in SITES:
        try:
            module = import_module(name)
            if name == "nail":
                import torch
                torch.set_num_threads(1)
            with threadpool_limits(limits=1):
                site = module.load(gate)
            fresh = score_site(site, site.features)
            max_error = assert_replay(fresh, site.reference_scores, site.thresholds,
                                      DESIGN["clean_score_tolerance"][name])
            record = check_clean(name, site, fresh, site.thresholds, labels,
                                 DESIGN["clean_confusion_tp_fn_fp_tn"][name])
            results[(name, None, "clean", "clean", "", None)] = Prediction(
                site.subjects, site.labels, site.folds, fresh, site.thresholds)
            sites[name], scorers[name] = site, module
            receipts[name] = {**site.receipt, "metrics": record, "score_max_abs_diff": max_error}
            print(f"{name}: clean image and saved model replay passed", flush=True)
        except Exception:
            report_errors(errors, name, "clean gate")
    fusion = None
    if len(sites) == len(SITES):
        try:
            fusion_module = import_module("fusion")
            matched = fusion_module.load(gate, sites["eyelid"], sites["nail"])
            per_seed = {}
            pending = {}
            for seed in DESIGN["fusion_seeds"]:
                scores = fusion_module.score(matched, seed, sites["eyelid"].features, sites["nail"].features)
                for name, score in scores.items():
                    reference = matched.runs[seed][name]
                    threshold = reference["threshold"]
                    max_error = assert_replay(score, reference["score"], threshold,
                                              DESIGN["clean_score_tolerance"]["fusion"])
                    expected = DESIGN["clean_confusion_tp_fn_fp_tn"].get(f"{name}_{seed}")
                    record = check_clean(name, matched, score, threshold, labels, expected)
                    pending[(name, seed, "clean", "clean", "", None)] = Prediction(
                        matched.subjects, matched.labels, matched.folds, score, threshold)
                    per_seed.setdefault(str(seed), {})[name] = {**record, "score_max_abs_diff": max_error}
            results.update(pending)
            fusion = matched
            receipts["fusion"] = {**matched.receipt, "metrics_by_model_seed": per_seed}
            print("fusion: clean matched branches and fusion replay passed for all original seeds", flush=True)
        except Exception:
            report_errors(errors, "fusion", "clean gate")
    else:
        errors["fusion"] = {"stage": "clean gate", "reason": "Both branch clean replays are required"}
    gate.unchanged()
    write_json(out / "clean_verification.json", {
        "completed_at": timestamp(), "passed": receipts, "blocked": errors,
        "clean_only": clean_only,
    })
    if not results:
        write_json(out / "input_fingerprints.json", gate.records)
        return 1
    history = []
    if not clean_only:
        for kind, level, index, amount, seed in conditions():
            new = {}
            for name, site in sites.items():
                try:
                    x = scorers[name].degrade(site, kind, amount, seed)
                    score = score_site(site, x)
                    key = (name, None, f"{name}_only", kind, level, seed)
                    results[key] = Prediction(site.subjects, site.labels, site.folds, score, site.thresholds)
                    new[name] = x
                except Exception:
                    report_errors(errors, str((name, kind, level, seed)), "degraded features")
            if "nail" in new:
                key = ("nail", None, "nail_only", kind, level, seed)
                try:
                    history.append(check_historical(gate, scorers["nail"], index, key, results[key]))
                except Exception:
                    report_errors(errors, str(("historical_nail", kind, level, seed)), "historical agreement")
            if fusion is not None:
                try:
                    evaluate_fusion(fusion_module, fusion, results, sites, new, kind, level, seed)
                except Exception:
                    report_errors(errors, str(("fusion", kind, level, seed)), "matched inference")
            print(f"Degraded inference processed: {kind} {level} {seed or 'deterministic'}", flush=True)
    gate.unchanged()
    write_json(out / "input_fingerprints.json", gate.records)
    write_csv(out / "predictions_private.csv", prediction_rows(results))
    write_csv(out / "historical_nail_agreement.csv", history)
    export(results, out)
    write_json(out / "completion.json", {"completed_at": timestamp(), "prediction_cells": len(results),
                                          "clean_only": clean_only, "errors": errors})
    return int(bool(errors))


def check_historical(gate, module, level_index, key, prediction):
    _, _, _, kind, _, seed = key
    previous = module.historical(gate, kind, level_index, seed or DESIGN["perturbation_seeds"][0])
    paired(prediction, Prediction(*(previous[k] for k in ("subjects", "labels", "folds", "score", "threshold"))))
    np.testing.assert_array_equal(prediction.threshold, previous["threshold"])
    max_error = assert_replay(prediction.score, previous["score"], prediction.threshold, 1e-6)
    current_rank = rankdata(prediction.score)
    prior_rank = rankdata(previous["score"])
    return {**as_key(key), "max_abs_score_error": max_error,
            "same_rank_order": bool(np.array_equal(current_rank, prior_rank)),
            "same_classification": True}


def evaluate_fusion(module, fusion, results, sites, new, kind, level, seed):
    pending = {}
    for model_seed in DESIGN["fusion_seeds"]:
        for scenario, states in DESIGN["scenarios"].items():
            degraded = [name for name, state in zip(SITES, states) if state == "degraded"]
            if not degraded or any(name not in new for name in degraded):
                continue
            features = [new[name] if name in degraded else sites[name].features for name in SITES]
            scores = module.score(fusion, model_seed, *features)
            for model, score in scores.items():
                if model != "fusion" and scenario != model.removeprefix("matched_") + "_only":
                    continue
                threshold = fusion.runs[model_seed][model]["threshold"]
                pending[(model, model_seed, scenario, kind, level, seed)] = Prediction(
                    fusion.subjects, fusion.labels, fusion.folds, score, threshold)
    for key in pending:
        if any(control not in pending and control not in results for control in scenario_controls(key)):
            raise ValueError("Missing corresponding matched branch scores")
    results.update(pending)


def prediction_rows(results):
    for key, prediction in results.items():
        clean = results[(key[0], key[1], "clean", "clean", "", None)]
        branches = [results[control] for control in scenario_controls(key)]
        for i, (sid, label, fold, score, threshold) in enumerate(zip(
                prediction.subjects, prediction.labels, prediction.folds, prediction.score, prediction.threshold)):
            yield {**as_key(key), "subject_id": sid, "label": label, "fold": fold, "score": score,
                   "threshold": threshold, "prediction": int(score >= threshold),
                   "clean_score": clean.score[i], "clean_prediction": int(clean.score[i] >= clean.threshold[i]),
                   "score_change": score - clean.score[i], "margin": score - threshold,
                   "eyelid_score": branches[0].score[i] if branches else "",
                   "nail_score": branches[1].score[i] if branches else ""}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clean-only", action="store_true")
    arguments = parser.parse_args()
    sys.exit(run(arguments.output.resolve(), arguments.clean_only))
