"""Degraded-image tests and clean paired statistics for the 113 and 114 refits.

Run after run.py. Degradation, scoring, bootstrap and test code are reused from the
original studies; the 113 output must match their saved tables. Aggregates only are printed.
"""
from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import traceback
import types
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROBUST = ROOT / "experiments/exploratory/representative_robustness"
INFERENCE = ROOT / "generated/chapter4-targeted-2026-12-13.Jg9ETB/analysis"
SAVED = ROOT / "data/processed/representative/robustness/2026-11-25_v2"


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


refit = module("refit114", HERE / "run.py")
sys.path.insert(0, str(ROBUST))
shared, evaluate, eye_code, nail_code, fusion_code = (
    importlib.import_module(n) for n in ("shared", "evaluate", "eyelid", "nail", "fusion"))
runner = module("robust_runner", ROBUST / "run.py")
from experiments.fusion.dual_site_optimization import analyze  # noqa: E402

OUT = refit.OUT / "robustness"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def same_tables(new: Path, old: Path, keys: tuple, keep=lambda r: True) -> float:
    """Largest numeric difference between matching rows of two aggregate tables."""
    previous = {tuple(r[k] for k in keys): r for r in read_csv(old) if keep(r)}
    current = {tuple(r[k] for k in keys): r for r in read_csv(new) if keep(r)}
    if not current or set(previous) != set(current):
        raise ValueError("Table rows differ")
    worst = 0.
    for key, row in current.items():
        for field, value in row.items():
            try:
                worst = max(worst, abs(float(value) - float(previous[key][field])))
            except ValueError:
                if value != previous[key][field]:
                    raise ValueError("Table text differs")
    return worst


def clean_tests(out: Path, subjects, data, nail, runs, results, rows) -> None:
    """Execute the 5,000-resample analysis script unchanged except for the cohort size."""
    out.mkdir()
    y, folds = data["y"], data["folds"]
    clean = {"Nail Original85": (subjects, y, folds, nail["score"], None, nail["decision"])}
    seed = refit.SEEDS[0]
    for label, key in (("Matched eyelid", "matched_eyelid"), ("Matched nail", "matched_nail"),
                       ("Geometric fusion", "fusion")):
        score = results[key, seed, "clean", "clean", "", None].score
        cutoff = runs[seed][key]["threshold"]
        clean[label] = (subjects, y, folds, score, cutoff, score >= cutoff)
    fake = types.ModuleType("common")
    fake.__dict__.update(
        np=np, csv=csv, json=json, Path=Path, OUT=out, STAMPS={}, clean=lambda: clean,
        bundle=lambda _: (None, lambda name: name), csvrows=lambda _: rows,
        write=lambda name, table: write_csv(out / name, table),
        dump=lambda name, value: (out / name).write_text(json.dumps(value)))
    sys.modules["common"] = fake
    source = (INFERENCE / "inference.py").read_text()
    n, positives = len(y), int(y.sum())
    for old, new in (("len(u)==113 and y.sum()==18", f"len(u)=={n} and y.sum()=={positives}"),
                     ("(3, 10, 113, 2)", f"(3, 10, {n}, 2)")):
        if source.count(old) != 1:
            raise ValueError("Analysis script changed")
        source = source.replace(old, new)
    stdout = sys.stdout
    with open(os.devnull, "w") as quiet:
        sys.stdout = quiet
        try:
            exec(compile(source, "inference.py", "exec"), {"__name__": "inference_replay"})
        finally:
            sys.stdout = stdout


def main() -> None:
    os.umask(0o077)
    threadpool_limits(1)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir()
    shared.verify_design()
    people = refit.clinical()
    reviewed = sorted(i["subject_id"] for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"])
    with np.load(refit.AUG / "nail_inputs_private.npz", allow_pickle=False) as a:
        previous = a["subjects"].tolist()
    embeddings, payload = refit.embed_nails(reviewed)
    embeddings[[reviewed.index(s) for s in previous]] = np.load(
        refit.AUG / "feature_cache/nail_original.npy", allow_pickle=False)
    import src  # the E4 transformer must resolve to its sealed snapshot, not the sibling checkout
    for entry in [p for p in src.__path__ if "exp05" in p]:
        src.__path__.remove(entry)
    eyes = eye_code.load(shared.Gate())
    eye_lookup = {s: i for i, s in enumerate(eyes.subjects.tolist())}
    degraded_eyes, degraded_nails = {}, {}
    nails = types.SimpleNamespace(subjects=np.asarray(reviewed), features=embeddings, payload=payload)
    for kind, level, _, amount, seed in shared.conditions():
        degraded_eyes[kind, level, seed] = eye_code.degrade(eyes, kind, amount, seed)
        degraded_nails[kind, level, seed] = nail_code.degrade(nails, kind, amount, seed)
        print("degraded", kind, level, seed or "", flush=True)

    summaries = {}
    for label, subjects in (("cohort113", previous), ("cohort114", reviewed)):
        out = OUT / label
        out.mkdir()
        ids = np.asarray(subjects)
        keep = [reviewed.index(s) for s in subjects]
        data = {"subjects": ids, "y": np.asarray([people[s][0] for s in subjects]),
                "folds": np.asarray([people[s][1] for s in subjects]),
                "eye": np.asarray([people[s][2] for s in subjects]), "nail": embeddings[keep]}
        y, folds = data["y"], data["folds"]
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            nail = refit.standalone_nail(data, Path(scratch))
            fused = refit.matched(data, Path(scratch))
            runs, results = {}, {}
            for seed in refit.SEEDS:
                runs[seed] = {}
                for new, old in (("matched_eyelid", "eyelid_control"), ("matched_nail", "nail_control"),
                                 ("fusion", "fusion")):
                    models = {f: joblib.load(Path(scratch) / f"{old}_seed_{seed}_fold_{f}.joblib")
                              for f in range(1, 6)}
                    threshold = np.asarray(fused[old, seed]["cutoffs"])[folds - 1]
                    runs[seed][new] = {"threshold": threshold, "models": models}
                    results[new, seed, "clean", "clean", "", None] = evaluate.Prediction(
                        ids, y, folds, fused[old, seed]["score"], threshold)
            heads = {f: joblib.load(Path(scratch) / f"nail_original85_fold_{f}.joblib") for f in range(1, 6)}
        nail_cutoff = np.asarray(nail["cutoffs"])[folds - 1]
        results["nail", None, "clean", "clean", "", None] = evaluate.Prediction(
            ids, y, folds, nail["score"], nail_cutoff)
        matched = fusion_code.Fusion(ids, y, folds, np.asarray([eye_lookup[s] for s in subjects]),
                                     np.arange(len(subjects)), runs, {})
        sites = {"eyelid": eyes, "nail": types.SimpleNamespace(features=data["nail"])}
        for kind, level, _, _, seed in shared.conditions():
            new = {"eyelid": degraded_eyes[kind, level, seed], "nail": degraded_nails[kind, level, seed][keep]}
            score = np.full(len(y), np.nan)
            for f, head in heads.items():
                score[folds == f] = nail_code._predict(head, new["nail"][folds == f])
            results["nail", None, "nail_only", kind, level, seed] = evaluate.Prediction(
                ids, y, folds, score, nail_cutoff)
            runner.evaluate_fusion(fusion_code, matched, results, sites, new, kind, level, seed)
        evaluate.export(results, out)
        rows = [{k: "" if v is None else str(v) for k, v in row.items()}
                for row in runner.prediction_rows(results)]
        clean_tests(out / "clean_tests", ids.tolist(), data, nail, runs, results, rows)

        y_bootstrap = {name: (np.asarray([fused[key, s]["score"] for s in refit.SEEDS]),
                              np.asarray([fused[key, s]["decision"] for s in refit.SEEDS]))
                       for name, key in (("nail", "nail_control"), ("fusion", "fusion"))}
        uncertainty = analyze.bootstrap(y, y_bootstrap, "nail")
        (out / "three_seed_bootstrap.json").write_text(json.dumps(uncertainty, indent=2) + "\n")

        if label == "cohort113":
            keys = ("model", "model_seed", "scenario", "kind", "level", "metric")
            mine = lambda r: r["model"] != "eyelid"
            checks = {"degradation_max_difference": same_tables(
                out / "condition_summary.csv", SAVED / "condition_summary.csv", keys, mine)}
            for name, cols in (("matched_clean_pairs", ("endpoint", "model", "reference")),
                               ("matched_clean_omnibus", ("endpoint",)),
                               ("degradation_changes", ("kind", "level", "endpoint", "model"))):
                checks[name] = same_tables(out / "clean_tests" / f"{name}.csv",
                                           INFERENCE / f"{name}.csv", cols)
            print("113 matches saved tables:", checks, flush=True)
            if max(checks.values()) > 1e-9:
                raise ValueError("113 statistics were not reproduced")
        summaries[label] = {
            "three_seed_fusion_minus_nail": uncertainty["results"]["fusion"]["paired_difference_vs_nail"],
            "clean_pairs": read_csv(out / "clean_tests/matched_clean_pairs.csv"),
            "clean_omnibus": read_csv(out / "clean_tests/matched_clean_omnibus.csv"),
            "sensitivity_by_condition": [
                {k: r[k] for k in ("model", "scenario", "kind", "level", "value", "delta", "delta_ci_low",
                                   "delta_ci_high")}
                for r in read_csv(out / "condition_summary.csv")
                if r["metric"] == "sensitivity" and (
                    (r["model"] == "fusion" and r["scenario"] == "both" and r["model_seed"] == str(refit.SEEDS[0]))
                    or r["model"] == "nail")]}
    (OUT / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
