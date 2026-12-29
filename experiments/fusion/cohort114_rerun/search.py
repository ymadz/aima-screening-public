"""Rerun the registered 299-method fusion search on 113 (check) and 114.

Run after run.py. The search itself is the original evaluate() function. Aggregates only.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("refit114", HERE / "run.py")
refit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refit)
ROOT, m, inputs = refit.ROOT, refit.m, refit.inputs

from experiments.fusion.dual_site_optimization import run as search  # noqa: E402
from src import local_nail_corrected_glare_classifier as colour_study  # noqa: E402

OUT = refit.OUT / "fusion_search"


def color_inputs(subjects: list[str]) -> dict[str, np.ndarray]:
    """Rectangle RGB21, reviewed-region RGB21 and Lab medians, as in the earlier color study."""
    with (refit.ANNOTATIONS / "annotation_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = {r["subject_id"]: r for r in refit.csv.DictReader(handle) if r["modality"] == "nail"}
    items = {i["subject_id"]: i for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"]}
    out: dict[str, list] = {"rgb": [], "rgb_corrected": [], "nail_lab": []}
    for subject in subjects:
        _, managed, approved, _ = colour_study.color.render_pair(ROOT, manifest[subject])
        revision, _ = refit.review.latest_revision(refit.review.DEFAULT_OUTPUT, "reviewer_a", subject)
        item = items[subject]
        _, png = refit.review.roi_and_mask(revision["review"]["points"], item["width"], item["height"])
        corrected = np.asarray(refit.Image.open(refit.io.BytesIO(png))).copy()
        yy, xx = np.nonzero(colour_study.central_rectangle(approved))
        box = managed[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        out["rgb"].append(np.concatenate([np.percentile(box[:, :, c].ravel(), (5, 15, 25, 50, 75, 85, 95))
                                          for c in range(3)]))
        out["rgb_corrected"].append(colour_study.patch_features(managed, corrected))
        out["nail_lab"].append(colour_study.lab_medians(managed, corrected == 255))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def main() -> None:
    os.umask(0o077)
    threadpool_limits(1)
    OUT.mkdir()
    people = refit.clinical()
    reviewed = sorted(i["subject_id"] for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"])
    with np.load(refit.AUG / "nail_inputs_private.npz", allow_pickle=False) as a:
        previous = a["subjects"].tolist()
    keep = [reviewed.index(s) for s in previous]
    colors = color_inputs(reviewed)
    with np.load(inputs.NAIL / "features.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["subjects"], previous)
        for mine, theirs in (("rgb", "original_rectangle"), ("rgb_corrected", "corrected_roi"),
                             ("nail_lab", "corrected_lab_medians")):
            np.testing.assert_allclose(colors[mine][keep], a[theirs], atol=1e-9, rtol=0)
    embeddings, _ = refit.embed_nails(reviewed)
    embeddings[keep] = np.load(refit.AUG / "feature_cache/nail_original.npy", allow_pickle=False)
    with (inputs.E5 / "subject_folds.csv").open() as handle:
        order = [r["subject_id"] for r in refit.csv.DictReader(handle)]
    with np.load(inputs.E5 / "frozen_features.npz", allow_pickle=False) as a:
        eye = a["cp_classification"].copy()

    specs, seeds = m.specifications(), list(refit.SEEDS)
    completion = {}
    for label, subjects in (("cohort113", previous), ("cohort114", reviewed)):
        index = [reviewed.index(s) for s in subjects]
        data = {"subjects": np.asarray(subjects), "y": np.asarray([people[s][0] for s in subjects]),
                "folds": np.asarray([people[s][1] for s in subjects]),
                "eye": eye[[order.index(s) for s in subjects]], "nail": embeddings[index],
                **{k: v[index] for k, v in colors.items()}}
        out = OUT / label
        out.mkdir()
        search.write(out / "configuration.json", {"specifications": specs, "seeds": seeds})
        with open(out / "progress.log", "w") as log, contextlib.redirect_stdout(log):
            completion[label] = search.evaluate(data, out, specs, seeds, False)
        print(label, completion[label]["status"], flush=True)
        if label == "cohort113":
            saved = ROOT / "data/processed/representative/fusion/dual_site_optimization/evaluation/metrics.json"
            old = json.loads(saved.read_text())
            new = json.loads((out / "metrics.json").read_text())
            keyed = {(r["seed"], r["method"], r["policy"]): r for r in old}
            differing = sum(any(r[f] != keyed[r["seed"], r["method"], r["policy"]][f]
                                for f in ("tp", "fp", "fn", "tn")) for r in new)
            worst = max(abs(r["auroc"] - keyed[r["seed"], r["method"], r["policy"]]["auroc"]) for r in new)
            print(f"113 check: {len(new)} rows, {differing} with different counts, max AUROC difference {worst:.2e}",
                  flush=True)
            if len(new) != len(old) or differing or worst > 1e-9:
                raise ValueError("113 search was not reproduced")
    rows = json.loads((OUT / "cohort114/metrics.json").read_text())
    nested = [{k: r[k] for k in ("seed", "method", "tp", "fn", "tn", "fp", "auroc")} for r in rows
              if r["method"].startswith("nested") and r["policy"] == "joint50"]
    print(json.dumps(nested), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
