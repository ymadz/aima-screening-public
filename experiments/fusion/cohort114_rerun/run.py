"""Refit the representative nail and matched fusion models with all 114 reviewed nails.

The 113-person results are rebuilt first and must equal the saved ones. Models, folds,
settings and cutoff rules are imported from the original studies. Only aggregates are
printed; participant-level output stays in the ignored private run directory.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parents[3]
AUG = ROOT / "data/processed/representative/fingernail/n_aug"
sys.path[:0] = [str(ROOT), str(AUG)]
import run_study as nail_study  # noqa: E402
from augmentation import canvas, normalized  # noqa: E402
from experiments.fusion.dual_site_optimization import inputs, modeling as m  # noqa: E402
from src import central_nail_roi_review as review  # noqa: E402
from src.local_color_features import local_pixels  # noqa: E402

OUT = ROOT / "data/processed/cohort114_rerun_2026-12-16"
ANNOTATIONS = review.REGISTER.parent
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth"
WEIGHTS_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
SEEDS = (20261029, 20261030, 20261031)
METHODS = {"eyelid_control": "base__e4", "nail_control": "base__nail",
           "fusion": "prob__e4__nail__geometric__raw__0.5"}
receipts: list[dict] = []


def gate(path: Path, expected: str | None = None) -> Path:
    stat = path.stat()
    sha = review.sha256(path)
    receipts.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha})
    if expected and sha != expected:
        raise ValueError("Protected input changed")
    return path


def clinical() -> dict:
    """Saved eyelid labels, five folds and Robust18 features for all 119."""
    gate(review.METADATA, review.METADATA_SHA256)
    rows = list(csv.DictReader(gate(inputs.E5 / "subject_folds.csv").open()))
    with np.load(gate(inputs.E4 / "features.npz"), allow_pickle=False) as a:
        robust = a["A_robust"].copy()
        np.testing.assert_array_equal(a["labels"], [int(r["label"]) for r in rows])
        np.testing.assert_array_equal(a["folds"], [int(r["fold"]) for r in rows])
    return {r["subject_id"]: (int(r["label"]), int(r["fold"]), robust[i]) for i, r in enumerate(rows)}


def embed_nails(subjects: list[str]) -> tuple[np.ndarray, dict]:
    """Frozen ImageNet embeddings of the latest accepted central region on each nail."""
    items = {i["subject_id"]: i for i in review.load_manifest(review.DEFAULT_OUTPUT)["items"]}
    with gate(ANNOTATIONS / "annotation_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = {r["subject_id"]: r for r in csv.DictReader(handle) if r["modality"] == "nail"}
    canvases = []
    for subject in subjects:
        row, item = manifest[subject], items[subject]
        for path_key, hash_key in (("source_image_path", "original_source_sha256"),
                                   ("annotation_image_path", "annotation_image_sha256"),
                                   ("mask_path", "mask_sha256")):
            gate(review.project_path(row[path_key]), row[hash_key])
        revision, _ = review.latest_revision(review.DEFAULT_OUTPUT, "reviewer_a", subject)
        if revision["review"]["status"] not in {"accepted_unchanged", "corrected"}:
            raise ValueError("Unaccepted central review")
        _, png = review.roi_and_mask(revision["review"]["points"], item["width"], item["height"])
        mask = np.asarray(Image.open(io.BytesIO(png))).copy()
        rgb, full, _ = local_pixels(ROOT, row)
        if np.any((mask > 0) & (full == 0)):
            raise ValueError("Central region leaves the approved plate")
        canvases.append(canvas(rgb, mask))
    network = mobilenet_v3_small(weights=None)
    network.load_state_dict(torch.load(gate(WEIGHTS, WEIGHTS_SHA256), weights_only=True, map_location="cpu"))
    frozen = torch.nn.Sequential(network.features, network.avgpool, torch.nn.Flatten(1)).eval()
    batch = np.asarray([normalized(image) for image, _ in canvases])
    with torch.inference_mode():
        out = [frozen(torch.from_numpy(batch[k:k + 16])).numpy() for k in range(0, len(batch), 16)]
    payload = {"rgb": np.asarray([c[0] for c in canvases]), "masks": np.asarray([c[1] for c in canvases]),
               "network": frozen}
    return np.concatenate(out).astype(np.float64), payload


def standalone_nail(data: dict, folder: Path) -> dict:
    """N_AUG A0/S2 Original85, as in the original evaluate()."""
    y, ids, folds, x = data["y"], data["subjects"], data["folds"], data["nail"]
    color = np.empty((len(y), 0))
    p, t = np.full(len(y), np.nan), np.full(len(y), np.nan)
    cutoffs = []
    for fold in range(1, 6):
        tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner = np.full(len(tr), np.nan)
        for a, b in nail_study.inner_partitions(ids[tr], y[tr]):
            model = nail_study.fit(x[tr[a]], None, y[tr[a]], color[tr[a]], "S2")
            inner[b] = nail_study.predict(model, x[tr[b]], color[tr[b]])
        rule = nail_study.choose_cutoff(y[tr], inner, minimum_specificity=.85, maximum_referral=1.)
        model = nail_study.fit(x[tr], None, y[tr], color[tr], "S2")
        p[va], t[va] = nail_study.predict(model, x[va], color[va]), rule["threshold"]
        cutoffs.append(rule["threshold"])
        joblib.dump(model, folder / f"nail_original85_fold_{fold}.joblib", compress=3)
    np.savez_compressed(folder / "nail_original85_private.npz", subjects=ids, labels=y, folds=folds,
                        score=p, threshold=t, decision=(p >= t).astype(int))
    return {"score": p, "decision": p >= t, "cutoffs": cutoffs}


def matched(data: dict, folder: Path) -> dict:
    """Eyelid control, nail control and raw geometric fusion under the joint50 rule."""
    y, folds = data["y"], data["folds"]
    specs = {name: next(s for s in m.specifications() if s["id"] == key) for name, key in METHODS.items()}
    out = {}
    for seed in SEEDS:
        for name in specs:
            out[name, seed] = {"score": np.full(len(y), np.nan), "decision": np.zeros(len(y), bool), "cutoffs": []}
        for fold in range(1, 6):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            engine = m.Engine(data, seed, train)
            lookup = {v: i for i, v in enumerate(train)}
            for name, spec in specs.items():
                inner = np.full(len(train), np.nan)
                for a, b in engine.split(train):
                    inner[[lookup[v] for v in b]] = m.predict(engine.fit(spec, a, b), data, b)
                cutoff = m.thresholds(y[train], inner)["joint50"]["threshold"]
                model = engine.fit(spec, train, test)
                record = out[name, seed]
                record["score"][test] = m.predict(model, data, test)
                record["decision"][test] = record["score"][test] >= cutoff
                record["cutoffs"].append(cutoff)
                joblib.dump(model, folder / f"{name}_seed_{seed}_fold_{fold}.joblib", compress=3)
    np.savez_compressed(folder / "matched_private.npz", subjects=data["subjects"], labels=y, folds=folds,
                        **{f"{n}_{s}_{k}": v[k] for (n, s), v in out.items() for k in ("score", "decision")})
    return out


def check_113(data: dict, nail: dict, fused: dict) -> dict:
    """Rebuilt 113-person scores and decisions must equal the saved ones."""
    errors = {}
    with np.load(gate(AUG / "conditions/nail_A0_S2_20261028/predictions_private.npz"), allow_pickle=False) as a:
        np.testing.assert_array_equal(a["subjects"], data["subjects"])
        errors["nail_original85"] = float(np.max(np.abs(a["score"] - nail["score"])))
        np.testing.assert_array_equal(a["decision"].astype(bool), nail["decision"])
    saved = ROOT / "data/processed/representative/fusion/dual_site_optimization/evaluation/oof_predictions_private.npz"
    with np.load(gate(saved), allow_pickle=False) as a:
        np.testing.assert_array_equal(a["subjects"], data["subjects"])
        methods, seeds, policies = a["methods"].tolist(), a["seeds"].tolist(), a["policies"].tolist()
        scores, decisions = a["scores"], a["decisions"]
        for (name, seed), record in fused.items():
            si, ci = seeds.index(seed), methods.index(METHODS[name])
            errors[f"{name}_{seed}"] = float(np.max(np.abs(scores[si, ci] - record["score"])))
            np.testing.assert_array_equal(decisions[si, ci, policies.index("joint50")], record["decision"])
    if max(errors.values()) > 1e-9:
        raise ValueError("Saved 113-person scores were not reproduced")
    return {"max_score_error": max(errors.values()), "decisions_identical": True}


def summarize(data: dict, nail: dict, fused: dict) -> dict:
    y, folds = data["y"], data["folds"]
    result = {"participants": int(len(y)), "anemia": int(y.sum()),
              "folds_anemia_non_anemia": [[int(y[folds == f].sum()), int((y[folds == f] == 0).sum())]
                                          for f in range(1, 6)]}
    for label, record in [("nail_original85", nail), *((f"{n}_{s}", v) for (n, s), v in fused.items())]:
        full = m.metrics(y, record["score"], record["decision"])
        result[label] = {k: full[k] for k in ("tp", "fn", "tn", "fp", "sensitivity", "specificity",
                                              "accuracy", "auroc", "ap", "referral_rate")}
        result[label]["cutoffs"] = [round(float(c), 4) for c in record["cutoffs"]]
    return result


def main() -> None:
    os.umask(0o077)
    torch.set_num_threads(1)
    threadpool_limits(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True)
    review.verify(review.DEFAULT_OUTPUT)
    people = clinical()
    reviewed = sorted(i["subject_id"] for i in review.load_manifest(review.DEFAULT_OUTPUT)["items"])
    with np.load(gate(AUG / "nail_inputs_private.npz"), allow_pickle=False) as a:
        previous = a["subjects"].tolist()
        np.testing.assert_array_equal(a["labels"], [people[s][0] for s in previous])
        np.testing.assert_array_equal(a["folds"], [people[s][1] for s in previous])
    if len(reviewed) != 114 or len(previous) != 113 or not set(previous) < set(reviewed) or previous != sorted(previous):
        raise ValueError("Unexpected cohort membership or order")
    embeddings, _ = embed_nails(reviewed)
    saved = np.load(gate(AUG / "feature_cache/nail_original.npy"), allow_pickle=False)
    kept = [reviewed.index(s) for s in previous]
    drift = float(np.max(np.abs(embeddings[kept] - saved)))
    if drift > 1e-5:
        raise ValueError("Rebuilt nail embeddings differ from the saved ones")
    embeddings[kept] = saved
    summaries = {"embedding_max_difference_113": drift}
    for label, subjects in (("cohort113", previous), ("cohort114", reviewed)):
        folder = OUT / label
        folder.mkdir()
        data = {"subjects": np.asarray(subjects), "y": np.asarray([people[s][0] for s in subjects]),
                "folds": np.asarray([people[s][1] for s in subjects]),
                "eye": np.asarray([people[s][2] for s in subjects]),
                "nail": embeddings[[reviewed.index(s) for s in subjects]]}
        nail, fused = standalone_nail(data, folder), matched(data, folder)
        if label == "cohort113":
            summaries["reproduction"] = check_113(data, nail, fused)
            print("113 reproduced:", summaries["reproduction"], flush=True)
        summaries[label] = summarize(data, nail, fused)
    (OUT / "input_fingerprints.json").write_text(json.dumps(receipts, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
