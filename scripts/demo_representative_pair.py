"""Run the saved matched screening models on one previously reviewed development pair."""
from __future__ import annotations

import argparse
import csv
import json
import runpy
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/exploratory/representative_robustness"))
from shared import Gate, verify_design
from nail import _embed, _network
from experiments.fusion.dual_site_optimization import modeling
from src.local_color_features import color_features, local_pixels
from src.local_eyelid_validation import load_manual_pair

SEED = 20261029
METHODS = {"eyelid": "base__e4", "nail": "base__nail",
           "fusion": "prob__e4__nail__geometric__raw__0.5"}


def artifact_reader(gate: Gate, manifest_path: str):
    manifest = json.loads(gate(ROOT / manifest_path).read_text())
    pin, = manifest["hash_manifests"]
    ledger = gate(ROOT / pin["path"], pin["sha256"])
    expected = json.loads(ledger.read_text())

    def read(name: str) -> Path:
        entry = expected[name]
        return gate(ledger.parent / name, entry["sha256"] if isinstance(entry, dict) else entry)

    return read


def reviewed_inputs(gate: Gate, eye_path: Path, nail_path: Path, aug):
    manifest = ROOT / "data/raw/local/annotations/manifests/annotation_manifest.csv"
    with gate(manifest).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = []
    for site, path in (("eyelid", eye_path), ("nail", nail_path)):
        matches = [r for r in rows if r["modality"] == site and
                   (ROOT / r["annotation_image_path"]).resolve() == path.resolve()]
        if len(matches) != 1:
            raise ValueError(f"The {site} image must identify one registered anatomical input")
        row = matches[0]
        if row["annotation_status"] != "approved" or row["reviewed_status"] != "approved":
            raise ValueError("The input requires an approved anatomical review")
        for field, digest in (("annotation_image_path", "annotation_image_sha256"),
                              ("source_image_path", "original_source_sha256"),
                              ("mask_path", "mask_sha256"), ("roi_path", "roi_sha256")):
            gate(ROOT / row[field], row[digest])
        selected.append(row)
    eye, nail = selected
    subject = eye["subject_id"]
    if subject != nail["subject_id"]:
        raise ValueError("The two images must belong to the same participant")

    # Resolve the actual reviewed central mask from the frozen source inventory.
    inventory = json.loads(aug("audit/input_source_inventory.json").read_text())
    matches = [r for r in inventory if Path(r["path"]).name == "reviewed_mask.png"
               and Path(r["path"]).parent.name.startswith(subject + "_")]
    if len(matches) != 1:
        raise ValueError("The frozen nail inventory must contain one reviewed central mask")
    mask_record = matches[0]
    mask_path = gate(Path(mask_record["path"]), mask_record["sha256"])
    rgb, mask = load_manual_pair(eye_path, ROOT / eye["mask_path"])
    eye_features = color_features(rgb, mask)["robust"][None, :]
    managed, plate, rendering = local_pixels(ROOT, nail)
    with Image.open(mask_path) as image:
        central = np.asarray(image)
    if central.shape != plate.shape or np.any((central > 0) & (plate == 0)):
        raise ValueError("The reviewed nail input is outside its full-plate mask")
    geometry = runpy.run_path(str(aug("augmentation.py")))
    canvas, _ = geometry["canvas"](managed, central)
    network = _network(gate)
    features = {"eye": eye_features, "nail": _embed(network, canvas[None, ...])}
    return subject, features, rendering["color_policy"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eyelid-image", type=Path, required=True)
    parser.add_argument("--nail-image", type=Path, required=True)
    args = parser.parse_args()
    verify_design()
    torch.set_num_threads(1)
    gate = Gate()
    aug = artifact_reader(gate, "experiments/nail/n_aug/manifest.json")
    matched = artifact_reader(gate, "experiments/fusion/dual_site_optimization/manifest.json")
    subject, features, rendering = reviewed_inputs(gate, args.eyelid_image, args.nail_image, aug)
    config = json.loads(matched("evaluation/configuration.json").read_text())
    gate(Path(modeling.__file__), config["source_sha256"]["modeling.py"])
    results = {}
    with np.load(matched("evaluation/oof_predictions_private.npz"), allow_pickle=False) as saved:
        positions = np.flatnonzero(saved["subjects"] == subject)
        if len(positions) != 1:
            raise ValueError("The reviewed pair must belong to the registered matched cohort")
        pos = positions[0]
        fold = int(saved["folds"][pos])
        seed_idx, = np.flatnonzero(saved["seeds"] == SEED)
        policy_idx, = np.flatnonzero(saved["policies"] == "joint50")
        for site, method in METHODS.items():
            index, = np.flatnonzero(saved["methods"] == method)
            name = f"evaluation/models/seed_{SEED}/fold_{fold}/{index:03d}.joblib"
            model = joblib.load(matched(name))
            if (subject in model["training_subjects"] or subject not in model["evaluation_subjects"]
                    or model["spec"]["id"] != method or model["seed"] != SEED or model["fold"] != fold):
                raise ValueError("The registered held-out checkpoint does not match this input")
            score = float(modeling.predict(model["model"], features, np.array([0]))[0])
            cutoff = model["thresholds"]["joint50"]["threshold"]
            np.testing.assert_allclose(score, saved["scores"][seed_idx, index, pos], rtol=0, atol=1e-6)
            if (cutoff != saved["thresholds"][seed_idx, index, policy_idx, pos]
                    or (score >= cutoff) != bool(saved["decisions"][seed_idx, index, policy_idx, pos])):
                raise ValueError(f"The {site} cutoff or decision differs from its saved evaluation")
            results[site] = {"checkpoint": name, "screening_score": score,
                             "cutoff": cutoff, "screen_positive": score >= cutoff}
    np.testing.assert_allclose(results["fusion"]["screening_score"],
                               np.sqrt(results["eyelid"]["screening_score"] * results["nail"]["screening_score"]),
                               rtol=0, atol=1e-12)
    gate.unchanged()
    print(json.dumps({"status": "PASS", "input": "previously reviewed development pair",
                      "fold": fold, "seed": SEED, "policy": "joint50", "eye_features": 18,
                      "nail_embedding": 576, "nail_components": 8, "nail_rendering": rendering,
                      "results_private": results, "checks": "three held-out scores and decisions verified"},
                     indent=2))


if __name__ == "__main__":
    main()
