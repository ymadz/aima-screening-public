"""Evaluate a single out-of-fold prediction arm at a time, without fitting."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math

import cv2
import numpy as np
from PIL import Image

from src.local_eyelid_validation import sha256
from .prepare import PRIVATE, ROOT, snapshot, write_json
from .protocol import read_verified_protocol
from .scopes import verify_scopes


def load_freeze(directory, digest):
    directory = directory.resolve()
    if directory.parent != PRIVATE.resolve():
        raise ValueError("Frozen dataset must be in the private study directory")
    freeze = directory / "freeze.json"
    snapshot(freeze, digest)
    ledger = json.loads(freeze.read_text())
    if ledger["eligibility"] != "eligible_only" or ledger["schema_version"] != 1:
        raise ValueError("Unsupported frozen cohort")
    for name, expected in ledger["output_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Frozen dataset receipt must name local files")
        snapshot(directory / name, expected)
    cases = json.loads((directory / "cases.json").read_text())
    scopes = json.loads((directory / "scopes.json").read_text())
    verify_scopes(cases, scopes)
    return cases, scopes


def held_out_predictions(cases, scopes, ledger, freeze_sha):
    """Check coverage and bind each prediction to its declared fit scope."""
    if ledger["freeze_sha256"] != freeze_sha:
        raise ValueError("Prediction ledger used a different dataset freeze")
    by_case = {(c["subject_id"], c["modality"]): c for c in cases}
    fit_ids = {}
    for fit in ledger["fits"]:
        fold, site = str(fit["outer_fold"]), fit["modality"]
        if fit["fit_id"] in fit_ids or site not in {"eyelid", "nail"}:
            raise ValueError("Invalid or duplicate fit identity")
        expected = {s for s in scopes[fold]["train"] if (s, site) in by_case}
        training_ids = fit["train_subjects"]
        if (set(training_ids) != expected or len(training_ids) != len(expected)
                or not set(fit["selection_subjects"]) <= set(scopes[fold]["train"])):
            raise ValueError("Declared model or selection scope leaks or misses an eligible participant")
        fit_ids[fit["fit_id"]] = (fold, site)
    seen = set()
    predictions = []
    for record in ledger["predictions"]:
        key = record["subject_id"], record["modality"]
        fit = fit_ids[record["fit_id"]]
        if key not in by_case or key in seen or fit != (str(by_case[key]["outer_fold"]), key[1]):
            raise ValueError("Duplicate, unknown or in-sample prediction")
        seen.add(key)
        predictions.append((by_case[key], record))
    if seen != set(by_case):
        raise ValueError("Keep exactly one record per eligible case, including every abstention")
    return predictions


def mask_from(path, digest):
    snapshot(path, digest)
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "L" or image.n_frames != 1:
            raise ValueError("Expected a single grayscale PNG")
        values = np.asarray(image)
    if (np.unique(values).size > 2 or ((values != 0) & (values != 255)).any()):
        raise ValueError("Expected a native binary 0/255 PNG")
    return values == 255


def measure(truth, predicted, tolerance_fraction=.005):
    if truth.ndim != 2 or truth.shape != predicted.shape or not truth.any():
        raise ValueError("Prediction and nonempty truth must use the same native coordinates")
    tp = int(np.count_nonzero(truth & predicted))
    n_true, n_pred = int(truth.sum()), int(predicted.sum())
    result = {"dice": 2 * tp / (n_true + n_pred), "iou": tp / (n_true + n_pred - tp),
              "recall": tp / n_true, "precision": tp / n_pred if n_pred else 0.0,
              "relative_area_error": (n_pred - n_true) / n_true,
              "surface_dice": None, "hd95_fraction": None, "empty": n_pred == 0}
    if n_pred:
        diagonal = math.hypot(*truth.shape)
        x, y, w, h = cv2.boundingRect((truth | predicted).astype(np.uint8))
        shapes = [np.pad(mask[y:y+h, x:x+w], 1).astype(np.uint8) for mask in (truth, predicted)]
        edges = [mask ^ cv2.erode(mask, np.ones((3, 3), np.uint8)) for mask in shapes]
        a, b = edges
        ab = cv2.distanceTransform(1-b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[a > 0]
        ba = cv2.distanceTransform(1-a, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[b > 0]
        tolerance = diagonal * tolerance_fraction
        result["surface_dice"] = float(((ab <= tolerance).sum() + (ba <= tolerance).sum()) /
                                       (len(ab) + len(ba)))
        result["hd95_fraction"] = float(max(np.quantile(ab, .95), np.quantile(ba, .95)) / diagonal)
    return result


def evaluate(dataset, freeze_sha, ledger_path, output):
    protocol, protocol_sha = read_verified_protocol(freeze_sha)
    cases, scopes = load_freeze(dataset, freeze_sha)
    if not ledger_path.resolve().is_relative_to(PRIVATE.resolve()) or output.parent.resolve() != PRIVATE.resolve():
        raise ValueError("Prediction inputs and results must stay in private study storage")
    rows = []
    ledger = json.loads(ledger_path.read_text())
    tolerance = protocol["evaluation"]["surface_tolerance_fraction"]
    if ledger["protocol_sha256"] != protocol_sha or ledger["surface_tolerance_fraction"] != tolerance:
        raise ValueError("Held-out ledger disagrees with the locked evaluation protocol")
    for case, prediction in held_out_predictions(cases, scopes, ledger, freeze_sha):
        truth = mask_from(ROOT / case["mask_path"], case["mask_sha256"])
        state = prediction["status"]
        if state == "mask":
            path = (ledger_path.parent / prediction["mask_path"]).resolve()
            if (not path.is_relative_to(ledger_path.parent.resolve())
                    or not path.is_relative_to(PRIVATE.resolve())):
                raise ValueError("Prediction mask must stay within its private run")
            guess = mask_from(path, prediction["mask_sha256"])
        elif state in {"abstained", "failed"}:
            guess = np.zeros_like(truth)
        else:
            raise ValueError("Expected an explicit known prediction status")
        rows.append({"subject_id": case["subject_id"], "modality": case["modality"],
                     "fold": case["outer_fold"], "status": state, **measure(truth, guess, tolerance)})
    summary = {}
    rng = np.random.default_rng(20261204)
    for site in ("eyelid", "nail"):
        group = [r for r in rows if r["modality"] == site]
        dice = np.array([r["dice"] for r in group])
        sample = rng.choice(dice, (2000, len(dice)), replace=True).mean(axis=1)
        metrics = {}
        for key in ("iou", "precision", "recall", "relative_area_error", "surface_dice", "hd95_fraction"):
            values = [row[key] for row in group if row[key] is not None]
            metrics[key] = {"n": len(values), "mean": float(np.mean(values)) if values else None}
        summary[site] = {"subjects": len(group), "status": Counter(x["status"] for x in group),
                         "usable_nonempty": sum(x["status"] == "mask" and not x["empty"] for x in group),
                         "mean_dice": float(dice.mean()),
                         "dice_conditional_bootstrap_ci95": np.quantile(sample, [.025, .975]).tolist(),
                         "metrics": metrics}
    output.mkdir(exist_ok=False, mode=0o700)
    write_json(output / "cases_private.json", rows)
    write_json(output / "summary.json", {"protocol_sha256": protocol_sha,
                                       "surface_tolerance_fraction": tolerance,
                                       "prediction_ledger_sha256": sha256(ledger_path), "sites": summary})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.dataset, args.freeze_sha256, args.ledger, args.output)
    print(json.dumps(result, indent=2))
