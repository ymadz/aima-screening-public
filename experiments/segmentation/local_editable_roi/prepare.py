"""Freeze the eligible-only Phase 1 inventory and produce private QC evidence."""
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path
import argparse
import json
import subprocess
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from src.local_color_features import local_pixels
from src.local_eyelid_validation import (
    load_manual_pair, perceptual_hash, require_duplicate_clearance, sha256, strict_csv,
)
from src.local_nail_patch_extraction import raster_polygon, roi_polygon

from .geometry import preprocess
from .scopes import make_scopes

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
PRIVATE = ROOT / "data/processed/segmentation/local_editable_roi"
ANN = ROOT / "data/masks/local/annotations/manifests"
ELIGIBILITY = ROOT / "data/processed/local_cohort_who2024_2026-10-08/all_subject_eligibility.csv"
REP = ROOT / "data/processed/representative"
DUPLICATES = ROOT / "data/processed/local_eyelid_readiness_2026-10-10_v2"
ASSETS = {
    "source_image_path": "original_source_sha256",
    "annotation_image_path": "annotation_image_sha256",
    "roi_path": "roi_sha256",
    "mask_path": "mask_sha256",
}
SIZES = (256, 384, 512)


def write_json(file, data):
    with file.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def snapshot(path, expected):
    if not path.is_file() or not path.resolve().is_relative_to(ROOT):
        raise ValueError("Pinned file is missing or escapes the workspace")
    before = path.stat()
    digest = sha256(path)
    after = path.stat()
    if digest != expected or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("A pinned file changed. Resolve the source authority before proceeding.")
    return {"exists": True, "size_bytes": before.st_size, "mtime_ns": before.st_mtime_ns,
            "mtime": datetime.fromtimestamp(before.st_mtime, ZoneInfo("Asia/Manila")).isoformat(),
            "sha256": digest}


def unique_index(rows, fields):
    result = {tuple(r[k] for k in fields): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("A source repeats a participant or participant/modality key")
    return result


def check_matched(anchor, labels, cases):
    nail = {c["subject_id"] for c in cases if c["modality"] == "nail"}
    maps = []
    for path in (REP / "fingernail/n_aug/conditions/nail_A0_S2_20261028/predictions_private.npz",
                 REP / "fusion/dual_site_optimization/evaluation/oof_predictions_private.npz"):
        with np.load(path, allow_pickle=False) as data:
            subjects = data["subjects"].astype(str).tolist()
            mapping = dict(zip(subjects, zip(data["folds"].tolist(), data["labels"].tolist())))
        if (len(mapping) != len(subjects) or len(mapping) != 113 or not set(mapping) <= nail
                or any((anchor[s], labels[s]) != pair for s, pair in mapping.items())):
            raise ValueError("Representative matched cohort and segmentation anchor differ")
        maps.append(mapping)
    if maps[0] != maps[1]:
        raise ValueError("Frozen N_AUG and fusion scopes disagree")
    return set(maps[0])


def inventory():
    annotation = strict_csv(ANN / "annotation_manifest.csv")
    keys = ("subject_id", "modality")
    register = unique_index(strict_csv(ANN / "anatomical_review_register.csv"), keys)
    unique_index(annotation, keys)
    eligibility = unique_index(strict_csv(ELIGIBILITY), ("subject_id",))
    eligible = {s for (s,), row in eligibility.items() if row["eligibility_status"] == "eligible"}
    folds = strict_csv(REP / "eyelid/e4/subject_folds.csv")
    anchor = {r["subject_id"]: int(r["fold"]) for r in folds}
    labels = {r["subject_id"]: int(r["label"]) for r in folds}
    if (len(folds) != len(anchor) or set(anchor) != eligible
            or any(int(eligibility[(s,)]["derived_anemia_label"]) != label for s, label in labels.items())):
        raise ValueError("E4 fold authority disagrees with eligible participants")
    cases = []
    for row in annotation:
        subject, modality = row["subject_id"], row["modality"]
        if subject not in eligible:
            continue
        review = register[(subject, modality)]
        if (review["review_status"] != "approved" or row["annotation_status"] != "approved"
                or row["reviewed_status"] != "approved"):
            raise ValueError("Case lacks reviewed approval")
        for path_key, hash_key in ASSETS.items():
            review_hash = "source_image_sha256" if path_key == "source_image_path" else hash_key
            if (row[path_key], row[hash_key]) != (review[path_key], review[review_hash]):
                raise ValueError("Image/ROI/mask linkage and review authority disagree")
        safe_fields = (*keys, *ASSETS, *ASSETS.values())
        cases.append({**{k: row[k] for k in safe_fields}, "outer_fold": anchor[subject]})
    counts = Counter(c["modality"] for c in cases)
    if counts != {"eyelid": 119, "nail": 114}:
        raise ValueError("Eligible anatomy cohort has changed")
    return sorted(cases, key=lambda c: (c["modality"], c["subject_id"])), anchor, labels


def audit_case(row):
    assets = {row[k]: snapshot(ROOT / row[k], row[digest]) for k, digest in ASSETS.items()}
    rgb, mask = load_manual_pair(ROOT / row["annotation_image_path"], ROOT / row["mask_path"])
    # Use the stored TIFF for the duplicate screen so earlier decisions are comparable.
    signature = perceptual_hash(rgb)
    asset_format = Path(row["source_image_path"]).suffix.lower()
    if row["modality"] == "nail":
        rgb, mask, color = local_pixels(ROOT, row)
        color_policy = color["color_policy"]
    else:
        color_policy = "archived_tiff_stored_rgb"
    vertices = roi_polygon((ROOT / row["roi_path"]).read_bytes())
    height, width = mask.shape
    if not np.array_equal(raster_polygon(vertices, (width, height)), mask):
        raise ValueError("Approved Fiji ROI fails exact reproduction")
    selected = mask == 255
    x, y, w, h = cv2.boundingRect(mask)
    gray = cv2.cvtColor(rgb[y:y+h, x:x+w], cv2.COLOR_RGB2GRAY)
    # Standardize the bounding region scale for a descriptive sharpness proxy.
    scale = 256 / max(gray.shape)
    shape = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
    region = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA)
    interior = cv2.resize(mask[y:y+h, x:x+w], shape, interpolation=cv2.INTER_NEAREST_EXACT)
    interior = cv2.erode(interior, np.ones((3, 3), np.uint8)) > 0
    if not interior.any():
        raise ValueError("Native ROI has no interior at the QC scale")
    values = gray[selected[y:y+h, x:x+w]]
    tissue = rgb[selected]
    quality = {
        "source_format": asset_format, "native_dimensions": [height, width],
        "render_policy": color_policy, "foreground_fraction": float(selected.mean()),
        "border_clearance": min(x, y, width-x-w, height-y-h) / float(max(width, height)),
        "median_luma": float(np.median(values)),
        "shadow_fraction": float((values <= 24).mean()),
        "highlight_proxy_fraction": float(((tissue.min(axis=1) >= 230) &
                                           (np.ptp(tissue, axis=1) <= 25)).mean()),
        "clipped_channel_fraction": float((tissue.max(axis=1) >= 254).mean()),
        "laplacian_variance": float(cv2.Laplacian(region, cv2.CV_32F)[interior].var()),
    }
    geometry = {}
    for size in SIZES:
        _, target, valid, box = preprocess(rgb, mask, size)
        restored = box.restore(target) >= .5
        tp = int(np.count_nonzero(restored & selected))
        n_pred = int(restored.sum())
        geometry[str(size)] = {
            "pixels": int(target.sum()), "valid_pixels": int(valid.sum()),
            "native_dice": 2 * tp / (n_pred + int(selected.sum())),
            "native_recall": tp / int(selected.sum()),
            "components": cv2.connectedComponents(target.astype(np.uint8), connectivity=8)[0] - 1,
        }
    return assets, quality, geometry, signature


def duplicate_screen(cases, signatures):
    v2 = strict_csv(DUPLICATES / "duplicate_review.csv")
    reviews = strict_csv(DUPLICATES / "duplicate_review_confirmed_2026-10-10.csv")
    require_duplicate_clearance(v2, reviews)
    distinct = {frozenset([(r["subject_id_a"], r["annotation_image_sha256_a"]),
                           (r["subject_id_b"], r["annotation_image_sha256_b"])]) for r in reviews}
    pairs = []
    for (a, sig_a), (b, sig_b) in combinations(zip(cases, signatures), 2):
        if a["subject_id"] == b["subject_id"]:
            continue
        distance = int(np.count_nonzero(sig_a != sig_b))
        if distance <= 6:
            key = frozenset((r["subject_id"], r["annotation_image_sha256"]) for r in (a,b))
            pairs.append({"subject_a": a["subject_id"], "site_a": a["modality"],
                          "subject_b": b["subject_id"], "site_b": b["modality"],
                          "hamming": distance, "crosses_outer_fold": a["outer_fold"] != b["outer_fold"],
                          "distinct_sources_attested": key in distinct})
    return pairs


def summarize(cases, quality, geometry, duplicates, labels, matched, scopes):
    summary = {"sites": {}, "outer_folds": {}, "screened_pairs": len(duplicates),
               "unresolved_pairs": sum(not d["distinct_sources_attested"] for d in duplicates),
               "unresolved_cross_fold_pairs": sum(d["crosses_outer_fold"] and
                                                    not d["distinct_sources_attested"] for d in duplicates)}
    for fold, scope in scopes.items():
        fold_cases = [c for c in cases if c["outer_fold"] == int(fold)]
        summary["outer_folds"][fold] = {
            "held_out": {site: dict(Counter(str(labels[c["subject_id"]]) for c in fold_cases
                              if c["modality"] == site)) for site in ("eyelid", "nail")},
            "matched": sum(s in matched for s in scope["test"]),
            "inner_min_validation_anemia": {
                site: min(sum(labels[c["subject_id"]] for c in cases if c["modality"] == site
                              and c["subject_id"] in sub["validation"]) for sub in scope["inner"])
                for site in ("eyelid", "nail")},
        }
    for site in ("eyelid", "nail"):
        ids = [i for i,c in enumerate(cases) if c["modality"] == site]
        flags = {"foreground_fraction": "small_roi", "border_clearance": "near_border",
                 "median_luma": "low_luma", "laplacian_variance": "low_sharpness",
                 "shadow_fraction": "shadow", "highlight_proxy_fraction": "highlight_proxy",
                 "clipped_channel_fraction": "channel_clip"}
        for key, flag in flags.items():
            low = key in {"foreground_fraction", "border_clearance", "median_luma", "laplacian_variance"}
            bound = np.quantile([quality[i][key] for i in ids], .05 if low else .95)
            for i in ids:
                value = quality[i][key]
                if (low and value <= bound) or (not low and value >= bound and value > 0):
                    quality[i]["flags"].append(flag)
        resolution = {}
        for size in map(str, SIZES):
            values = [geometry[i][size] for i in ids]
            resolution[size] = {
                "foreground_pixels_min": min(v["pixels"] for v in values),
                "empty": sum(v["pixels"] == 0 for v in values),
                "multi_component": sum(v["components"] > 1 for v in values),
                "native_dice_min_p10_median": np.quantile([v["native_dice"] for v in values], [0,.1,.5]).tolist(),
                "native_recall_min": min(v["native_recall"] for v in values),
                "native_dice_below_0_90": sum(v["native_dice"] < .9 for v in values),
            }
        summary["sites"][site] = {
            "cases": len(ids), "flags": dict(Counter(f for i in ids for f in quality[i]["flags"])),
            "flagged_cases": sum(bool(quality[i]["flags"]) for i in ids),
            "formats": dict(Counter(quality[i]["source_format"] for i in ids)),
            "render_policies": dict(Counter(quality[i]["render_policy"] for i in ids)),
            "resolutions": resolution}
    return summary


def run(output):
    if output.parent.resolve() != PRIVATE.resolve():
        raise ValueError("Phase outputs require a fresh directory below private segmentation storage")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    pins = json.loads((HOME / "source_pins.json").read_text())
    sources = {p: snapshot(ROOT / p, digest) for p, digest in pins.items()}
    write_json(output / "canonical_sources.json", sources)
    cases, anchor, labels = inventory()
    matched = check_matched(anchor, labels, cases)
    scopes = make_scopes(cases, anchor, labels, seed=20261204)
    receipts, qualities, resolutions, signatures = {}, [], [], []
    for i, case in enumerate(cases, start=1):
        assets, quality, geometry, signature = audit_case(case)
        receipts.update(assets)
        qualities.append({"subject_id": case["subject_id"], "modality": case["modality"],
                          **quality, "flags": []})
        resolutions.append(geometry)
        signatures.append(signature)
        if i % 25 == 0:
            print(f"Verified {i}/{len(cases)} eligible image pairs", flush=True)
    pairs = duplicate_screen(cases, signatures)
    summary = summarize(cases, qualities, resolutions, pairs, labels, matched, scopes)
    for i, record in enumerate(qualities):
        record["resolution"] = resolutions[i]
    write_json(output / "asset_receipts.json", receipts)
    write_json(output / "cases.json", cases)
    write_json(output / "scopes.json", scopes)
    write_json(output / "quality_and_geometry_private.json", qualities)
    write_json(output / "near_duplicate_review_private.json", pairs)
    write_json(output / "summary.json", summary)
    tracked = ("cases.json", "scopes.json", "canonical_sources.json", "asset_receipts.json",
               "quality_and_geometry_private.json", "near_duplicate_review_private.json", "summary.json")
    write_json(output / "freeze.json", {
        "schema_version": 1, "targets": {"eyelid": "visible exposed palpebral conjunctiva",
                                         "nail": "visible full nail plate"},
        "eligibility": "eligible_only", "excluded_participants_not_assigned": 21,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "study_file_sha256": {p.name: sha256(p) for p in HOME.iterdir() if p.suffix in {".py", ".json"}},
        "output_sha256": {name: sha256(output / name) for name in tracked}})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.output.resolve())
