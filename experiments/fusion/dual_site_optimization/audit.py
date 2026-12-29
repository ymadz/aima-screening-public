"""Audit proposed paired fusion inputs without fitting or changing source data.

Run from the repository root with Python 3.10. Patient-level output belongs only
in a new ignored directory. A failed provenance gate is reported, never waived.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
METADATA = Path("data/raw/local/metadata/frozen_2026-10-07")
ANNOTATIONS = Path("data/raw/local/annotations/manifests")
COHORT = Path("data/processed/local_cohort_who2024_2026-10-08")
E5 = Path("data/processed/local_eyelid_classification_exp05_cp_transfer_2026-10-12_v1")
CORRECTED = Path("data/processed/local_nail_corrected_glare_direct_2026-10-24_v2")
AUG = Path("data/processed/image_augmentation_2026-10-28_v1")
METADATA_HASH = "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_rows(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    result = {row[key]: row for row in rows}
    if len(result) != len(rows) or "" in result:
        raise ValueError(f"Duplicate or empty identity column: {key}")
    return result


def verify_fold_support(labels: np.ndarray, folds: np.ndarray) -> dict[str, dict[str, int]]:
    if labels.shape != folds.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Invalid label/fold arrays")
    if set(np.unique(folds)) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected the existing five outer folds")
    result = {}
    for fold in range(1, 6):
        train, test = labels[folds != fold], labels[folds == fold]
        if min(np.bincount(test, minlength=2)) < 1 or min(np.bincount(train, minlength=2)) < 3:
            raise ValueError("Insufficient outer/three-fold-inner class support")
        result[str(fold)] = {"subjects": int(len(test)), "anemia": int(test.sum()),
                             "non_anemia": int((test == 0).sum()),
                             "training_anemia": int(train.sum())}
    return result


class Audit:
    def __init__(self, output: Path):
        self.output = output
        self.records: dict[str, dict[str, Any]] = {}

    def record(self, path: Path, expected: str | None = None) -> Path:
        path = path if path.is_absolute() else ROOT / path
        key = str(path.resolve())
        if key not in self.records:
            exists = path.is_file()
            entry: dict[str, Any] = {"path": key, "exists": exists}
            if exists:
                stat = path.stat()
                entry.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                             mtime=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                             sha256=sha256(path))
            self.records[key] = entry
            with (self.output / "source_inventory_private.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
        entry = self.records[key]
        if not entry["exists"] or (expected and entry["sha256"] != expected):
            raise ValueError(f"Missing/changed source: {path}")
        return path

    def load_json(self, path: Path, expected: str | None = None) -> Any:
        return json.loads(self.record(path, expected).read_text())

    def csv(self, path: Path, expected: str | None = None) -> list[dict[str, str]]:
        with self.record(path, expected).open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Malformed/trailing CSV cells: {path}")
        return rows

    def npz(self, path: Path, expected: str | None = None) -> dict[str, np.ndarray]:
        with np.load(self.record(path, expected), allow_pickle=False) as source:
            return {name: source[name].copy() for name in source.files}

    def ledger(self, path: Path, expected: str) -> dict[str, Any]:
        entries = self.load_json(path, expected)
        mismatches = []
        for relative, value in entries.items():
            target = ROOT / path.parent / relative
            digest = value.get("sha256") if isinstance(value, dict) else value
            try:
                self.record(target, digest)
            except ValueError:
                observed = self.records[str(target.resolve())]
                mismatches.append({"path": str(target), "expected_sha256": digest,
                                   "observed_sha256": observed.get("sha256")})
        return {"entries": len(entries), "matching": len(entries) - len(mismatches),
                "mismatches": mismatches}

    def run(self) -> dict[str, Any]:
        metadata = self.csv(METADATA / "AIMA Patients Metadata - Sheet1 values.csv", METADATA_HASH)
        provenance = self.load_json(METADATA / "provenance.json")
        original = self.csv(METADATA / provenance["original_drive_export"],
                            provenance["original_drive_export_sha256"])
        if original != metadata or len(metadata) != 140 or set(metadata[0]) != {
                "subject_id", "age", "sex", "lab_hb_g_per_l", "lab_hb_g_per_dl",
                "anemia_status", "raw_eyelid_file", "raw_nail_file", "notes", "source"}:
            raise ValueError("Clinical source schema/serialization disagreement")
        indexed = unique_rows(metadata, "subject_id")
        eligible = {}
        for subject, row in indexed.items():
            if row["sex"] not in {"F", "M"} or not row["raw_eyelid_file"]:
                raise ValueError("Invalid sex/eyelid linkage")
            gl, gdl = row["lab_hb_g_per_l"], row["lab_hb_g_per_dl"]
            if bool(gl) != bool(gdl) or (gl and abs(float(gl) / 10 - float(gdl)) > 1e-9):
                raise ValueError("Recorded Hb fields/units disagree")
            if gdl and 15 <= float(row["age"]) <= 65:
                eligible[subject] = {"label": int(float(gdl) < (12 if row["sex"] == "F" else 13)),
                                     "hb_g_dl": float(gdl)}
        labeled = unique_rows(self.csv(COHORT / "labeled_cohort.csv"), "subject_id")
        if set(labeled) != set(eligible):
            raise ValueError("Current frozen cohort disagrees with source eligibility")
        for subject, row in labeled.items():
            if (row["metadata_source_sha256"] != METADATA_HASH
                    or int(row["derived_anemia_label"]) != eligible[subject]["label"]
                    or abs(float(row["normalized_hb_g_per_dl"]) - eligible[subject]["hb_g_dl"]) > 1e-9):
                raise ValueError("Frozen cohort label/Hb/source disagreement")

        annotations = self.csv(ANNOTATIONS / "annotation_manifest.csv")
        reviews = self.csv(ANNOTATIONS / "anatomical_review_register.csv")
        review_map = {(r["subject_id"], r["modality"]): r for r in reviews}
        if len(annotations) != 275 or len(review_map) != 275:
            raise ValueError("Unexpected annotation count or duplicate approval")
        source_hashes: dict[str, tuple[str, str]] = {}
        for i, item in enumerate(annotations):
            subject, modality = item["subject_id"], item["modality"]
            review = review_map[(subject, modality)]
            if (item["annotation_status"] != "approved" or item["reviewed_status"] != "approved"
                    or review["review_status"] != "approved"
                    or indexed[subject][f"raw_{modality}_file"] != item["original_image_filename"]):
                raise ValueError("Missing approval or source-to-subject disagreement")
            for field, digest_key, review_digest in (
                    ("source_image_path", "original_source_sha256", "source_image_sha256"),
                    ("annotation_image_path", "annotation_image_sha256", "annotation_image_sha256"),
                    ("roi_path", "roi_sha256", "roi_sha256"),
                    ("mask_path", "mask_sha256", "mask_sha256")):
                if item[field] != review[field] or item[digest_key] != review[review_digest]:
                    raise ValueError("Annotation and human review register disagree")
                self.record(Path(item[field]), item[digest_key])
            digest = item["original_source_sha256"]
            if digest in source_hashes and source_hashes[digest] != (subject, modality):
                raise ValueError("Exact original-image duplicate under distinct subjects/modalities")
            source_hashes[digest] = (subject, modality)
            with Image.open(item["annotation_image_path"]) as image:
                size = image.size
            with Image.open(item["mask_path"]) as image:
                mask = np.asarray(image)
                if image.size != size or mask.ndim != 2 or not np.any(mask) or not set(np.unique(mask)) <= {0, 255}:
                    raise ValueError("Invalid/empty/unaligned anatomical mask")
            if (i + 1) % 50 == 0:
                print(f"Anatomy hashes, approvals and mask geometry: {i + 1}/275", flush=True)
        if self.csv(ANNOTATIONS / "pending_annotation_queue.csv"):
            raise ValueError("Unexpected pending canonical annotation")

        e5_manifest = self.load_json(Path("experiments/eyelid/e5/manifest.json"))
        e5_ledger_path = Path(e5_manifest["hash_manifests"][0]["path"])
        e5_ledger = self.load_json(e5_ledger_path, e5_manifest["hash_manifests"][0]["sha256"])
        e5_folds = unique_rows(self.csv(E5 / "subject_folds.csv", e5_ledger["subject_folds.csv"]), "subject_id")
        self.record(E5 / "frozen_features.npz", e5_ledger["frozen_features.npz"])
        corrected_manifest = self.load_json(Path("experiments/nail/nail_corrected_glare/manifest.json"))
        corrected_ledger_path = Path(corrected_manifest["hash_manifests"][0]["path"])
        corrected_ledger = self.load_json(corrected_ledger_path, corrected_manifest["hash_manifests"][0]["sha256"])
        corrected = self.npz(CORRECTED / "features.npz", corrected_ledger["features.npz"])
        feature_records = self.load_json(CORRECTED / "feature_provenance_private.json",
                                         corrected_ledger["feature_provenance_private.json"])
        if set(e5_folds) != set(eligible):
            raise ValueError("E5 cohort disagrees with frozen metadata")
        subjects = corrected["subjects"].astype(str)
        labels, folds = corrected["labels"].astype(int), corrected["folds"].astype(int)
        if len(set(subjects)) != len(subjects) or not set(subjects) <= set(eligible):
            raise ValueError("Corrected cohort IDs unresolved/duplicated")
        rows = []
        for i, subject in enumerate(subjects):
            clinical = eligible[subject]
            if (labels[i] != clinical["label"] or int(e5_folds[subject]["label"]) != clinical["label"]
                    or int(e5_folds[subject]["fold"]) != folds[i]
                    or abs(corrected["hb_g_dl"][i] - clinical["hb_g_dl"]) > 1e-9
                    or str(corrected["sex"][i]) != indexed[subject]["sex"]):
                raise ValueError("Paired label/Hb/fold/sex disagreement")
            rows.append({"subject_id": subject, "anemia_label": int(labels[i]),
                         "hb_g_dl": clinical["hb_g_dl"], "fold": int(folds[i]),
                         "eyelid_filename": indexed[subject]["raw_eyelid_file"],
                         "nail_filename": indexed[subject]["raw_nail_file"]})
        if len(subjects) != 113 or int(labels.sum()) != 18:
            raise ValueError("Unexpected paired cohort; coordinator decision required")
        if {r["subject_id"] for r in feature_records} != set(subjects):
            raise ValueError("Corrected ROI feature provenance membership differs")
        aug_manifest = self.load_json(Path("experiments/nail/n_aug/manifest.json"))
        ledger_info = aug_manifest["hash_manifests"][0]
        augmentation_integrity = self.ledger(Path(ledger_info["path"]), ledger_info["sha256"])
        # Structural audit only. These values are not used for fitting or performance claims.
        nail_inputs = self.npz(AUG / "nail_inputs_private.npz")
        for key in ("subjects", "labels", "folds"):
            if not np.array_equal(nail_inputs[key], corrected[key]):
                raise ValueError("N-AUG and corrected ROI cohort/fold arrays disagree")
        expected_sources = self.load_json(AUG / "audit/input_source_inventory.json")
        source_mismatches = []
        for entry in expected_sources:
            try:
                self.record(Path(entry["path"]), entry["sha256"])
            except ValueError:
                source_mismatches.append(entry["path"])
        if source_mismatches:
            raise ValueError(f"N-AUG canonical-input inventory has {len(source_mismatches)} conflicts")
        source_by_hash: dict[str, list[Path]] = {}
        for entry in expected_sources:
            source_by_hash.setdefault(entry["sha256"], []).append(Path(entry["path"]))
        anatomical_map = {(r["subject_id"], r["modality"]): r for r in annotations}
        for item in feature_records:
            if item["central_review_status"] not in {"corrected", "accepted_unchanged"}:
                raise ValueError("Corrected central ROI has no completed human review")
            candidates = [p for p in source_by_hash.get(item["central_mask_sha256"], [])
                          if p.suffix == ".png"]
            if not candidates or item["central_revision_sha256"] not in source_by_hash:
                raise ValueError("Central ROI/review revision not linked to verified source inventory")
            with Image.open(self.record(candidates[0], item["central_mask_sha256"])) as image:
                central_mask = np.asarray(image)
            with Image.open(anatomical_map[(item["subject_id"], "nail")]["mask_path"]) as image:
                full_mask = np.asarray(image)
            if (central_mask.shape != full_mask.shape or central_mask.ndim != 2
                    or not set(np.unique(central_mask)) <= {0, 255}
                    or int(np.count_nonzero(central_mask)) != item["corrected_roi_pixels"]
                    or not np.any(central_mask) or np.any((central_mask > 0) & (full_mask == 0))):
                raise ValueError("Corrected central ROI invalid or outside approved full nail")
        with (self.output / "paired_cohort_private.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        missing = sorted({s for s in eligible if indexed[s]["raw_nail_file"]} - set(subjects))
        self.write("exclusions_private.json", {
            "eligible_eyelid_without_nail": sorted(s for s in eligible if not indexed[s]["raw_nail_file"]),
            "eligible_paired_without_completed_central_review": missing,
            "excluded_anemia": sum(eligible[s]["label"] for s in missing)})
        return {"status": "BLOCKED_SOURCE_AUTHORITY" if augmentation_integrity["mismatches"] else "AUDIT_PASS",
                "training_started": False, "canonical_metadata_verified": True,
                "metadata_subjects": len(metadata), "eligible_eyelid": len(eligible),
                "eyelid_anemia": sum(v["label"] for v in eligible.values()),
                "eligible_nail": sum(bool(indexed[s]["raw_nail_file"]) for s in eligible),
                "paired_subjects": len(subjects), "anemia": int(labels.sum()),
                "non_anemia": int((labels == 0).sum()), "outer_fold_support": verify_fold_support(labels, folds),
                "approved_anatomical_pairs_verified": len(annotations),
                "reviewed_central_masks_verified": len(feature_records),
                "canonical_input_inventory_verified": len(expected_sources),
                "augmentation_bundle_integrity": augmentation_integrity,
                "n_aug_structural_alignment": "PASS; no fitting or evaluation performed",
                "historical_oof_reuse_for_fusion_training": False,
                "limitations": ["Source/report authority decision pending before dependent N-AUG operations.",
                                "Historical development-cohort reuse persists despite proposed nested CV.",
                                "No external validation or approved clinical operating point."]}

    def write(self, name: str, value: Any) -> None:
        (self.output / name).write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to((ROOT / "data/processed").resolve()):
        raise ValueError("Output must be a new directory below private data/processed")
    if subprocess.run(["git", "check-ignore", "-q", str(output / "audit.json")], cwd=ROOT).returncode:
        raise ValueError("Patient-derived audit output must be ignored by Git")
    os.umask(0o077)
    output.mkdir(parents=True, mode=0o700)
    audit = Audit(output)
    try:
        result = audit.run()
    except (ValueError, KeyError, OSError) as error:
        result = {"status": "AUDIT_FAILED", "training_started": False, "error": str(error)}
        audit.write("audit.json", result)
        raise
    audit.write("audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
