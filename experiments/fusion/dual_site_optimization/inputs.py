"""Load only hash-verified deterministic features and the audited patient order."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AUG = ROOT / "data/processed/image_augmentation_2026-10-28_v1"
E5 = ROOT / "data/processed/local_eyelid_classification_exp05_cp_transfer_2026-10-12_v1"
E4 = ROOT / "data/processed/local_eyelid_classification_exp04_color_optimization_2026-10-12_v1"
NAIL = ROOT / "data/processed/local_nail_corrected_glare_direct_2026-10-24_v2"
AUDIT = ROOT / "data/processed/dual_site_fusion_optimization_2026-10-29_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load(output: Path, decision: Path) -> dict:
    receipts = []
    def gate(path: Path, expected: str | None = None) -> Path:
        stat = path.stat()
        record = {"path": str(path), "exists": True, "size": stat.st_size,
                  "mtime_ns": stat.st_mtime_ns, "sha256": digest(path)}
        receipts.append(record)
        (output / "input_fingerprints.json").write_text(json.dumps(receipts, indent=2) + "\n")
        if expected and record["sha256"] != expected:
            raise ValueError(f"Input hash conflict: {path}")
        return path
    authorization = json.loads(gate(decision).read_text())
    if authorization["status"] != "NON_SUBSTANTIVE_CONDITION_SATISFIED":
        raise ValueError("Owner's conditional provenance authorization is unsatisfied")
    gate(AUG / "REPORT.md", authorization["current"]["sha256"])
    gate(ROOT / "data/raw/local/metadata/frozen_2026-10-07/AIMA Patients Metadata - Sheet1 values.csv",
         "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d")
    pin = json.loads(gate(ROOT / "experiments/fusion/dual_site_optimization/manifest.json").read_text())
    cohort_path = AUDIT / "paired_cohort_private.csv"
    cohort_key = cohort_path.relative_to(ROOT).as_posix()
    # The phase-1 cohort remains a separate frozen receipt even after registration updates.
    gate(cohort_path, pin.get("reference_hashes", {}).get(cohort_key,
         "4ce688f10d59be29c030e5d38faf3e506854c734d577a0041561e93d7a29b561"))
    cohort = list(csv.DictReader(cohort_path.open()))
    subjects = np.asarray([r["subject_id"] for r in cohort])
    y = np.asarray([int(r["anemia_label"]) for r in cohort])
    folds = np.asarray([int(r["fold"]) for r in cohort])
    source = {}
    for home, folder, ledger_name in (("eyelid/e5", E5, "checksum_manifest.json"),
                                      ("eyelid/e4", E4, "checksum_manifest.json"),
                                      ("nail/nail_corrected_glare", NAIL, "artifact_hashes.json"),
                                      ("nail/n_aug", AUG, "bundle_hashes.json")):
        manifest = json.loads(gate(ROOT / f"experiments/{home}/manifest.json").read_text())
        ledger_pin = next(p for p in manifest["hash_manifests"] if p["path"].endswith(ledger_name))
        ledger = json.loads(gate(folder / ledger_name, ledger_pin["sha256"]).read_text())
        source[home] = (folder, ledger)
    def artifact(home: str, name: str) -> Path:
        folder, ledger = source[home]
        return gate(folder / name, ledger[name])
    with np.load(artifact("nail/nail_corrected_glare", "features.npz"), allow_pickle=False) as a:
        nail = {k: a[k].copy() for k in a.files}
    for key, values in (("subjects", subjects), ("labels", y), ("folds", folds)):
        np.testing.assert_array_equal(nail[key], values)
    eye_rows = list(csv.DictReader(artifact("eyelid/e5", "subject_folds.csv").open()))
    eye_ids = [r["subject_id"] for r in eye_rows]
    index = np.asarray([eye_ids.index(s) for s in subjects])
    with np.load(artifact("eyelid/e5", "frozen_features.npz"), allow_pickle=False) as a:
        eye_all = a["cp_classification"].copy()
    with np.load(artifact("eyelid/e4", "features.npz"), allow_pickle=False) as a:
        np.testing.assert_array_equal(a["A_robust"], eye_all[:, :18])
        np.testing.assert_array_equal(a["labels"], [int(r["label"]) for r in eye_rows])
        np.testing.assert_array_equal(a["folds"], [int(r["fold"]) for r in eye_rows])
    embeddings = np.load(artifact("nail/n_aug", "feature_cache/nail_original.npy"), allow_pickle=False)
    with np.load(artifact("nail/n_aug", "nail_inputs_private.npz"), allow_pickle=False) as a:
        for key, values in (("subjects", subjects), ("labels", y), ("folds", folds)):
            np.testing.assert_array_equal(a[key], values)
    data = {"subjects": subjects, "y": y, "folds": folds, "eye": eye_all[index],
            "nail": embeddings, "rgb": nail["original_rectangle"],
            "rgb_corrected": nail["corrected_roi"], "nail_lab": nail["corrected_lab_medians"]}
    if len(subjects) != 113 or y.sum() != 18 or len(set(subjects)) != 113:
        raise ValueError("Audited cohort changed")
    if not all(np.isfinite(v).all() for k, v in data.items() if k != "subjects"):
        raise ValueError("Nonfinite input; no imputation allowed")
    return data
