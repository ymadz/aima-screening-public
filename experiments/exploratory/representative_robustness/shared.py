"""Shared frozen design, evidence gate and prediction contracts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.exploratory.noise_robustness.noise import apply, patient_seed
from src.evaluation.experiment_registry import sha256

DESIGN = json.loads((HOME / "design.json").read_text())
METADATA_SHA = "1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d"


@dataclass
class Site:
    subjects: np.ndarray
    labels: np.ndarray
    folds: np.ndarray
    features: np.ndarray
    saved_features: np.ndarray
    reference_scores: np.ndarray
    thresholds: np.ndarray
    models: list
    predict: Callable[[Any, np.ndarray], np.ndarray]
    payload: Any
    receipt: dict


class Gate:
    """Read-only evidence fingerprinting with per-run end-of-run identity checks."""

    def __init__(self) -> None:
        self.records: dict[str, dict] = {}

    def __call__(self, path: Path, expected: str | None = None) -> Path:
        path = Path(path).resolve(strict=True)
        name = str(path)
        stat = path.stat()
        stamp = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        record = self.records.get(name)
        if record is None:
            record = self.records[name] = {**stamp, "sha256": sha256(path)}
            after = path.stat()
            if after.st_mtime_ns != stat.st_mtime_ns or after.st_size != stat.st_size:
                raise ValueError(f"Evidence changed while hashing {name}")
        if any(record[k] != v for k, v in stamp.items()):
            raise ValueError(f"Evidence changed during execution {name}")
        if expected is not None and expected != record["sha256"]:
            raise ValueError(f"Fingerprint mismatch {name}")
        return path

    def unchanged(self) -> None:
        for name, record in self.records.items():
            self(Path(name), record["sha256"])


def write_json(path: Path, record: Any) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def score_site(site: Site, features: np.ndarray) -> np.ndarray:
    if features.shape != site.features.shape or not np.isfinite(features).all():
        raise ValueError("Feature matrix shape or finite values changed")
    scores = np.full(len(site.labels), np.nan)
    for fold, model in enumerate(site.models, start=1):
        held_out = site.folds == fold
        scores[held_out] = site.predict(model, features[held_out])
    if not (np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))):
        raise ValueError("Missing or invalid held-out scores")
    return scores


def assert_replay(actual: np.ndarray, reference: np.ndarray, thresholds: np.ndarray, tol: float) -> float:
    np.testing.assert_allclose(actual, reference, atol=tol, rtol=0)
    np.testing.assert_array_equal(actual >= thresholds, reference >= thresholds)
    return float(np.max(np.abs(actual - reference)))


def conditions():
    for kind, levels in DESIGN["levels"].items():
        for index, (level, amount) in enumerate(levels.items(), start=1):
            seeds = DESIGN["perturbation_seeds"] if kind == "gaussian" else [None]
            for seed in seeds:
                yield kind, level, index, amount, seed


def verify_design() -> None:
    pins = {
        "DESIGN.md": "4496ff571826617cd9f25c389e2560916b559b13dce1e6d1b2c3162f5ea6cfc1",
        "design.json": "844922dc5a02bac3fc5d995de9419a6305cb0c818b5d4e021380e89a57b4341c",
    }
    for name, expected in pins.items():
        if hashlib.sha256((HOME / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen design changed: {name}")
