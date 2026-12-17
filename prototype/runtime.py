"""Resolve the exact local research dependencies used for prototype inference."""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "experiments/exploratory/representative_robustness"
# Historical scripts resolve sibling modules by their original top-level names.
sys.path.append(str(REPLAY))
sys.path.append(str(ROOT / "src"))

import eyelid
from shared import Gate, verify_design

BUNDLE = ROOT / "prototype/artifacts/aima_prototype_fit_v2"
AUG = ROOT / "experiments/nail/n_aug/manifest.json"


def register_eye(gate: Gate) -> None:
    verify_design()
    manifest = gate(ROOT / "experiments/eyelid/e4/manifest.json")
    eyelid._source_model_module(gate, json.loads(manifest.read_text()))


def augmentation_file(gate: Gate, name: str) -> Path:
    manifest = json.loads(gate(AUG).read_text())
    pin, = manifest["hash_manifests"]
    ledger = gate(ROOT / pin["path"], pin["sha256"])
    entry = json.loads(ledger.read_text())[name]
    expected = entry["sha256"] if isinstance(entry, dict) else entry
    return gate(ledger.parent / name, expected)


def encoder(gate: Gate):
    import nail
    import torch
    torch.set_num_threads(1)
    canvas = runpy.run_path(str(augmentation_file(gate, "augmentation.py")))["canvas"]
    network = nail._network(gate)
    return canvas, lambda images: nail._embed(network, images)
