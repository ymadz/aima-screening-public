"""Verify the pre-results protocol and its implementation pins."""
import json

from .prepare import HOME, ROOT, snapshot

LOCK = HOME / "phase2.protocol.json"
LOCK_PIN = HOME / "phase2.protocol.sha256"


def read_verified_protocol(dataset_sha):
    digest = LOCK_PIN.read_text().strip()
    snapshot(LOCK, digest)
    protocol = json.loads(LOCK.read_text())
    if (protocol["dataset_sha256"] != dataset_sha
            or protocol["core_approval"] != "2026-12-06 coordinator direction"):
        raise ValueError("Approved study configuration does not match the frozen dataset")
    for path, expected in protocol["implementation_sha256"].items():
        snapshot(ROOT / path, expected)
    return protocol, digest
