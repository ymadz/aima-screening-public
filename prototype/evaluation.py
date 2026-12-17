"""Export aggregate historical metrics and curve coordinates only."""
import json
from functools import lru_cache

from prototype.runtime import BUNDLE, Gate


@lru_cache(maxsize=1)
def evaluation() -> dict:
    """Aggregate held-out metrics saved with the demonstration bundle (114 nail and fusion)."""
    gate = Gate()
    manifest = json.loads(gate(BUNDLE / "manifest.json").read_text())
    return json.loads(gate(BUNDLE / "evaluation.json", manifest["evaluation_sha256"]).read_text())
