# Editable anatomical segmentation proposals

MobileNetV3-Small U-Net was selected for both sites (mean delivered Dice 0.809 conjunctiva, 0.933 nail plate) and powers the prototype's editable outlines. The summary is in [models/segmentation](../../../models/segmentation/README.md).

| File | Role |
| --- | --- |
| `prepare.py`, `scopes.py`, `geometry.py` | Input preparation, participant-grouped fold scopes, letterbox encoding and restoration |
| `models.py` | The compared architectures |
| `development.py` | Fold training, checkpoint loading, prediction and outline extraction |
| `evaluate.py`, `protocol.py` | Overlap and delivered-polygon metrics; loads and checks the locked protocol |
| `smoke.py`, `identity_review.py`, `review_ui/` | Engineering smoke run and the local identity-review interface |
| `deployment.py` | Builds the full-cohort checkpoint bundle used by the prototype |
| `phase2.protocol.json`, `phase2.protocol.sha256`, `development_amendment.v1.json` | The locked comparison protocol, its hash and the approved amendment |
| `test_*.py` | Unit tests that run without private data |

Running the study needs the private approved annotations and photographs. The study log, audit, manifest and evidence scripts are kept in the private research repository.
