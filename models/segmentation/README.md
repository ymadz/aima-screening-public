# Automatic segmentation: editable outline proposals

**Input:** an eyelid or fingernail photograph.
**Output:** a proposed outline of the exposed palpebral conjunctiva or the full nail plate. The operator edits and confirms it, or traces it by hand, before any model scores the image.

| Item | Setting |
| --- | --- |
| Architecture | Pretrained MobileNetV3-Small U-Net, selected for both sites from three architectures per site |
| Comparison | Fixed five-fold comparison on approved human annotations (140 eyelid and 135 full nail plate pairs audited). Delivered-polygon scoring counts a manual fallback as zero |
| Result | Mean delivered Dice 0.809 for conjunctiva and 0.933 for nail plate |
| Deployment | The selected configurations were refitted on the full development cohort for the prototype's assisted outlines |
| Limits | Unedited proposals changed downstream decisions, so correction and confirmation are required. The same internal cross-validation informed model choice. Editing time and external validation are unmeasured |

The code lives in [`experiments/segmentation/local_editable_roi/`](../../experiments/segmentation/local_editable_roi/README.md):

| File | Role |
| --- | --- |
| [`models.py`](../../experiments/segmentation/local_editable_roi/models.py) | The compared architectures |
| [`development.py`](../../experiments/segmentation/local_editable_roi/development.py) | Fold training, checkpoint loading, prediction and outline extraction |
| [`geometry.py`](../../experiments/segmentation/local_editable_roi/geometry.py) | Letterbox encoding and restoration to native pixels |
| [`evaluate.py`](../../experiments/segmentation/local_editable_roi/evaluate.py) | Overlap and delivered-polygon metrics |
| [`phase2.protocol.json`](../../experiments/segmentation/local_editable_roi/phase2.protocol.json) | The locked comparison protocol |

The prototype loads the selected checkpoints through [`prototype/segmentation.py`](../../prototype/segmentation.py). The checkpoints and per-image predictions are private.
