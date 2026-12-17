# Fingernail model: N_AUG A0/S2 Original85

**Input:** the reviewed central region of the confirmed full nail plate, from a colour-managed fingernail photograph.
**Output:** a probability of anemia, compared with a cutoff chosen inside each training fold.

| Item | Setting |
| --- | --- |
| Canvas | Crop to the region, scale its longer side to 176 pixels, centre it on a 224 × 224 canvas filled with the ImageNet mean (`canvas` in [`augmentation.py`](augmentation.py)) |
| Image features | Frozen ImageNet MobileNetV3-Small embedding |
| Learned preprocessing | Fitted on training participants only: embedding scaler, PCA to 8 components, then a feature scaler (`fit` in [`run_study.py`](run_study.py)) |
| Classifier | L2 logistic regression, C = 0.1, with S2 sample weights that balance the two classes (`class_weights`) |
| Augmentation | A0: no augmentation. The augmented arms are reported in the private study record |
| Cutoff | Original85: the cutoff that reaches 85% specificity on the original training images of each fold |
| Evaluation | Participant-grouped folds; 114 participants (19 anemic, 95 not) after the 16 December 2026 central-region review |
| Result | TN 82 · FP 13 · FN 8 · TP 11 (sensitivity 57.9%, specificity 86.3%) |

## Files

| File | Role |
| --- | --- |
| [`prepare_inputs.py`](prepare_inputs.py) | Builds the hash-checked eyelid and nail inputs from the approved annotations, reviewed central regions and frozen labels |
| [`augmentation.py`](augmentation.py) | Canvas construction, augmentation transforms and ImageNet normalization |
| [`run_study.py`](run_study.py) | Embedding bank, training-only preprocessing, sample weighting, fitting and evaluation |
| [`analyze.py`](analyze.py) | Metrics, bootstrap intervals, figures and report |
| [`config.json`](config.json) | Seeds, augmentation strategies, sampling schemes, canvas and threshold settings |

The scripts import siblings by name, so run them from this folder with the repository root on `PYTHONPATH`. They also import shared modules from [`src/`](../../src/). Two of those, `eyelid_transfer_neural.py` (the MobileNetV3-Small embedder) and `local_eyelid_hybrid_features.py`, came from a separate checkout during the original run; identical copies are in `src/`.

Three absolute paths in the scripts record where the original run found those helper modules and the cached ImageNet weights. They are left unchanged so the bytes match.
