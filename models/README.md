# AIMA representative models

This folder shows the three representative models from the thesis and the automatic segmentation that prepares their inputs.

| Model | What it does | Cohort | TN / FP / FN / TP | Sensitivity · Specificity |
| --- | --- | --- | --- | --- |
| [Conjunctiva: E4 Robust18–LightGBM](conjunctiva_e4/) | 18 robust CIELAB colour statistics from the confirmed conjunctiva, balanced LightGBM, fixed 0.5 cutoff | 119 (19 anemic) | 78 / 22 / 5 / 14 | 73.7% · 78.0% |
| [Fingernail: N_AUG A0/S2 Original85](fingernail_n_aug/) | Central nail-plate region on a 224-pixel canvas, frozen ImageNet MobileNetV3-Small features, PCA8, class-weighted logistic regression | 114 (19 anemic) | 82 / 13 / 8 / 11 | 57.9% · 86.3% |
| [Fusion: raw geometric mean](fusion_geometric/) | √(eyelid score × nail score) from two separately fitted branches, cutoff chosen inside each training fold | 114 matched (19 anemic) | 77 / 18 / 2 / 17 | 89.5% · 81.1% |
| [Automatic segmentation](segmentation/) | MobileNetV3-Small U-Net proposes editable outlines for both sites; the operator corrects and confirms them | 140 eyelid, 135 nail images | Delivered Dice 0.809 conjunctiva · 0.933 nail | — |

The confusion matrices are participant-held-out results from five-fold internal cross-validation. The fusion row is seed 20261029. They are internal development evidence. A later test of the frozen prototype on 13 newly recruited participants (6 anemic) detected 1/6 with the eyelid, 2/6 with the fingernail and 1/6 with fusion, with no false positives ([summary](../README.md#limitations)). External validation and clinical use are not established.

## How to read this folder

- **The code is exact.** Every `.py` and `.json` file is byte-identical to the code that produced the reported results. [`MIRRORS.json`](MIRRORS.json) gives each file's origin in the private research repository and its SHA-256.
- **Data, checkpoints and predictions are private.** Participant photographs, masks, clinical records, fitted models and per-participant predictions are kept out of this repository under the study's consent and privacy terms.

## Where the models are used

The [prototype](../prototype/README.md) runs all three models on newly traced photographs. It uses separate full-cohort fits of the same pipelines (prototype bundle `fit_v2`) with the operating cutoffs from the held-out evaluation: eyelid 0.5, nail 0.5614, fusion 0.4606.
