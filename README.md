# AIMA: anemia screening from eyelid and fingernail photographs

AIMA studies whether smartphone photographs of the inner lower eyelid (palpebral conjunctiva) and the fingernail can support preliminary anemia screening, with laboratory hemoglobin as the reference. This repository is the **code release**: how the three representative models, the automatic segmentation and the local prototype were built.

These are internal development results, followed by one small [independent test](#limitations). External validation and clinical use are not established.

## Representative models

| Model | Cohort | TN / FP / FN / TP | Sensitivity · Specificity |
| --- | --- | --- | --- |
| [Conjunctiva: E4 Robust18–LightGBM](models/conjunctiva_e4/) | 119 (19 anemic) | 78 / 22 / 5 / 14 | 73.7% · 78.0% |
| [Fingernail: N_AUG A0/S2 Original85](models/fingernail_n_aug/) | 114 (19 anemic) | 82 / 13 / 8 / 11 | 57.9% · 86.3% |
| [Fusion: raw geometric mean](models/fusion_geometric/) | 114 matched (19 anemic) | 77 / 18 / 2 / 17 | 89.5% · 81.1% |
| [Automatic segmentation](models/segmentation/) | 140 eyelid, 135 nail images | Delivered Dice 0.809 conjunctiva · 0.933 nail | — |

Participant-held-out results from five-fold internal cross-validation. The fusion row is seed 20261029. **Start in [`models/`](models/README.md).**

## What is here

| Folder | Contents |
| --- | --- |
| [`models/`](models/README.md) | One folder per representative model, with a README and the exact code that produced its result |
| [`experiments/segmentation/local_editable_roi/`](experiments/segmentation/local_editable_roi/README.md) | U-Net segmentation: architectures, fold training, evaluation, the locked protocol and the review interface |
| [`prototype/`](prototype/README.md) | Local browser application: capture, outline editing with automatic proposals, scoring and explanation |
| [`src/`](src/) | Shared research modules imported by the code above (colour features, validation, nail region handling) |
| [`experiments/fusion/cohort114_rerun/`](experiments/fusion/cohort114_rerun/README.md) | The 114-person refit behind the fingernail and fusion results above: the standalone nail model, matched models and geometric fusion over three seeds, the 299-method fusion search and the scripts that built the manuscript's tables and figures |
| [`experiments/fusion/alternative_fusion_114/`](experiments/fusion/alternative_fusion_114/README.md) | The comparison of the geometric mean with likelihood-ratio fusion, a two-kernel SVM, feature fusion and stacking, with settings fixed before the run |
| `experiments/fusion/dual_site_optimization/` | The fusion modules (search, analysis, input audit and their tests) at the import path the code above uses |
| `experiments/exploratory/` | Small modules for model loading and image perturbation, the robustness replay runner and its design file |
| [`scripts/demo_representative_pair.py`](scripts/demo_representative_pair.py) | Scores one eyelid and nail pair with the three models |

## How it works

1. **Capture.** One eyelid and one fingernail photograph per participant.
2. **Outline.** A MobileNetV3-Small U-Net proposes the exposed conjunctiva and the full nail plate. The operator corrects and confirms each outline, then the central nail region.
3. **Score.** The eyelid model scores 18 robust colour statistics. The nail model scores a 224-pixel canvas of the central region with frozen ImageNet MobileNetV3-Small features. Fusion combines the two scores as √(eyelid × nail).
4. **Decide.** Each score is compared with a cutoff chosen on training folds only.

## Can I run it?

You can read, import and test the code. You cannot reproduce the results or run the prototype end to end: that needs the participant photographs, approved outlines, laboratory values, fitted models and pinned ImageNet weights, which are private (see below).

Python 3.10 with [`requirements.txt`](requirements.txt). From the repository root:

```sh
OMP_NUM_THREADS=1 python -m unittest \
  experiments.segmentation.local_editable_roi.test_phase1 \
  experiments.segmentation.local_editable_roi.test_review \
  experiments.segmentation.local_editable_roi.test_smoke_backends \
  experiments.fusion.dual_site_optimization.test_modeling \
  experiments.fusion.dual_site_optimization.test_audit \
  experiments.fusion.alternative_fusion_114.test_fusion_methods \
  prototype.test_segmentation
```

These 34 tests run without private data. Keep `prototype.test_segmentation` last: loading it first has crashed the Python process on macOS in the same run. The prototype screening tests and browser rehearsal need the private model bundle and are kept in the private research repository.

## Provenance

Every copied file is byte-identical to private research commit `9e6126e`. [`models/MIRRORS.json`](models/MIRRORS.json) lists each file, where it came from and its SHA-256. The private repository keeps the full history, study manifests, hash ledgers and verification receipts. A few source files keep the absolute paths of the machine they ran on; they were left unchanged so the bytes match.

## Data availability

Participant photographs, outlines and masks, clinical records, fitted models, fold assignments and per-participant predictions are not published. They are held privately under the study's consent and privacy terms. Paths such as `data/...` in the code refer to that private storage. Public datasets used for comparison (Eyes Defy, CP-AnemiC and the Yakimov fingernail data) are available from their original publishers.

## Limitations

- Small internal cohort (19 anemic participants), evaluated by internal cross-validation. Some choices, including the fusion rule and the 114-person cohort, were made after earlier results were known.
- The independent test is small: 13 newly recruited participants (6 anemic) scored once with the frozen prototype. Sensitivity was low (eyelid 1/6, fingernail 2/6, fusion 1/6) and specificity high (7/7, 6/6, 6/6), with wide intervals. The fusion-method comparison reuses the cohort that selected the geometric mean.
- Automatic outlines require correction; unedited proposals changed downstream decisions.
- Not a medical device. Clinical safety, calibration, fairness and deployment need separate evidence.

## Licence

The code is released under the [MIT License](LICENSE). It is research software provided as is, not a medical device, and must not be used to diagnose or treat anyone.
