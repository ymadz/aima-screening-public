# Conjunctiva model: E4 Robust18–LightGBM

**Input:** the human-confirmed exposed palpebral conjunctiva in an eyelid photograph, rendered with the archived capture rendering and an approved binary mask.
**Output:** a probability of anemia; at or above 0.5 means "likely anemic".

| Item | Setting |
| --- | --- |
| Features | 18 robust colour statistics in CIELAB and log red/green inside the mask: means and spreads, medians, interquartile ranges and percentiles (`ROBUST_NAMES` in [`eyelid_color_data.py`](src/eyelid_color_data.py)) |
| Classifier | LightGBM with balanced class weights (`lgb_balanced` in [`eyelid_color_models.py`](src/eyelid_color_models.py)) |
| Candidate | `A_robust_lgb_balanced`: rendering A, robust features, balanced LightGBM |
| Cutoff | Fixed 0.5, chosen after the candidate search |
| Evaluation | Five participant-grouped outer folds, 119 participants (19 anemic, 100 not) |
| Result | TN 78 · FP 22 · FN 5 · TP 14 (sensitivity 73.7%, specificity 78.0%) |

This post-search candidate is reported separately from the original E4 primary procedure and the predefined logistic reference, which remain in the private study record.

## Files

[`src/`](src/) is E4's frozen source package: the 18 modules the study imported, exactly as they were when it ran. They use relative imports, so they work as one package.

| File | Role |
| --- | --- |
| [`eyelid_color_data.py`](src/eyelid_color_data.py) | Rendering and feature extraction (`color_features`, `extract_all`) |
| [`eyelid_color_models.py`](src/eyelid_color_models.py) | Candidate grid, pipelines, threshold rule and outer-fold fitting (`pipeline`, `fit_outer`) |
| [`eyelid_color_run.py`](src/eyelid_color_run.py) | Study runner: scoring, regression check, figures and report (`run`) |
| [`local_eyelid_classifier.py`](src/local_eyelid_classifier.py), [`local_eyelid_validation.py`](src/local_eyelid_validation.py) | Masked CIELAB extraction, input and fold validation |
| Other modules | Helpers from earlier eyelid studies that the runner imports for data loading, comparisons and checksums |

`eyelid_color_run.py` records a reproduction command with the original machine's absolute path; it is left unchanged so the bytes match.
