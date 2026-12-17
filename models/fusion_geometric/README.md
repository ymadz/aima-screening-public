# Fusion model: raw geometric mean

**Input:** one eyelid score and one fingernail score for the same participant, from two branch models fitted separately on the matched cohort.
**Output:** the fused score √(eyelid × nail), compared with a cutoff chosen on training data only.

| Item | Setting |
| --- | --- |
| Rule | Square root of the product of the two raw branch scores (`method == "geometric"` in [`modeling.py`](modeling.py)) |
| Branches | Matched eyelid and nail pipelines, fitted separately in each fold |
| Cutoff | The Joint50 policy: maximize the mean of accuracy and sensitivity, subject to at least 70% specificity and at most 40% referrals, on training data inside each fold (`thresholds` and `POLICIES` in `modeling.py`; `select` in [`run.py`](run.py)) |
| Uncertainty | 2,000 class-stratified bootstrap resamples of participants (`bootstrap` in [`analyze.py`](analyze.py)) |
| Evaluation | Matched cohort of 114 participants (19 anemic, 95 not), three seeds; representative seed 20261029 |
| Result | TN 77 · FP 18 · FN 2 · TP 17 (sensitivity 89.5%, specificity 81.1%) at seed 20261029 |

The geometric rule was chosen after comparing several fusion rules on this internal data. Use the matched comparison and its uncertainty for interpretation: a fusion model selected on training data showed no consistent advantage over the nail model alone.

## Files

| File | Role |
| --- | --- |
| [`modeling.py`](modeling.py) | Fusion rules, threshold policies, classifiers and the fold engine |
| [`inputs.py`](inputs.py) | Loads the hash-checked matched eyelid and nail inputs |
| [`run.py`](run.py) | Reproduction, the seed and fold evaluation, and Joint50 selection |
| [`analyze.py`](analyze.py) | Comparisons, Pareto summary and bootstrap intervals |

The scripts import each other through `experiments.fusion.dual_site_optimization`, the study's original path. Identical copies of `modeling.py`, `inputs.py` and `run.py` are kept there, because the prototype and segmentation code import them from that path too.
