# Alternative fusion methods on 114

18 December 2026. This study answers the adviser's request at the revision check (tracker item 7): compare the raw geometric mean with fusion methods the team had not tried before. It adds two new methods and re-runs the three existing alternatives on the 114-person matched cohort (19 anemic, 95 non-anemic). [design.json](design.json) fixed every setting before the run.

- **New: likelihood-ratio fusion.** One kernel density per site and class, fitted on the training fold's inner out-of-fold scores of the E4 eyelid and nail branches. The fused score is log LR(eyelid) + log LR(nail), after Nandakumar et al., IEEE TPAMI 2008.
- **New: two-kernel SVM.** One RBF kernel per site (eyelid Robust18; nail PCA8 embedding), combined as β·K_eyelid + (1−β)·K_nail. β ∈ {0.25, 0.5, 0.75} is chosen by inner AUROC on training data only. This is multiple kernel learning with a fixed weight grid, after Gönen and Alpaydın, JMLR 2011.
- **Re-run from the 299-method library:** feature fusion with all inputs (`hybrid_nail`), feature fusion with embeddings only, stacking (logistic regression on the two scores), plus eyelid-alone and nail-alone references.

Folds, seeds, branches and the joint50 cutoff rule are the same as for the geometric mean in [COHORT114_REFIT](../cohort114_rerun/README.md). The re-run existing methods equalled the saved 114 fusion-search predictions exactly (maximum score difference 0, identical decisions).

## Result (three-seed mean, joint50)

| Method | Accuracy | Sensitivity | Specificity | AUROC |
| --- | --- | --- | --- | --- |
| Geometric mean (current) | 81.6% | 80.7% | 81.8% | 0.848 |
| Likelihood-ratio fusion (new) | 72.5% | 56.1% | 75.8% | 0.747 |
| Two-kernel SVM (new) | 74.0% | 57.9% | 77.2% | 0.770 |
| Feature fusion, all inputs | 75.1% | 68.4% | 76.5% | 0.804 |
| Feature fusion, embeddings | 77.8% | 78.9% | 77.5% | 0.823 |
| Stacking | 73.1% | 61.4% | 75.4% | 0.772 |
| Eyelid alone | 74.6% | 59.6% | 77.5% | 0.748 |
| Nail alone | 71.9% | 63.2% | 73.7% | 0.798 |

The geometric mean had the highest observed accuracy, sensitivity and AUROC. The paired 95% intervals for its sensitivity advantage exclude zero against both new methods, stacking and each single site. They include zero against both feature-fusion variants (feature fusion with embeddings only: −1.8 points, −22.8 to +19.3). The likelihood-ratio fusion missed the held-out specificity/referral limit in at least one seed. The full table with intervals and confusion counts is built by `table.py` into the ignored `generated/alternative-fusion-2026-12-18/`.

## Limits

- Repeated internal cross-validation on a cohort that was already used to choose the geometric mean from 299 methods. That earlier selection favours the geometric mean in this comparison. The intervals are conditional on saved fits and are not corrected for multiplicity.
- The two-kernel SVM's threshold uses inner scores made with the β chosen on the same training fold, so its threshold is mildly optimistic within training. No held-out participant influences β or any threshold.
- The fusion rule stays the geometric mean whatever this study shows (stopping rule in design.json). No clinical or external validation.

## Run

From the repository root with Python 3.10 in `aima_env/`. `run.py` refuses an existing output folder.

```sh
aima_env/bin/python -B -m unittest experiments/fusion/alternative_fusion_114/test_fusion_methods.py
aima_env/bin/python -B experiments/fusion/alternative_fusion_114/run.py
aima_env/bin/python -B experiments/fusion/alternative_fusion_114/table.py
```

Private output: `data/processed/alternative_fusion_114_2026-12-18/` (`summary.json`, `input_fingerprints.json`, `predictions_private.npz`, `models/`). The run took about 2 minutes.
