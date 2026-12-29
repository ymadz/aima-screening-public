# 114-person nail and matched fusion refit

16 December 2026. The one unfinished central nail review was completed, and the representative nail model (N_AUG A0/S2 Original85), matched eyelid and nail controls and raw geometric fusion were refit on 114 participants (19 anemia, 95 non-anemia). The owner reported adviser approval of the cohort change. The standalone eyelid evaluation stays at 119.

Folds, settings and cutoff rules are unchanged and imported from the original studies. The 113-person studies are untouched. This is repeated internal cross-validation, decided after the 113 results were known.

```sh
aima_env/bin/python -B experiments/fusion/cohort114_rerun/run.py
aima_env/bin/python -B experiments/fusion/cohort114_rerun/robustness.py
aima_env/bin/python -B experiments/fusion/cohort114_rerun/search.py
aima_env/bin/python -B experiments/fusion/cohort114_rerun/fit.py
```

`fit.py` builds the prototype bundle v2. The `manuscript_*.py` scripts rebuild the thesis table values, figures and example images into `generated/manuscript-114-2026-12-16/`.

Outputs are private, in `data/processed/cohort114_rerun_2026-12-16/` (`summary.json`, `robustness/summary.json`). Both scripts refuse to overwrite an existing run. Before 114 is computed, the 113 scores, degradation tables and clean paired tests are rebuilt and must equal the saved ones; all differences were 0.

Not rerun: glare, autoencoder, augmentation and segmentation-substitution comparisons. These remain 113-person evidence.
