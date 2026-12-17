"""Subject-level Hb metrics and conditional, paired OOF uncertainty for E1."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score

SEED = 20261014


def validate_predictions(hb: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reject nonfinite, empty, or unaligned evaluation vectors."""
    hb, prediction = np.asarray(hb, dtype=float), np.asarray(prediction, dtype=float)
    if hb.ndim != 1 or not len(hb) or hb.shape != prediction.shape:
        raise ValueError("Unaligned or empty Hb predictions")
    if not np.isfinite(hb).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite observed or predicted Hb")
    return hb, prediction


def regression_metrics(hb: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """Same residual definitions as the validated CP Hb evaluator; no fitting."""
    hb, prediction = validate_predictions(hb, prediction)
    residual = prediction - hb
    return {
        "n": len(hb), "mae_g_dl": float(np.abs(residual).mean()),
        "rmse_g_dl": float(np.sqrt((residual ** 2).mean())),
        "bias_prediction_minus_lab_g_dl": float(residual.mean()),
        "median_absolute_error_g_dl": float(np.median(np.abs(residual))),
        "r2": float(r2_score(hb, prediction)) if len(hb) > 1 and np.var(hb) > 0 else None,
    }


def clinical_cutoffs(sex: np.ndarray) -> np.ndarray:
    """Existing strict adult WHO cutoffs; pregnancy is an external attestation."""
    sex = np.asarray(sex)
    if sex.ndim != 1 or not np.isin(sex, ["M", "F"]).all():
        raise ValueError("Unrecognized sex; never infer a threshold")
    return np.where(sex == "M", 13.0, 12.0)


def wilson(success: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [float(max(0, center - half)), float(min(1, center + half))]


def anemia_metrics(hb: np.ndarray, prediction: np.ndarray, sex: np.ndarray) -> dict[str, Any]:
    hb, prediction = validate_predictions(hb, prediction)
    cutoffs = clinical_cutoffs(sex)
    if cutoffs.shape != hb.shape:
        raise ValueError("Sex and Hb vectors differ")
    observed, predicted = hb < cutoffs, prediction < cutoffs
    tn = int(np.sum(~observed & ~predicted))
    fp = int(np.sum(~observed & predicted))
    fn = int(np.sum(observed & ~predicted))
    tp = int(np.sum(observed & predicted))
    return {
        "confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "sensitivity_wilson_95": wilson(tp, tp + fn),
        "specificity_wilson_95": wilson(tn, tn + fp),
        "auroc": float(roc_auc_score(observed, cutoffs - prediction)) if len(set(observed)) == 2 else None,
        "score_definition": "sex_specific_cutoff_minus_predicted_Hb; not a probability",
    }


def uncertainty(hb: np.ndarray, prediction: np.ndarray, sex: np.ndarray,
                replicates: int = 2000, seed: int = SEED) -> dict[str, Any]:
    """Unstratified regression bootstrap; label-stratified AUROC bootstrap."""
    hb, prediction = validate_predictions(hb, prediction)
    if replicates < 1:
        raise ValueError("Bootstrap requires positive replicates")
    rng = np.random.default_rng(seed)
    residual = prediction - hb
    # This is the validated CP evaluator's subject residual resampling algorithm,
    # extended with an explicit seed and separate class-stratified AUC resamples.
    estimates = []
    for _ in range(replicates):
        sample = residual[rng.integers(0, len(hb), len(hb))]
        estimates.append([np.abs(sample).mean(), np.sqrt((sample ** 2).mean()), sample.mean()])
    intervals = np.quantile(estimates, [.025, .975], axis=0).T.tolist()
    labels = hb < clinical_cutoffs(sex)
    auc_interval = None
    if len(set(labels)) == 2:
        rng = np.random.default_rng(seed)
        classes = [np.flatnonzero(labels == c) for c in (False, True)]
        scores = clinical_cutoffs(sex) - prediction
        values = []
        for _ in range(replicates):
            idx = np.concatenate([rng.choice(c, len(c), replace=True) for c in classes])
            values.append(roc_auc_score(labels[idx], scores[idx]))
        auc_interval = np.quantile(values, [.025, .975]).tolist()
    return {
        "intervals_95": dict(zip(("mae_g_dl", "rmse_g_dl", "bias_g_dl"), intervals)),
        "auroc_stratified_interval_95": auc_interval,
        "replicates": replicates, "seed": seed,
        "regression_sampling": "subjects with replacement; prevalence varies",
        "auroc_sampling": "subjects with replacement within observed anemia class; prevalence fixed",
        "limitation": "Conditional on saved OOF predictions; excludes model refit/search, repeated development and CBC measurement uncertainty.",
    }


def paired_mae(hb: np.ndarray, first: np.ndarray, second: np.ndarray,
               replicates: int = 2000, seed: int = SEED) -> dict[str, Any]:
    """Negative first-minus-second MAE means first is better; same resampled IDs."""
    hb, first = validate_predictions(hb, first)
    _, second = validate_predictions(hb, second)
    delta = np.abs(first - hb) - np.abs(second - hb)
    rng = np.random.default_rng(seed)
    samples = [delta[rng.integers(0, len(hb), len(hb))].mean() for _ in range(replicates)]
    interval = np.quantile(samples, [.025, .975]).tolist()
    return {"n": len(hb), "mae_first_minus_second_g_dl": float(delta.mean()),
            "interval_95": interval, "replicates": replicates, "seed": seed,
            "first_lower_mae": bool(delta.mean() < 0),
            "conditional_interval_excludes_zero": bool(interval[1] < 0 or interval[0] > 0),
            "first_lower_absolute_error_subjects": int((delta < 0).sum()),
            "second_lower_absolute_error_subjects": int((delta > 0).sum()),
            "equal_absolute_error_subjects": int((delta == 0).sum())}


def evaluate(hb: np.ndarray, prediction: np.ndarray, sex: np.ndarray,
             with_intervals: bool = False) -> dict[str, Any]:
    result = {**regression_metrics(hb, prediction), **anemia_metrics(hb, prediction, sex)}
    if with_intervals:
        result.update(uncertainty(hb, prediction, sex))
    return result
