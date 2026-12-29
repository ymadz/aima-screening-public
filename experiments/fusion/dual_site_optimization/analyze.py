"""Report fixed-condition exploration separately from nested selection procedures."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.fusion.dual_site_optimization import modeling as m
from experiments.fusion.dual_site_optimization.run import select, write
from experiments.fusion.dual_site_optimization.inputs import digest


def csv_write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distinct_metrics(rows: list[dict]) -> list[dict]:
    """Normalize redundant fixed-cutoff export rows; never hide conflicting metrics."""
    indexed = {}
    for row in rows:
        key = (row["seed"], row["method"], row["policy"])
        if key in indexed:
            if row != indexed[key] or row["policy"] != "fixed50" or row["kind"] != "base":
                raise ValueError("Conflicting or unexpected duplicate condition metrics")
        else:
            indexed[key] = row
    return list(indexed.values())


def pareto(rows: list[dict]) -> list[dict]:
    kept = []
    for a in rows:
        dominated = any(all(b[k] >= a[k] for k in ("accuracy", "sensitivity", "specificity"))
                        and b["referral_rate"] <= a["referral_rate"]
                        and any(b[k] > a[k] for k in ("accuracy", "sensitivity", "specificity"))
                        for b in rows)
        if not dominated:
            kept.append(a)
    return kept


def family_predictions(saved: dict, specs: list[dict], audit: list[dict]) -> tuple[dict, list]:
    """Choose exclusively from saved full-pipeline inner results, never outer metrics."""
    rules = {
        "nested_dual_site": lambda s: s["kind"] != "base",
        "nested_probability": lambda s: s["kind"] == "prob",
        "nested_feature": lambda s: s["kind"] == "feature",
        "nested_stack": lambda s: s["kind"] == "stack",
        "nested_E5_new_nail": lambda s: s.get("a") == "eye" and s.get("b") == "nail",
        "nested_E4_new_nail": lambda s: s.get("a") == "e4" and s.get("b") == "nail",
        "nested_E5_old_RGB21": lambda s: s.get("a") == "eye" and s.get("b") == "rgb",
        "nested_E5_corrected_RGB21": lambda s: s.get("a") == "eye" and s.get("b") == "rgb_corrected",
    }
    shape = saved["nested_scores"].shape
    result = {name: {"scores": np.full(shape, np.nan), "decisions": np.zeros(shape, dtype=bool)} for name in rules}
    method_index = {s["id"]: i for i, s in enumerate(specs)}
    seed_index = {int(s): i for i, s in enumerate(saved["seeds"])}
    selections = []
    for record in audit:
        si = seed_index[record["seed"]]
        test = np.flatnonzero(saved["folds"] == record["fold"])
        scores = {r["method"]: r["policies"] for r in record["inner_selection"]}
        for name, predicate in rules.items():
            eligible = [(s, scores[s["id"]]) for s in specs if predicate(s)]
            for pi, policy in enumerate(m.POLICIES):
                winner = select(eligible, policy)
                ci = method_index[winner["id"]]
                result[name]["scores"][si, pi, test] = saved["scores"][si, ci, test]
                result[name]["decisions"][si, pi, test] = saved["decisions"][si, ci, pi, test]
                selections.append({"seed": record["seed"], "fold": record["fold"], "family": name,
                                   "policy": policy, "winner": winner["id"],
                                   "selection_source": "full-pipeline inner OOF only"})
    return result, selections


def bootstrap(y: np.ndarray, named: dict, reference: str, draws: int = 2000) -> dict:
    rng = np.random.default_rng(20261029)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    samples = np.c_[rng.choice(positive, (draws, len(positive)), replace=True),
                    rng.choice(negative, (draws, len(negative)), replace=True)]
    results = {}
    reference_values = None
    order = [reference] + [k for k in named if k != reference]
    for name in order:
        p, d = named[name]
        # One patient resample is paired across every seed and every method.
        correct = np.mean(d == y[None, :], axis=0)
        positive_rate = np.mean(d, axis=0)
        values = {"accuracy": correct[samples].mean(1),
                  "sensitivity": positive_rate[samples[:, :len(positive)]].mean(1),
                  "specificity": 1 - positive_rate[samples[:, len(positive):]].mean(1)}
        values["joint50"] = (values["accuracy"] + values["sensitivity"]) / 2
        # Ranking uncertainty is conditional on saved scores and averaged across seeds.
        ranking_p = p.mean(0)
        values["auroc"] = np.asarray([roc_auc_score(y[s], ranking_p[s]) for s in samples])
        values["ap"] = np.asarray([average_precision_score(y[s], ranking_p[s]) for s in samples])
        if name == reference:
            reference_values = values
        results[name] = {"intervals": {k: np.quantile(v, [.025, .975]).tolist() for k, v in values.items()},
                         "paired_difference_vs_" + reference: {
                             k: {"mean": float(np.mean(v - reference_values[k])),
                                 "ci95": np.quantile(v - reference_values[k], [.025, .975]).tolist()}
                             for k, v in values.items()}}
    return {"draws": draws, "unit": "patient, class-stratified, paired across seeds/methods",
            "reference": reference, "ranking_scores": "mean saved seed score per patient",
            "limits": "Conditional fixed-fit intervals; exclude refit, historic development and exploratory winner-selection uncertainty. No multiplicity correction.",
            "results": results}


def table(rows: list[dict]) -> str:
    result = ["| Model | Accuracy | Sensitivity | Specificity | AUROC | AP | TP/FP | Referrals |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        result.append(f"| {r['method']} | {r['accuracy']:.2%} | {r['sensitivity']:.2%} | {r['specificity']:.2%} | "
                      f"{r['auroc']:.4f} | {r['ap']:.4f} | {r['tp']}/{r['fp']} | {r['referrals']}/113 ({r['referral_rate']:.2%}) |")
    return "\n".join(result)


def analyze(folder: Path) -> dict:
    config = json.loads((folder / "configuration.json").read_text())
    specs = config["specifications"]
    with np.load(folder / "oof_predictions_private.npz", allow_pickle=False) as a:
        saved = {k: a[k].copy() for k in a.files}
    y, subjects, folds = saved["labels"], saved["subjects"], saved["folds"]
    audit = json.loads((folder / "selection_audit_private.json").read_text())
    primary_pi = list(m.POLICIES).index("joint50")
    family, family_audit = family_predictions(saved, specs, audit)
    write(folder / "family_selection_audit_private.json", family_audit)
    np.savez_compressed(folder / "family_selected_predictions_private.npz",
                        **{name + "__" + k: v for name, result in family.items() for k, v in result.items()})
    raw_rows = json.loads((folder / "metrics.json").read_text())
    rows = distinct_metrics(raw_rows)
    write(folder / "metric_export_normalization.json", {
        "raw_records_preserved": len(raw_rows), "distinct_training_metric_sets": len(rows),
        "redundant_fixed50_control_rows_removed_from_views": len(raw_rows) - len(rows),
        "reason": "Original run exports the same fixed0.5 baseline once within each of seven policy loops. All duplicates were verified identical; patient predictions/model fits are unaffected. Raw metrics.json and original training source are preserved."})
    for name, values in family.items():
        for si, seed in enumerate(saved["seeds"]):
            for pi, policy in enumerate(m.POLICIES):
                rows.append({"seed": int(seed), "method": name, "kind": "selection_procedure", "policy": policy,
                             **m.metrics(y, values["scores"][si, pi], values["decisions"][si, pi])})
    csv_write(folder / "all_metrics.csv", [{k: v for k, v in r.items() if k != "confusion_matrix"} for r in rows])
    grouped = {}
    for r in rows:
        grouped.setdefault((r["method"], r["policy"]), []).append(r)
    means = []
    scalar_metrics = ("accuracy", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy",
                      "auroc", "ap", "referral_rate", "joint50")
    for (method, policy), values in grouped.items():
        summary = {"method": method, "policy": policy, "kind": values[0]["kind"],
                   "feasible_all_seeds": all(v["feasible"] for v in values), "seed_count": len(values)}
        for key in scalar_metrics:
            summary[key] = float(np.mean([v[key] for v in values]))
            summary[key + "_sd"] = float(np.std([v[key] for v in values]))
        means.append(summary)
    means.sort(key=lambda r: (r["policy"], -r["joint50"], -r["sensitivity"], -r["accuracy"], r["method"]))
    csv_write(folder / "comparison_mean_sd.csv", means)
    primary = [r for r in rows if r["seed"] == int(saved["seeds"][0]) and r["policy"] == "joint50"]
    individual = [r for r in primary if r["kind"] == "base"]
    fusion = [r for r in primary if r["kind"] not in {"base", "selection_procedure"}]
    feasible = [r for r in fusion if r["feasible"]]
    best = max(feasible, key=lambda r: (r["joint50"], r["sensitivity"], r["accuracy"]))
    winners = {key: max(fusion, key=lambda r: (r[key], r["sensitivity"], r["accuracy"]))
               for key in ("accuracy", "sensitivity", "auroc", "balanced_accuracy")}
    winners["constrained_joint50"] = best
    best_individual = max([r for r in individual if r["feasible"]], key=lambda r: (r["joint50"], r["sensitivity"], r["accuracy"]))
    frontier = pareto(feasible)
    csv_write(folder / "pareto_frontier.csv", [{k: v for k, v in r.items() if k != "confusion_matrix"} for r in frontier])
    ranked = sorted(primary, key=lambda r: (not r["feasible"], -r["joint50"], -r["sensitivity"], -r["accuracy"]))
    csv_write(folder / "ranked_primary_comparison.csv", [{k: v for k, v in r.items() if k != "confusion_matrix"} for r in ranked])
    method_index = {s["id"]: i for i, s in enumerate(specs)}
    named = {"nested_best_individual": (saved["baseline_selected_scores"][:, primary_pi], saved["baseline_selected_decisions"][:, primary_pi]),
             "nested_selected": (saved["nested_scores"][:, primary_pi], saved["nested_decisions"][:, primary_pi])}
    for name in ("nested_dual_site", "nested_probability", "nested_feature", "nested_stack"):
        named[name] = (family[name]["scores"][:, primary_pi], family[name]["decisions"][:, primary_pi])
    for name in (best["method"], "base__eye", "base__nail", "base__e4"):
        ci = method_index[name]
        named[name] = (saved["scores"][:, ci], saved["decisions"][:, ci, primary_pi])
    uncertainty = bootstrap(y, named, "nested_best_individual")
    write(folder / "uncertainty.json", uncertainty)
    # Exact patient classifications use the predeclared primary seed, never averaged labels.
    chosen = ["base__eye", "base__nail", "base__e4", "base__rgb", "base__rgb_corrected", best["method"]]
    overlap_rows = []
    for i, subject in enumerate(subjects):
        r = {"subject_id": str(subject), "label": int(y[i]), "fold": int(folds[i])}
        for name in chosen:
            ci = method_index[name]
            d = bool(saved["decisions"][0, ci, primary_pi, i])
            r[name + "__prediction"] = int(d)
            r[name + "__correct"] = int(d == bool(y[i]))
        overlap_rows.append(r)
    csv_write(folder / "patient_error_overlap_private.csv", overlap_rows)
    overlap = {}
    for eye in ("eye", "e4"):
        a = saved["decisions"][0, method_index["base__" + eye], primary_pi]
        b = saved["decisions"][0, method_index["base__nail"], primary_pi]
        overlap[eye + "_nail"] = {"anemia": {"both_detected": int(np.sum((y == 1) & a & b)),
            "eyelid_only": int(np.sum((y == 1) & a & ~b)), "nail_only": int(np.sum((y == 1) & ~a & b)),
            "both_missed": int(np.sum((y == 1) & ~a & ~b))},
            "non_anemia": {"both_fp": int(np.sum((y == 0) & a & b)), "eyelid_only_fp": int(np.sum((y == 0) & a & ~b)),
                            "nail_only_fp": int(np.sum((y == 0) & ~a & b)), "both_correct": int(np.sum((y == 0) & ~a & ~b))}}
    write(folder / "error_overlap_summary.json", overlap)
    eye_p, nail_p = saved["scores"][0, method_index["base__eye"]], saved["scores"][0, method_index["base__nail"]]
    disagreement = (saved["decisions"][0, method_index["base__eye"], primary_pi] !=
                    saved["decisions"][0, method_index["base__nail"], primary_pi])
    write(folder / "disagreement_diagnostics.json", {"patients": int(disagreement.sum()),
          "anemia": int(np.sum(disagreement & (y == 1))), "spearman": float(spearmanr(eye_p, nail_p).statistic),
          "limit": "Descriptive observed disagreement does not validate a reliability selector."})
    diagnostics = []
    diagnostic_names = list(dict.fromkeys(["base__eye", "base__nail", best["method"]] +
                       [s["id"] for s in specs if s["kind"] == "prob" and s["a"] == "eye"
                        and s["b"] == "nail" and s["method"] == "mean" and s["w"] == .5]))
    for name in diagnostic_names:
        p = np.clip(saved["scores"][0, method_index[name]], 1e-6, 1 - 1e-6)
        # Diagnostic regression only, never reused for fitting/selection or prediction.
        reg = LogisticRegression(C=1e6, max_iter=2000).fit(logit(p).reshape(-1, 1), y)
        diagnostics.append({"method": name, "brier": float(brier_score_loss(y, p)),
                            "log_loss": float(log_loss(y, p)), "diagnostic_intercept": float(reg.intercept_[0]),
                            "diagnostic_slope": float(reg.coef_[0, 0])})
    csv_write(folder / "calibration_diagnostics.csv", diagnostics)
    plot_names = ["base__eye", "base__nail", best["method"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for name in plot_names:
        p = saved["scores"][0, method_index[name]]
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        label = name[:65]
        ax[0].plot(fpr, tpr, label=label)
        ax[1].plot(recall, precision, label=label)
    ax[0].plot([0, 1], [0, 1], ":", color="gray")
    ax[1].axhline(y.mean(), linestyle=":", color="gray")
    ax[0].set(xlabel="False-positive rate", ylabel="Sensitivity", title="Matched internal OOF ROC; primary seed")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Matched internal OOF precision–recall")
    for a in ax:
        a.legend(fontsize=6, loc="best")
    fig.tight_layout(); fig.savefig(folder / "roc_pr.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    for kind, color in (("decision", "gray"), ("prob", "#236c99"), ("feature", "#c97732"), ("stack", "#608b4e")):
        group = [r for r in fusion if r["kind"] == kind]
        ax.scatter([r["accuracy"] for r in group], [r["sensitivity"] for r in group], s=14, alpha=.55, label=kind, color=color)
    ax.scatter([r["accuracy"] for r in frontier], [r["sensitivity"] for r in frontier], facecolors="none", edgecolors="black", s=65, label="feasible Pareto")
    for r in individual:
        ax.scatter(r["accuracy"], r["sensitivity"], marker="*", s=130)
        ax.annotate(r["method"].replace("base__", ""), (r["accuracy"], r["sensitivity"]), fontsize=8)
    ax.axvline(.8, linestyle=":", color="gray")
    ax.set(xlabel="Accuracy", ylabel="Anemia sensitivity", title="Exploratory fixed-condition Pareto comparison")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(folder / "accuracy_sensitivity_pareto.png", dpi=180); plt.close(fig)
    selected_rows = [r for r in primary if r["kind"] == "selection_procedure"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    display = individual[:2] + [best] + [next(r for r in selected_rows if r["method"] == name)
                                      for name in ("nested_dual_site", "nested_selected", "nested_best_individual")]
    for ax, r in zip(axes.flat, display):
        matrix = np.asarray(r["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=95)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, str(v), ha="center", va="center", color="black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted anemia", ylabel="Recorded anemia", title=r["method"][:42])
        ax.title.set_fontsize(7)
    fig.tight_layout(); fig.savefig(folder / "confusion_matrices.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in diagnostic_names:
        p = saved["scores"][0, method_index[name]]
        bins = np.array_split(np.argsort(p), 5)
        ax.plot([p[b].mean() for b in bins], [y[b].mean() for b in bins], "o-", label=name[:60])
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set(xlabel="Mean saved score (quintile)", ylabel="Observed anemia fraction", title="Descriptive calibration; small bins, reused development data")
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(folder / "calibration.png", dpi=180); plt.close(fig)
    summary = {"status": "COMPLETED_EXPLORATORY_INTERNAL_STUDY", "subjects": len(y), "anemia": int(y.sum()),
               "non_anemia": int((y == 0).sum()), "methods": len(specs), "seeds": saved["seeds"].tolist(),
               "policies": list(m.POLICIES), "primary_policy": "joint50", "exploratory_winners": winners,
               "best_individual_primary_seed": best_individual, "individual_primary_seed": individual,
               "nested_primary_seed": selected_rows, "error_overlap": overlap,
               "feasible_80_accuracy_fusion_count_primary_seed": sum(r["feasible"] and r["accuracy"] >= .8 for r in fusion),
               "leading_specification": specs[method_index[best["method"]]],
               "nested_confusion_by_seed": [r for r in rows if r["method"] in ("nested_dual_site", "nested_selected", "nested_best_individual") and r["policy"] == "joint50"],
               "analysis_source_sha256": digest(Path(__file__))}
    write(folder / "summary.json", summary)
    mean_primary = [r for r in means if r["policy"] == "joint50"]
    mean_by_name = {r["method"]: r for r in mean_primary}
    leading_ci = uncertainty["results"]["nested_dual_site"]["paired_difference_vs_nested_best_individual"]
    report = f"""# Comprehensive dual-site fusion optimization — completed internal experiment

Owner-approved study, 29 October 2026. Complete-pair cohort:113 subjects,18 anemia/95 non-anemia. All-negative accuracy:95/113=84.07%, sensitivity0%. No clinical operating point or external validation is established.

## Provenance decision

The historical N-AUG report differs solely by a duplicated ASCII `a`: `and` became `aand` on line240. A separate reconstructed version matches the original recorded SHA-256 exactly. All other bytes, including numerical/configuration/model content and provenance meaning, are identical. The conditional owner approval therefore applies to this new study only. The historical report and its checksum ledger are unchanged; its original mismatch remains recorded. See `../provenance/decision.json` and `../provenance/report.diff`.

## Design and execution

The fixed search contains{len(specs)} methods ×7 threshold policies ×3 seeds ×5 identical outer patient folds. Exact original CP-E5 hybrid, N-AUG frozen ImageNet/PCA8/logistic and exploratory E4 classifier scores reproduce within1e-12 before fitting the new comparisons. Cached immutable deterministic embeddings are reused; every learned scaler/PCA/classifier is refitted within its training partition. RGB21 C is selected from0.01/0.1/1/10/100 by training-only three-fold log loss. B3 E4 remains retrospectively highlighted, exploratory; its original100-tree/depth2/leaves3 settings are retained.

Training-only constrained thresholds optimize accuracy, sensitivity, balanced accuracy, F1 or0.25/0.5/0.75 accuracy weight against sensitivity, with specificity>=70% and referrals<=40%. The primary locked objective is0.5 accuracy+0.5 sensitivity. Constraints apply to inner validation and may fail on outer patients. Fixed0.5 baseline controls are included separately. No outer outcome selects a method or threshold. Every outer fold independently selects from full-pipeline inner OOF results; stacking inner validation refits base models, their training-derived predictions and the meta-model wholly within each inner training split. Calibration is regularized sigmoid fit to training-only OOF base scores. Three seeds vary inner partitions and stochastic estimators; they are not new independent patients.

Nested family comparisons use only the saved training-inner criterion tables to restrict the same locked library. Their held-out predictions come from already fitted outer models. The family-selection code and eligibility rules were fixed before inspecting pooled performance. Per-fold selections and candidate scores are saved. All-condition pooled rankings are explicitly exploratory; the nested selection procedures supply selection-adjusted internal estimates. Historical cohort reuse still limits every estimate.

## Matched individual models — primary seed, joint policy

{table(individual)}

## Exploratory leading fusion — primary seed

Specification:`{json.dumps(summary['leading_specification'], sort_keys=True)}`.

{table([best])}

Confusion matrix (rows true non-anemia/anemia, columns predicted non-anemia/anemia):`{best['confusion_matrix']}`. This is the fixed condition with the best observed joint score among held-out feasible fusion conditions for the primary seed. It was identified descriptively after evaluating the entire locked library; it is not an unbiased selected-model estimate. Across three seeds its joint score is{mean_by_name[best['method']]['joint50']:.4f}±{mean_by_name[best['method']]['joint50_sd']:.4f}; constraints pass in every seed:{mean_by_name[best['method']]['feasible_all_seeds']}.

## Selection-adjusted procedures — primary seed

{table(selected_rows)}

`nested_selected` may choose a single-site model when the training evidence favors it. `nested_dual_site` is restricted to methods using both sites. `nested_best_individual` provides an independently training-selected matched individual-site reference. These describe procedures that can select different model specifications and cutoffs in different outer folds; they do not identify one fixed deployable architecture.

Across-seed paired-patient bootstrap difference for nested dual-site versus nested best individual: accuracy mean{leading_ci['accuracy']['mean']:.4f},95%CI{leading_ci['accuracy']['ci95']}; sensitivity mean{leading_ci['sensitivity']['mean']:.4f},95%CI{leading_ci['sensitivity']['ci95']}; joint score mean{leading_ci['joint50']['mean']:.4f},95%CI{leading_ci['joint50']['ci95']}. These2,000 class-stratified paired resamples are conditional on saved fits, exclude model refitting/historical selection uncertainty and are not multiplicity-adjusted. Ranking intervals use mean saved seed score per patient; they do not increase the cohort to339 independent observations.

## Complementary detections

E5/new nail, primary seed/joint policy:{json.dumps(overlap['eye_nail'])}. E4/new nail:{json.dumps(overlap['e4_nail'])}. Exact patient IDs and all baseline/leading-method error indicators stay in `patient_error_overlap_private.csv`. These overlap counts use matched held-out decisions, not historical scores from different cohorts. Disagreement diagnostics are descriptive and do not themselves establish a reliable selector.

## Research questions and interpretation

Highest observed fusion accuracy:`{winners['accuracy']['method']}`,{winners['accuracy']['accuracy']:.2%}, sensitivity{winners['accuracy']['sensitivity']:.2%}; highest sensitivity:`{winners['sensitivity']['method']}`,{winners['sensitivity']['sensitivity']:.2%}, accuracy{winners['sensitivity']['accuracy']:.2%}. Highest AUROC:`{winners['auroc']['method']}`,{winners['auroc']['auroc']:.4f}. Highest balanced accuracy:`{winners['balanced_accuracy']['method']}`,{winners['balanced_accuracy']['balanced_accuracy']:.4f}. These winners are descriptive and may fail held-out constraints; exact TP/FP/referrals are in `summary.json`. There are{summary['feasible_80_accuracy_fusion_count_primary_seed']} fixed fusion methods reaching80% accuracy and both held-out constraints under the primary joint policy. Accuracy alone is not a useful screening criterion here.

For the strongest accuracy–sensitivity compromise satisfying the primary-seed held-out constraints, use the explicitly exploratory leading specification above; inspect `comparison_mean_sd.csv` before judging seed stability. The fully nested comparison, rather than the exploratory maximum, determines whether the search procedure improves on individual-site selection. The paired uncertainty and individual confusion matrices must support any thesis preference. A favorable internally evaluated candidate may be included in a thesis with its complete search, negative findings, cohort size, class counts, uncertainty and historical-selection limitations; it is not established as a clinical model.

The new nail versus historical RGB21 fusion comparison is available both as matched equal-mean controls and as `nested_E5_new_nail` versus `nested_E5_old_RGB21`. The corrected RGB21 control distinguishes ROI effects from backbone effects. `nested_E4_new_nail` versus `nested_E5_new_nail` addresses complementary eyelid representations. `nested_feature`, `nested_probability` and `nested_stack` compare architecture-family selection under the same outer patients and primary objective. Individual-condition maxima from those families do not establish family superiority.

Feature models fit branch-specific training StandardScaler/PCA8 where applicable, concatenate the specified inputs, standardize within training, and use logisticC0.1, ridgealpha10, linearSVMC0.1 or constrained50-tree LightGBM. Moderate and balanced loss weighting are controlled alternatives to natural loss; no stacked balancing is used. The compact color-contrast arm uses training-standardized CIELAB median positions, not raw RGB differences or calibrated cross-site color. Separate capture/color pipelines can confound these contrasts; their biological interpretation is unestablished. Ridge/SVM sigmoid-linked margins are ranking scores and must not be called calibrated probabilities.

Raw versus sigmoid-calibrated equal averages are compared in `calibration_diagnostics.csv` and `calibration.png`. Calibration slope/intercept regressions on saved held-out predictions are diagnostics only and never feed model selection. Small calibration bins and repeated internal data do not establish clinical calibration. Training-derived Brier reliability weights use clipped inverse raw inner Brier losses; their apparent benefit is tested like every other prespecified condition.

Missing-input fallbacks are the separately reported matched-cohort individual-site models. No missing-image mechanism is simulated, and no complete-pair score is presented as119-subject eyelid performance. The preserved119-subject E5 reproduction remains a separate scope. No deep/high-capacity fusion network, photometric augmentation, synthetic Hb, automatic anatomy or new outcome-based exclusion was introduced.

## Deliverables and limitations

`all_metrics.csv` and `ranked_primary_comparison.csv` contain all accuracy/sensitivity/specificity/precision/F1/balanced accuracy/AUROC/AP/confusion counts/referrals. `comparison_mean_sd.csv` and `fold_metrics.json` describe seed/fold stability. `selection_audit_private.json`, `family_selection_audit_private.json` and `scopes/` retain exact training/held-out scopes, inner scores, selected thresholds and winners. `models/` contains each outer saved model; `oof_predictions_private.npz` contains all held-out predictions. `uncertainty.json`, overlap tables and four PNG figures complete the analysis. Replay and preservation receipts are separate; compilation or a script's existence does not establish replay success.

No final thesis source, old annotation, historical artifact, source acquisition or frozen clinical source is changed. No commit/push. This repeatedly examined cohort has only18 positive pairs, internal fold instability can be substantial, and nested CV cannot remove historical design-selection bias. External/prospective validation, validated acquisition/color workflow, clinical calibration/thresholds, device/usability evaluation and deployment governance remain unestablished.
"""
    (folder / "REPORT.md").write_text(report)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    result = analyze(parser.parse_args().run.resolve())
    print(json.dumps({"status": result["status"], "methods": result["methods"],
                      "leading_exploratory": result["exploratory_winners"]["constrained_joint50"],
                      "nested_primary": result["nested_primary_seed"]}, indent=2))
