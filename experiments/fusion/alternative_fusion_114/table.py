"""Draft Chapter 4 comparison table from the aggregate summary.json (no participant rows)."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "data/processed/alternative_fusion_114_2026-12-18"
OUT = ROOT / "generated/alternative-fusion-2026-12-18"
PRIMARY = "20261029"
ROWS = (
    ("prob__e4__nail__geometric__raw__0.5", "Geometric mean (current)", "Score level, fixed rule"),
    ("likelihood_ratio", "Likelihood-ratio fusion (new)", "Score level, learned densities"),
    ("two_kernel_svm", "Two-kernel SVM (new)", "Kernel level"),
    ("feature__hybrid_nail__lr2__balanced", "Feature fusion, all inputs", "Feature level"),
    ("feature__embeddings__lr2__balanced", "Feature fusion, embeddings", "Feature level"),
    ("stack__e4__nail__lr2__two__balanced", "Stacking (logistic regression)", "Score level, learned weights"),
    ("base__e4", "Eyelid alone (E4)", "Single site"),
    ("base__nail", "Nail alone", "Single site"),
)
METRICS = ("accuracy", "sensitivity", "specificity", "auroc", "referral_rate")


def main() -> None:
    summary = json.loads((RUN / "summary.json").read_text())
    intervals = summary["uncertainty"]["results"]
    OUT.mkdir(parents=True, exist_ok=True)
    lines, records = [], []
    header = ["Method", "Fusion level", "Accuracy", "Sensitivity", "Specificity", "AUROC", "Referred",
              f"TP/FN/TN/FP (seed {PRIMARY})", "Δ accuracy vs geometric (95% CI)", "Δ sensitivity vs geometric (95% CI)"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for key, label, level in ROWS:
        method, ci = summary["methods"][key], intervals[key]
        cells = [label, level]
        for metric in METRICS:
            mean = method["mean"][metric]
            if metric == "auroc":
                lo, hi = ci["intervals"]["auroc"]
                cells.append(f"{mean:.3f} ({lo:.3f}–{hi:.3f})")
            elif metric == "referral_rate":
                cells.append(f"{mean * 100:.1f}%")
            else:
                lo, hi = ci["intervals"][metric]
                cells.append(f"{mean * 100:.1f}% ({lo * 100:.1f}–{hi * 100:.1f})")
        s = method["per_seed"][PRIMARY]
        cells.append(f"{s['tp']}/{s['fn']}/{s['tn']}/{s['fp']}")
        diff = ci["paired_difference_vs_prob__e4__nail__geometric__raw__0.5"]
        for metric in ("accuracy", "sensitivity"):
            if key.startswith("prob__"):
                cells.append("reference")
            else:
                d = diff[metric]
                cells.append(f"{d['mean'] * 100:+.1f} ({d['ci95'][0] * 100:+.1f} to {d['ci95'][1] * 100:+.1f})")
        if not method["feasible_all_seeds"]:
            cells[0] += " †"
        lines.append("| " + " | ".join(cells) + " |")
        records.append(dict(zip(header, cells)))
    betas = Counter(b["beta"] for seed in summary["two_kernel_beta"].values() for b in seed)
    notes = [
        "",
        f"{summary['participants']} participants ({summary['anemia']} anemic, {summary['non_anemia']} non-anemic); "
        "five subject-level folds, three seeds; joint50 cutoff chosen on training data only. Values are three-seed means; "
        "intervals are 2,000 class-stratified paired participant resamples (conditional on saved fits, no multiplicity correction).",
        "† Held-out specificity or referral limit not met in at least one seed.",
        f"Two-kernel SVM eyelid weight chosen per fold: {dict(sorted(betas.items()))}.",
        f"Existing methods reproduced the saved 114 results exactly (max score difference {summary['reproduction']['max_score_error']}).",
    ]
    (OUT / "chapter4_fusion_comparison.md").write_text("\n".join(lines + notes) + "\n")
    with (OUT / "chapter4_fusion_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(records)
    print("\n".join(lines + notes))


if __name__ == "__main__":
    main()
