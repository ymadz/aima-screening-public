"""Central-nail PSNR for both cohorts, and the matching chart. Eyelid values are unchanged."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "generated/manuscript-114-2026-12-16"
EARLIER = ROOT / "generated/chapter4-targeted-2026-12-13.Jg9ETB/analysis/psnr_summary.csv"
LEVELS = ("low", "medium", "high")


def main() -> None:
    os.umask(0o077)
    spec = importlib.util.spec_from_file_location("refit114", HERE / "run.py")
    refit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refit)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.exploratory.noise_robustness.noise import apply, patient_seed
    design = json.loads((ROOT / "experiments/exploratory/representative_robustness/design.json").read_text())
    reviewed = sorted(i["subject_id"] for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"])
    _, payload = refit.embed_nails(reviewed)
    with np.load(refit.AUG / "nail_inputs_private.npz", allow_pickle=False) as a:
        previous = a["subjects"].tolist()
    eyelid = {(r["kind"], r["level"]): r for r in csv.DictReader(EARLIER.open())
              if r["site"] == "Eyelid" and r["scope"] == "Model ROI, effective input"}
    out = {}
    for n, subjects in ((113, previous), (114, reviewed)):
        table, stats = {}, {}
        for kind, levels in design["levels"].items():
            for level, amount in levels.items():
                values = []
                for sid in subjects:
                    i = reviewed.index(sid)
                    rgb, mask = payload["rgb"][i], payload["masks"][i]
                    chosen = mask > 0
                    for seed in (design["perturbation_seeds"] if kind == "gaussian" else [None]):
                        stream = patient_seed(seed, str(sid), "cnn", kind) if seed is not None else None
                        error = apply(rgb, mask, kind, amount, stream)[chosen].astype("float64") - rgb[chosen]
                        values.append(float(-10 * np.log10(np.square(error).sum() / (3 * chosen.sum()))))
                x = np.asarray(values)
                table[f"{kind}|{level}"] = f"{x.mean():.2f} ± {x.std(ddof=1):.2f}; {x.min():.2f}–{x.max():.2f}"
                stats[kind, level] = np.quantile(x, [.25, .5, .75])
        out[n] = table
        fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), constrained_layout=True, sharey=True)
        plt.rcParams.update({"font.size": 9})
        for ax, kind in zip(axes, design["levels"]):
            for site, color in (("Eyelid", "#8a3551"), ("Nail", "#096b72")):
                if site == "Eyelid":
                    q = np.asarray([[float(eyelid[kind, v][k]) for k in ("q1_db", "median_db", "q3_db")] for v in LEVELS])
                else:
                    q = np.asarray([stats[kind, v] for v in LEVELS])
                ax.errorbar(range(1, 4), q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], marker="o",
                            capsize=3, color=color, label=site)
            ax.set(title={"gaussian": "Gaussian noise", "blur": "Gaussian blur", "jpeg": "JPEG"}[kind],
                   xticks=[1, 2, 3], xticklabels=list(("Low", "Medium", "High")))
            ax.grid(axis="y", alpha=.2)
            ax.spines[["right", "top"]].set_visible(False)
        axes[0].set_ylabel("ROI PSNR (dB), median and IQR")
        axes[-1].legend(frameon=False, fontsize=8)
        fig.savefig(OUT / f"figures{n}" / "image960.png", dpi=285)
        plt.close(fig)
    (OUT / "psnr_nail.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
