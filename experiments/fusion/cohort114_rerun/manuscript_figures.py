"""Redraw the manuscript's cohort-dependent charts from saved outputs (aggregates only).

Pass the output folder name suffix implicitly: both 113 (to compare with the current
manuscript) and 114 (replacement) are drawn.
"""
from __future__ import annotations

import csv
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROBUST = ROOT / "experiments/exploratory/representative_robustness"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROBUST))
import manuscript_values as mv  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

INK, GRAY, MAROON, TEAL, NAVY = "#1c2b33", "#535f69", "#800d35", "#027e7f", "#33485e"
RED, GREEN, FAINT = "#a34d3f", "#357566", "#d3dae0"
BASE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRAY, "text.color": INK, "axes.labelcolor": INK}


def save(fig, out, name, dpi=300):
    fig.savefig(out / f"{name}.png", dpi=dpi)
    plt.close(fig)


def page(width, height):
    fig = plt.figure(figsize=(width / 300, height / 300), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, edge, fill, lw=1.0, hatch=None):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw, hatch=hatch))


def fig08(c, out):
    fig, ax = page(2048, 1058)
    rows = [("Frozen participant records", 140, None, "20 missing numerical Hb and 1 outside the eligible age range"),
            ("Eligible eyelid", 119, 19, "5 participants had colored nails; only their eyelid was photographed"),
            ("Fingernail and paired", c.n, c.positives, None)]
    for i, (title, total, positive, note) in enumerate(rows):
        top = 150 + i * 230
        width = 1700 * total / 140
        ax.text(82, top + 25, title, weight="bold", fontsize=10, va="bottom")
        box(ax, 82, top + 33, width, 65, "#93a3b8", "#edf0f5", .7)
        if positive:
            share = width * positive / total
            box(ax, 82 + width - share, top + 33, share, 65, GRAY, "#95a3b8", .7, "//")
            ax.text(82 + (width - share) / 2, top + 66, f"{total - positive} without anemia",
                    ha="center", va="center")
            ax.text(82 + width - share / 2, top + 66, str(positive), ha="center", va="center", weight="bold")
        ax.text(82 + width + 24, top + 66, f"N = {total}", weight="bold", va="center")
        if note:
            ax.annotate("", (88, top + 140), (88, top + 105), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2))
            ax.text(119, top + 123, note, color=GRAY, va="center", fontsize=9.6)
    box(ax, 1378, 850, 82, 30, GRAY, "#95a3b8", .7, "//")
    ax.text(1492, 866, "Participants with anemia", va="center", fontsize=9.6)
    ax.text(82, 990, "Separate anatomical inventory: 275 approved image–mask pairs (140 eyelid, 135 nail).",
            va="center", fontsize=9.6)
    save(fig, out, "image10")


def fig11(c, out, m):
    fig, ax = page(2048, 805)
    ax.text(778, 35, "Predicted screening result", ha="center", va="center")
    ax.text(573, 83, "Screen negative", ha="center", va="center", fontsize=9)
    ax.text(983, 83, "Screen positive", ha="center", va="center", fontsize=9)
    ax.text(345, 268, "No anemia", ha="right", va="center", fontsize=9)
    ax.text(345, 547, "Anemia", ha="right", va="center", fontsize=9)
    ax.text(97, 408, "Recorded anemia reference", rotation=90, ha="center", va="center")
    for x, y, edge, fill, value, label in (
            (385, 140, GREEN, "#e0ebe9", m["tn"], "Correct negative"),
            (795, 140, RED, "#f2e3e3", m["fp"], "False positive"),
            (385, 417, RED, "#f2e3e3", m["fn"], "Missed anemia\ncase"),
            (795, 417, GREEN, "#e0ebe9", m["tp"], "Detected anemia\ncase")):
        box(ax, x, y, 378, 256, edge, fill, 1.1)
        two = "\n" in label
        ax.text(x + 189, y + (95 if two else 100), str(value), ha="center", va="center", weight="bold", fontsize=21)
        ax.text(x + 189, y + (185 if two else 185), label, ha="center", va="center", linespacing=1.0)
    ax.text(1310, 218, "Original85 operating point", color=TEAL, weight="bold", va="center")
    ax.text(1310, 348, f"{100 * m['sens']:.2f}% sensitivity", va="center")
    ax.text(1310, 405, f"{100 * m['spec']:.2f}% specificity", va="center")
    ax.text(1310, 518, "Held-out score discrimination", color=TEAL, weight="bold", va="center")
    ax.text(1310, 645, f"AUROC {m['auroc']:.4f} • AP {m['ap']:.4f}", va="center")
    ax.text(1310, 702, "Curves in Figure 14", va="center")
    save(fig, out, "image13")


def scores(c, method):
    mi = list(c.s["methods"]).index(method)
    return c.s["scores"][0, mi]


def matched_points(c):
    """Label, TP, FP for figure 12, primary seed, joint policy."""
    def saved(key):
        tp, _, fp, _ = mv.counts(c.y, c.m[f"{key}_{mv.SEEDS[0]}_decision"])
        return tp, fp

    def search(method):
        r = c.row(method)
        return r["tp"], r["fp"]

    tp, _, fp, _ = mv.counts(c.y, c.o["decision"])
    return [("E4 LightGBM", *saved("eyelid_control")), ("Matched nail", *saved("nail_control")),
            ("Geometric fusion*", *saved("fusion")), ("Matched E5", *search("base__eye")),
            ("E5/nail OR", *search("decision__eye__nail__or__0.5")), ("Nail Original85†", tp, fp)]


def fig12(c, out):
    fig = plt.figure(figsize=(2048 / 300, 1092 / 300), dpi=300)
    a = fig.add_axes([.105, .275, .378, .575])
    b = fig.add_axes([.69, .275, .28, .575])
    points = matched_points(c)
    style = {"E4 LightGBM": ("s", MAROON, "E4 LightGBM", (7, -11)),
             "Matched nail": ("^", TEAL, "Matched nail", (-8, 9)),
             "Geometric fusion*": ("D", NAVY, "Geometric fusion*", (6, 8)),
             "Matched E5": ("+", GRAY, "E5", (5, 6)), "E5/nail OR": ("x", GRAY, "E5/nail OR", (-12, 8)),
             "Nail Original85†": ("o", "white", "Original85†", (6, -12))}
    for label, tp, fp in points:
        marker, color, text, offset = style[label]
        x, y = 100 * (tp + fp) / c.n, 100 * tp / c.positives
        a.scatter(x, y, marker=marker, color=color, s=55,
                  **({"edgecolors": TEAL, "linewidths": 1.4} if marker == "o" else {}))
        a.annotate(text, (x, y), xytext=offset, textcoords="offset points", fontsize=8.5,
                   color=TEAL if marker == "o" else color, weight="bold" if "fusion" in label else "normal",
                   ha="right" if offset[0] < -9 else "left")
    a.axvline(40, color=GRAY, ls="--", lw=1)
    a.set_xlim(15, 63)
    a.set_ylim(30, 103)
    a.grid(color=FAINT, lw=.6)
    a.set_axisbelow(True)
    a.set_xlabel("Positive-screen burden (%)")
    a.set_ylabel("Sensitivity (%)")
    a.tick_params(labelsize=8.5)
    for row, (label, tp, fp) in enumerate(points):
        y = row if row < 5 else row + .35
        b.barh(y, tp, color=GREEN, height=.62)
        b.barh(y, fp, left=tp, color=RED, hatch="//", edgecolor="white", linewidth=0, height=.62)
        if "fusion" in label:
            b.barh(y, tp + fp, fill=False, edgecolor=INK, linewidth=1.2, height=.62)
        for x, value in ((tp / 2, tp), (tp + fp / 2, fp)):
            b.text(x, y, str(value), color="white", ha="center", va="center", fontsize=8.5,
                   bbox=dict(boxstyle="square,pad=.05", fc=GREEN if x < tp else RED, ec="none"))
        b.text(tp + fp + 1.5, y, str(tp + fp), va="center", fontsize=8.5,
               weight="bold" if "fusion" in label else "normal")
    b.axhline(4.68, color=GRAY, ls=":", lw=.8)
    b.set_yticks([0, 1, 2, 3, 4, 5.35], [p[0] for p in points], fontsize=8.5)
    b.get_yticklabels()[2].set_weight("bold")
    b.invert_yaxis()
    b.set_xlim(0, 74)
    b.set_xticks([0, 20, 40, 60])
    b.tick_params(axis="x", labelsize=8.5)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    b.set_xlabel("Positive screens (participants)")
    fig.text(.035, .935, "A   Held-out operating points", weight="bold", fontsize=11)
    fig.text(.57, .935, "B   Positive-screen composition", weight="bold", fontsize=11)
    fig.text(.04, .098, "Dashed line: 40% training cap.", fontsize=8.5)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=GREEN),
                        Rectangle((0, 0), 1, 1, facecolor=RED, hatch="//", edgecolor="white")],
               labels=["Detected anemia", "False positive"], ncol=2, frameon=False, fontsize=8.5,
               loc="center right", bbox_to_anchor=(.98, .115))
    fig.text(.04, .035, f"* Exploratory candidate.  † Original85 uses its standalone policy on the same {c.n} "
                        "participants.", fontsize=8.5)
    save(fig, out, "image14")


def fig13(c, out):
    fig, ax = page(2048, 758)
    eye = c.m[f"eyelid_control_{mv.SEEDS[0]}_decision"].astype(bool)
    nail = c.m[f"nail_control_{mv.SEEDS[0]}_decision"].astype(bool)
    for left, label, title in ((362, 1, "Recorded anemia"), (1362, 0, "No recorded anemia")):
        group = c.y == label
        ax.text(left + 316, 72, f"{title} ({group.sum()})", ha="center", va="center", weight="bold")
        ax.text(left + 316, 208, "Fingernail screen", ha="center", va="center")
        ax.text(left + 152, 257, "Positive", ha="center", va="center", fontsize=9)
        ax.text(left + 481, 257, "Negative", ha="center", va="center", fontsize=9)
        ax.text(left - 24, 379, "Positive", ha="right", va="center", fontsize=9)
        ax.text(left - 24, 556, "Negative", ha="right", va="center", fontsize=9)
        ax.text(left - 235, 468, "E4 LightGBM screen", rotation=90, ha="center", va="center")
        for x, y, e, n, edge, fill, name in (
                (0, 295, True, True, GRAY, "#edf0f5", "Both positive"),
                (329, 295, True, False, MAROON, "#f9e9ee", "Eyelid only"),
                (0, 473, False, True, TEAL, "#e5f3f3", "Nail only"),
                (329, 473, False, False, "#93a3b8", "#edf0f5", "Neither")):
            value = int((group & (eye == e) & (nail == n)).sum())
            box(ax, left + x, y, 304, 165, edge, fill, 1.0)
            ax.text(left + x + 152, y + 62, str(value), ha="center", va="center", weight="bold", fontsize=18)
            ax.text(left + x + 152, y + 126, name, ha="center", va="center", fontsize=9.6)
    ax.text(72, 716, "Cells count combinations of the two matched single-site screening decisions.",
            va="center", fontsize=9.6)
    save(fig, out, "image15")


def fig14(c, out):
    fig = plt.figure(figsize=(2048 / 300, 1146 / 300), dpi=300)
    a = fig.add_axes([.12, .38, .368, .51])
    b = fig.add_axes([.602, .38, .368, .51])
    for label, method, color, ls in (("Geometric fusion*", mv.FUSION, NAVY, "-"),
                                     ("Matched fingernail", "base__nail", TEAL, "--"),
                                     ("Matched E4 LightGBM", "base__e4", MAROON, "-."),
                                     ("Supporting matched E5", "base__eye", GRAY, ":")):
        s, r = scores(c, method), c.row(method)
        x, y, _ = roc_curve(c.y, s)
        precision, recall, _ = precision_recall_curve(c.y, s)
        text = f"{label}   {r['auroc']:.4f} / {r['ap']:.4f}"
        a.plot(x, y, color=color, ls=ls, lw=1.5, label=text)
        b.step(recall, precision, where="post", color=color, ls=ls, lw=1.5)
    a.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=.8)
    share = c.positives / c.n
    b.axhline(share, color=GRAY, ls=":", lw=.8)
    b.text(.99, share + .045, f"Prevalence {c.positives}/{c.n}", ha="right", fontsize=8.5, color=GRAY,
           bbox=dict(fc="white", ec="none", pad=.5))
    for ax, title, xl, yl in ((a, "A  ROC", "False-positive rate", "Sensitivity"),
                              (b, "B  Precision–recall", "Recall (sensitivity)", "Precision")):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color=FAINT, lw=.6)
        ax.tick_params(labelsize=8.5)
    fig.legend(*a.get_legend_handles_labels(), ncol=2, frameon=False, fontsize=8.8, loc="lower center",
               bbox_to_anchor=(.5, .08), title="AUROC / average precision", title_fontsize=9)
    fig.text(.04, .025, "* Exploratory candidate highlighted after examining held-out results.", fontsize=8.8)
    save(fig, out, "image16")


def seed_values(c):
    family, _ = mv.analyze.family_predictions(c.s, c.specs, c.audit)
    pi = list(mv.analyze.m.POLICIES).index("joint50")
    rows = []
    for label, key, kind in (("Fixed matched nail", "nail_control", "saved"),
                             ("Fixed geometric*", "fusion", "saved"),
                             ("Nested dual-site", "nested_dual_site", "family"),
                             ("Nested probability", "nested_probability", "family"),
                             ("Nested feature", "nested_feature", "family"),
                             ("Nested stacking", "nested_stack", "family")):
        values = []
        for i, seed in enumerate(mv.SEEDS):
            if kind == "saved":
                r = mv.measure(c.y, c.m[f"{key}_{seed}_score"], c.m[f"{key}_{seed}_decision"])
            else:
                r = mv.measure(c.y, family[key]["scores"][i, pi], family[key]["decisions"][i, pi])
            values.append((100 * r["acc"], 100 * r["sens"]))
        rows.append((label, np.asarray(values)))
    return rows


def fig15(c, out):
    fig = plt.figure(figsize=(2048 / 300, 952 / 300), dpi=300)
    axes = [fig.add_axes([.28, .23, .31, .56]), fig.add_axes([.67, .23, .31, .56])]
    rows = seed_values(c)
    for k, (ax, title) in enumerate(zip(axes, ("Accuracy (%)", "Sensitivity (%)"))):
        for y, (label, values) in enumerate(rows):
            color, marker = (TEAL, "^") if y == 0 else (NAVY, "D") if y == 1 else (NAVY, "s") if y == 2 else (GRAY, "o")
            v = values[:, k]
            ax.errorbar(v.mean(), y, xerr=v.std(), color=color, marker=marker, ms=6, capsize=4, lw=1.4)
            ax.scatter(v, [y - .15, y, y + .15], facecolor="white", edgecolor=color, s=20, zorder=3)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(5.5, -.5)
        ax.axhline(2.5, color=GRAY, ls=":", lw=.8)
        ax.grid(axis="x", color=FAINT, lw=.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8.5)
    every = np.concatenate([v for _, v in rows])
    for k, ax in enumerate(axes):
        ax.set_xlim(5 * np.floor((every[:, k].min() - 4) / 5), 5 * np.ceil((every[:, k].max() + 3) / 5))
    axes[0].set_yticks(range(6), [r[0] for r in rows], fontsize=8.8)
    for i in range(3):
        axes[0].get_yticklabels()[i].set_weight("bold")
    axes[1].set_yticks([])
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", color=GRAY),
                        plt.Line2D([], [], marker="s", color=GRAY)],
               labels=["Individual seed", "Mean ± seed SD"], ncol=2, frameon=False, fontsize=8.8,
               loc="upper right", bbox_to_anchor=(.99, .99))
    fig.text(.04, .07, f"Three seeds reuse the same {c.n} people. SD describes seed variation.", fontsize=8.8)
    fig.text(.04, .022, "* Fixed geometric fusion was highlighted after examining held-out results.", fontsize=8.8)
    save(fig, out, "image17")


def fig16(c, out):
    fig = plt.figure(figsize=(2048 / 300, 645 / 300), dpi=300)
    ax = fig.add_axes([.18, .41, .79, .53])
    boot = json.loads((c.robust / "three_seed_bootstrap.json").read_text())
    ci = boot["results"]["fusion"]["paired_difference_vs_nail"]
    rows = seed_values(c)
    for y, (label, key, k) in enumerate((("Accuracy", "accuracy", 0), ("Sensitivity", "sensitivity", 1))):
        point = rows[1][1][:, k].mean() - rows[0][1][:, k].mean()
        low, high = (100 * v for v in ci[key]["ci95"])
        ax.errorbar(point, y, xerr=[[point - low], [high - point]], color=NAVY, marker="D", ms=7, capsize=6, lw=1.6)
        ax.text(point, y + .42, f"{point:+.2f}  [{low:+.2f}, {high:+.2f}]", ha="center", va="center", fontsize=9)
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.set_yticks([0, 1], ["Accuracy", "Sensitivity"], fontsize=9)
    ax.set_ylim(1.65, -.4)
    ax.set_xlim(-10, 42)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Fusion minus matched nail (percentage points)", fontsize=9.5)
    fig.text(.04, .06, "Points are observed differences across seeds. Intervals use 2,000 paired participant "
                       "resamples.", fontsize=8.8)
    save(fig, out, "image18")


def robustness_figures(c, out):
    figures = importlib.import_module("figures")
    table = figures.index(figures.load(c.robust / "condition_summary.csv"))
    # The standalone eyelid result (119) is unchanged; reuse its sealed rows for the charts.
    sealed = figures.index(figures.load(
        ROOT / "data/processed/representative/robustness/2026-11-25_v2/condition_summary.csv"))
    table.update({k: v for k, v in sealed.items() if k[0] == "eyelid"})
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "black", "text.color": "black",
                         "axes.labelcolor": "black"})
    figures.severity(table, out)
    figures.heatmap(table, out)
    os.replace(out / "02_severity.png", out / "image19.png")
    os.replace(out / "03_fusion_scenarios.png", out / "image20.png")
    for extra in out.glob("0*.pdf"):
        extra.unlink()
    plt.rcParams.update(BASE)

    fig = plt.figure(figsize=(2048 / 300, 910 / 300), dpi=300)
    for i, (family, title, letter) in enumerate((("gaussian", "Gaussian noise", "A"), ("blur", "Gaussian blur", "B"),
                                                 ("jpeg", "JPEG compression", "C"))):
        ax = fig.add_axes([.14 + i * .285, .26, .25, .59])
        for j, (model, name, color, ls, marker) in enumerate((
                ("eyelid", "Eyelid", MAROON, "-.", "s"), ("nail", "Fingernail", TEAL, "--", "^"),
                ("fusion", "Dual-site fusion", NAVY, "-", "D"))):
            scenario = "both" if model == "fusion" else model + "_only"
            p, lo, hi = (np.array([figures.field(table, model, scenario, family, level, "sensitivity", col)
                                   for level in figures.LEVELS]) for col in ("delta", "delta_ci_low", "delta_ci_high"))
            ax.errorbar(np.arange(3) + .08 * (j - 1), p, yerr=[p - lo, hi - p], color=color, ls=ls, marker=marker,
                        ms=5, lw=1.3, capsize=3, label=name)
        ax.axhline(0, color=GRAY, ls="--", lw=1)
        ax.set_ylim(-78, 9)
        ax.set_yticks([0, -25, -50, -75])
        ax.grid(axis="y", color=FAINT, lw=.6)
        ax.set_xticks(range(3), ["Low", "Medium", "High"], fontsize=9)
        ax.set_title(f"{letter}  {title}", loc="left", weight="bold", fontsize=10)
        if i:
            ax.set_yticklabels([])
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        else:
            ax.set_ylabel("Sensitivity change\n(percentage points)")
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, frameon=False, fontsize=9, loc="lower center",
               bbox_to_anchor=(.5, .06))
    fig.text(.5, .035, "Bars show paired 95% confidence intervals.", ha="center", fontsize=9, color=GRAY)
    save(fig, out, "image956")


def high_blur_nail() -> tuple[list, np.ndarray]:
    """Standalone nail scores under high blur, for the 114 reviewed participants."""
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("refit114", HERE / "run.py")
    refit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refit)
    shared, nail_code = (importlib.import_module(n) for n in ("shared", "nail"))
    reviewed = sorted(i["subject_id"] for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"])
    embeddings, payload = refit.embed_nails(reviewed)
    import types
    nails = types.SimpleNamespace(subjects=np.asarray(reviewed), features=embeddings, payload=payload)
    for kind, level, _, amount, seed in shared.conditions():
        if kind == "blur" and level == "high":
            return reviewed, nail_code.degrade(nails, kind, amount, seed)
    raise ValueError("No high blur condition")


def fig_c3(c, out, reviewed, degraded):
    import importlib
    nail_code = importlib.import_module("nail")
    ids = c.o["subjects"].tolist()
    rows = degraded[[reviewed.index(s) for s in ids]]
    base = mv.RUN / f"cohort{c.n}"
    blurred = np.full(c.n, np.nan)
    with np.load(base / "nail_original85_private.npz", allow_pickle=False) as a:
        cutoff = a["threshold"]
    heads = {}
    refit_dir = base
    for f in range(1, 6):
        path = refit_dir / f"nail_original85_fold_{f}.joblib"
        heads[f] = joblib.load(path)
        blurred[c.folds == f] = nail_code._predict(heads[f], rows[c.folds == f])
    x, y = c.o["score"] - cutoff, blurred - cutoff
    before, after = x >= 0, y >= 0
    plain = mv.measure(c.y, c.o["score"], before)
    worse = mv.measure(c.y, blurred, after)
    fig = plt.figure(figsize=(2048 / 300, 1275 / 300), dpi=300)
    fig.text(.03, .945, f"Sensitivity   {100 * plain['sens']:.2f}% → {100 * worse['sens']:.2f}%", weight="bold",
             fontsize=11)
    fig.text(.97, .945, f"AUROC   {plain['auroc']:.4f} → {worse['auroc']:.4f}", ha="right", color=GRAY)
    fig.add_artist(plt.Line2D([.03, .97], [.91, .91], color=FAINT, transform=fig.transFigure))
    for left, label, title, color, shade, letter, note in (
            (.11, 1, "Anemia", RED, "#f7eeee", "A", "missed cases"),
            (.59, 0, "No anemia", GREEN, "#edf3f1", "B", "false positives cleared")):
        ax = fig.add_axes([left, .23, .36, .58])
        group = c.y == label
        flipped, kept = group & before & ~after, group & (before == after)
        ax.add_patch(Rectangle((0, -.85), .6, .85, color=shade, zorder=0))
        ax.scatter(x[kept], y[kept], s=18, facecolor="white", edgecolor=TEAL, linewidth=1, label="Decision unchanged")
        ax.scatter(x[flipped], y[flipped], s=40, marker="v", color=color, edgecolor="white", linewidth=.5)
        gained = group & ~before & after
        if gained.any():
            ax.scatter(x[gained], y[gained], s=40, marker="^", color=color)
        ax.axhline(0, color=GRAY, ls="--", lw=1.1)
        ax.axvline(0, color=GRAY, ls="--", lw=1.1)
        ax.plot([-.85, .6], [-.85, .6], ls=":", color="#93a3b8", lw=1)
        ax.set_xlim(-.85, .6)
        ax.set_ylim(-.85, .6)
        ax.set_xticks([-.8, -.6, -.4, -.2, 0, .2, .4, .6], ["−0.8", "−0.6", "−0.4", "−0.2", "0", "0.2", "0.4", "0.6"],
                      fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(color=FAINT, lw=.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{letter}  {title} (n = {group.sum()})", loc="left", weight="bold", fontsize=10)
        ax.text(.57, -.76, f"{int(flipped.sum())} {note}", ha="right", color=color, weight="bold",
                bbox=dict(fc="white", ec="none", pad=1.5), fontsize=9)
        if label:
            ax.set_ylabel("High-blur score minus cutoff")
    fig.text(.53, .14, "Clean score minus cutoff", ha="center")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", color=TEAL),
                        plt.Line2D([], [], color=GRAY, ls="--"),
                        plt.Line2D([], [], marker="v", ls="", color=GRAY),
                        plt.Line2D([], [], color="#93a3b8", ls=":")],
               labels=["Decision unchanged", "Original cutoff (0)", "Positive to negative", "Equal scores"],
               ncol=2, frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.53, .0))
    save(fig, out, "image957")
    counts = {"lost_cases": int(((c.y == 1) & before & ~after).sum()),
              "cleared_fp": int(((c.y == 0) & before & ~after).sum()),
              "gained": int((~before & after).sum()),
              "clean_detected": plain["tp"], "clean_fp": plain["fp"],
              "auroc_clean": plain["auroc"], "auroc_blur": worse["auroc"]}
    (out / "high_blur_counts.json").write_text(json.dumps(counts))


def fig_folds(c, out):
    with np.load(ROOT / "data/processed/representative/eyelid/e4/candidate_predictions.npz", allow_pickle=False):
        pass
    sealed = list(csv.DictReader((ROOT / "generated/chapter4-targeted-2026-12-13.Jg9ETB/analysis/"
                                  "fold_metrics.csv").open()))
    series = [("E4", "#8a3551", [r for r in sealed if r["model"] == "E4"])]
    pairs = [("Nail Original85", "#096b72", c.o["score"], c.o["decision"].astype(bool))]
    for name, key, color in (("Matched eyelid", "eyelid_control", "#514293"), ("Matched nail", "nail_control", "#467b93"),
                             ("Geometric fusion", "fusion", "#b57216")):
        pairs.append((name, color, c.m[f"{key}_{mv.SEEDS[0]}_score"], c.m[f"{key}_{mv.SEEDS[0]}_decision"]))
    for name, color, score, decision in pairs:
        rows = []
        for f in range(1, 6):
            test = c.folds == f
            r = mv.measure(c.y[test], score[test], decision[test])
            rows.append({"sensitivity": r["sens"], "specificity": r["spec"], "accuracy": r["acc"], "auroc": r["auroc"]})
        series.append((name, color, rows))
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, (("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
                                            ("accuracy", "Accuracy"), ("auroc", "AUROC"))):
        for name, color, rows in series:
            ax.plot(range(1, 6), [100 * float(r[key]) for r in rows], "o-", color=color, ms=4, lw=1.3, alpha=.9,
                    label=name)
        ax.set(title=title, xlabel="Held-out fold", ylabel="%", xticks=range(1, 6))
        ax.grid(axis="y", color="#eeeeee")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    save(fig, out, "image958", 285)


def fig_training(c, out):
    """Keep the unchanged eyelid panel and redraw only the nail variance panel."""
    from PIL import Image
    old = Image.open(mv.OUT / "old" / "image959.png").convert("RGB")
    width, height = old.size
    split = 1165
    fig = plt.figure(figsize=((width - split) / 285, height / 285), dpi=285)
    ax = fig.add_axes([.17, .13, .81, .80])
    for f, color in zip(range(1, 6), ("#8a3551", "#096b72", "#514293", "#467b93", "#b57216")):
        head = joblib.load(mv.RUN / f"cohort{c.n}" / f"nail_original85_fold_{f}.joblib")
        ratio = head["pca"].explained_variance_ratio_
        ax.plot(range(1, 9), 100 * np.cumsum(ratio), ".-", color=color, label=f"Fold {f}")
    ax.set(xlabel="PCA components", ylabel="Cumulative explained variance (%)", title="Nail refitted outer pipelines",
           xticks=range(1, 9))
    ax.legend(frameon=False, fontsize=7)
    part = out / "right.png"
    save(fig, out, "right", 285)
    canvas = old.copy()
    canvas.paste(Image.open(part).convert("RGB").resize((width - split, height)), (split, 0))
    canvas.save(out / "image959.png")
    part.unlink()


def main() -> None:
    os.umask(0o077)
    plt.rcParams.update(BASE)
    reviewed, degraded = high_blur_nail()
    for n in (113, 114):
        c = mv.Cohort(n)
        out = mv.OUT / f"figures{n}"
        out.mkdir(exist_ok=True)
        plt.rcParams.update(BASE)
        fig08(c, out)
        fig11(c, out, mv.measure(c.y, c.o["score"], c.o["decision"]))
        fig12(c, out)
        fig13(c, out)
        fig14(c, out)
        fig15(c, out)
        fig16(c, out)
        robustness_figures(c, out)
        fig_c3(c, out, reviewed, degraded)
        plt.rcParams.update(matplotlib.rcParamsDefault)
        plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
        fig_folds(c, out)
        fig_training(c, out)
        print(n, "drawn", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
