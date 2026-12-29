"""Manuscript table text for the 113 and 114 refits, computed from saved private outputs.

Writes aggregate strings only. The 113 output is compared with the current manuscript
before the 114 output replaces it.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.fusion.dual_site_optimization import analyze  # noqa: E402

RUN = ROOT / "data/processed/cohort114_rerun_2026-12-16"
OUT = ROOT / "generated/manuscript-114-2026-12-16"
SEEDS = (20261029, 20261030, 20261031)
FUSION = "prob__e4__nail__geometric__raw__0.5"


def counts(y, d):
    d = np.asarray(d, bool)
    return (int((d & (y == 1)).sum()), int((~d & (y == 0)).sum()),
            int((d & (y == 0)).sum()), int((~d & (y == 1)).sum()))


def measure(y, s, d):
    tp, tn, fp, fn = counts(y, d)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, sens=tp / (tp + fn), spec=tn / (tn + fp),
                acc=(tp + tn) / len(y), prec=tp / (tp + fp) if tp + fp else 0.,
                f1=2 * tp / (2 * tp + fp + fn), auroc=roc_auc_score(y, s),
                ap=average_precision_score(y, s), ref=(tp + fp) / len(y))


class Cohort:
    def __init__(self, n: int):
        self.n = n
        base = RUN / f"cohort{n}"
        with np.load(base / "matched_private.npz", allow_pickle=False) as a:
            self.m = {k: a[k] for k in a.files}
        with np.load(base / "nail_original85_private.npz", allow_pickle=False) as a:
            self.o = {k: a[k] for k in a.files}
        search = RUN / "fusion_search" / f"cohort{n}"
        with np.load(search / "oof_predictions_private.npz", allow_pickle=False) as a:
            self.s = {k: a[k] for k in a.files}
        self.metrics = json.loads((search / "metrics.json").read_text())
        self.specs = json.loads((search / "configuration.json").read_text())["specifications"]
        self.audit = json.loads((search / "selection_audit_private.json").read_text())
        self.robust = RUN / "robustness" / f"cohort{n}"
        self.y, self.folds = self.m["labels"], self.m["folds"]
        self.positives = int(self.y.sum())
    
    def row(self, method, policy="joint50", seed=SEEDS[0]):
        found = [r for r in self.metrics if r["method"] == method and r["policy"] == policy and r["seed"] == seed]
        return found[0]

    def csv(self, name):
        with (self.robust / name).open(newline="") as handle:
            return list(csv.DictReader(handle))


def pc(x, d=2):
    return f"{100 * x:.{d}f}"


def tables(c: Cohort) -> dict:
    y, n, a = c.y, c.n, c.positives
    o = measure(y, c.o["score"], c.o["decision"])
    matched = {key: measure(y, c.m[f"{key}_{SEEDS[0]}_score"], c.m[f"{key}_{SEEDS[0]}_decision"])
               for key in ("eyelid_control", "nail_control", "fusion")}
    t = {}

    def line(label, r, first):
        return [label, first, f"{pc(r['sens'])} / {pc(r['spec'])} / {pc(r['acc'])}",
                f"{pc(r['prec'])} / {pc(r['f1'])} / {pc(r['ref'])}", f"{r['auroc']:.4f} / {r['ap']:.4f}"]

    t[630] = [line("Fingernail embedding–logistic, Original85", o, f"{n} ({a})"),
              line("Conjunctival color–LightGBM", matched["eyelid_control"], f"{n} ({a})"),
              line("Fingernail embedding–logistic", matched["nail_control"], f"{n} ({a})"),
              line("Geometric-mean fusion", matched["fusion"], f"{n} ({a})")]

    def config(label, r, ranking=True):
        return [label, f"{r['tp']} / {r['fp']}", pc(r["acc"]), pc(r["sens"]), pc(r["spec"]),
                f"{r['auroc']:.4f} / {r['ap']:.4f}" if ranking else "Binary rule", pc(r["ref"])]

    def search(method):
        r = c.row(method)
        return dict(tp=r["tp"], fp=r["fp"], acc=r["accuracy"], sens=r["sensitivity"], spec=r["specificity"],
                    auroc=r["auroc"], ap=r["ap"], ref=r["referral_rate"])

    t[670] = [config("E4 LightGBM / joint", matched["eyelid_control"]),
              config("Nail / joint", matched["nail_control"]),
              config("E4/nail geometric / joint*", matched["fusion"]),
              config("E4/nail OR / joint", search("decision__e4__nail__or__0.5"), False),
              config("E4/nail AND / joint", search("decision__e4__nail__and__0.5"), False),
              config("Nail / Original85 reference", o)]

    family, _ = analyze.family_predictions(c.s, c.specs, c.audit)
    joint = analyze.m.POLICIES
    pi = list(joint).index("joint50")
    seed_rows = {"Fixed nail": [], "Fixed geometric*": []}
    for seed in SEEDS:
        for label, key in (("Fixed nail", "nail_control"), ("Fixed geometric*", "fusion")):
            seed_rows[label].append(measure(y, c.m[f"{key}_{seed}_score"], c.m[f"{key}_{seed}_decision"]))
    for label, key in (("Nested dual-site", "nested_dual_site"), ("Nested probability", "nested_probability"),
                       ("Nested feature", "nested_feature"), ("Nested stacking", "nested_stack")):
        seed_rows[label] = [measure(y, family[key]["scores"][i, pi], family[key]["decisions"][i, pi])
                            for i in range(3)]
    t[690] = []
    for label, rows in seed_rows.items():
        v = {k: np.asarray([r[k] for r in rows]) for k in ("acc", "sens", "spec", "auroc", "ap", "ref")}
        t[690].append([label, f"{pc(v['acc'].mean())} ± {pc(v['acc'].std())}",
                       f"{pc(v['sens'].mean())} ± {pc(v['sens'].std())}", pc(v["spec"].mean()),
                       f"{v['auroc'].mean():.4f} / {v['ap'].mean():.4f}", pc(v["ref"].mean())])

    # Appendix fold tables.
    def fold_rows(score, decision, cutoff):
        rows = []
        for f in range(1, 6):
            test, train = c.folds == f, c.folds != f
            r = measure(y[test], score[test], decision[test])
            rows.append([str(f), f"{train.sum()} ({y[train].sum()}/{(y[train] == 0).sum()})",
                         f"{test.sum()} ({y[test].sum()}/{(y[test] == 0).sum()})",
                         f"{r['tn']}/{r['fp']}/{r['fn']}/{r['tp']}", f"{cutoff[f - 1]:.4f}",
                         pc(r["sens"], 1), pc(r["spec"], 1), pc(r["acc"], 1), pc(r["prec"], 1), pc(r["f1"], 1),
                         f"{r['auroc']:.3f}", f"{r['ap']:.3f}"])
        return rows

    cut = json.loads((RUN / "summary.json").read_text())[f"cohort{n}"]
    t[1078] = fold_rows(c.o["score"], c.o["decision"].astype(bool), cut["nail_original85"]["cutoffs"])
    for index, key in ((1080, "eyelid_control"), (1082, "nail_control"), (1084, "fusion")):
        t[index] = fold_rows(c.m[f"{key}_{SEEDS[0]}_score"], c.m[f"{key}_{SEEDS[0]}_decision"],
                             cut[f"{key}_{SEEDS[0]}"]["cutoffs"])
    t["folds_paired"] = [[r[0], r[1], r[2]] for r in t[1078]]

    # Fold mean ± SD / pooled (matched and standalone nail columns).
    columns = [(c.o["score"], c.o["decision"].astype(bool))]
    columns += [(c.m[f"{k}_{SEEDS[0]}_score"], c.m[f"{k}_{SEEDS[0]}_decision"])
                for k in ("eyelid_control", "nail_control", "fusion")]
    names = (("Sensitivity", "sens"), ("Specificity", "spec"), ("Accuracy", "acc"), ("Precision", "prec"),
             ("F1", "f1"), ("AUROC", "auroc"), ("Average precision", "ap"), ("Referral", "ref"))
    t[1086] = []
    for label, key in names:
        row = [label]
        for score, decision in columns:
            per = [measure(y[c.folds == f], score[c.folds == f], decision[c.folds == f])[key] for f in range(1, 6)]
            row.append(f"{np.mean(per):.3f} ± {np.std(per, ddof=1):.3f} / {measure(y, score, decision)[key]:.3f}")
        t[1086].append(row)

    # Fold cutoffs at three decimals, from the unrounded saved thresholds.
    def full(seed, method):
        si = list(c.s["seeds"]).index(seed)
        mi = list(c.s["methods"]).index(method)
        return c.s["thresholds"][si, mi, pi]

    t[974] = []
    entries = [("Standalone nail", c.o["decision"].astype(bool), c.o["threshold"])]
    entries += [(f"{name}{seed}", c.m[f"{key}_{seed}_decision"], full(seed, method))
                for seed in SEEDS for name, key, method in (
                    ("Matched eyelid", "eyelid_control", "base__e4"), ("Matched nail", "nail_control", "base__nail"),
                    ("Geometric fusion", "fusion", FUSION))]
    for label, decision, threshold in entries:
        row = [label]
        for f in range(1, 6):
            test = c.folds == f
            tp, tn, fp, fn = counts(y[test], decision[test])
            row.append(f"{np.unique(threshold[test]).item():.3f}{tp}/{tp + fn}, {tn}/{tn + fp}")
        t[974].append(row)

    t[1017] = [["Nail A0/S2, Original85", f"{pc(o['prec'])}†", f"{o['f1']:.4f}†",
                f"{pc((o['sens'] + o['spec']) / 2)}† / {o['ap']:.4f}".replace("0.", ".") ],
               ["Geometric fusion (20261029)", f"{pc(matched['fusion']['prec'])}†", f"{matched['fusion']['f1']:.4f}†",
                f"{pc((matched['fusion']['sens'] + matched['fusion']['spec']) / 2)}† / "
                + f"{matched['fusion']['ap']:.4f}"[1:]]]

    # Degradation condition table (primary seed; noise averaged over realizations).
    summary = c.csv("condition_summary.csv")

    def value(model, kind, level, metric, scenario=None, key="value"):
        rows = [r for r in summary if r["model"] == model and r["kind"] == kind and r["level"] == level
                and r["metric"] == metric and r["model_seed"] in ("", str(SEEDS[0]))
                and (scenario is None or kind == "clean" or r["scenario"] == scenario)]
        return float(rows[0][key])

    t[1042] = []
    conditions = [("Clean", "clean", "clean")] + [
        (f"{label}, {level}", kind, level)
        for label, kind in (("Gaussian", "gaussian"), ("Blur", "blur"), ("JPEG", "jpeg"))
        for level in ("low", "medium", "high")]
    for label, kind, level in conditions:
        level_ = "" if kind == "clean" else level
        row = [label]
        for model, scenario in (("nail", "nail_only"), ("fusion", "both")):  # eyelid column is unchanged (119)
            row.append(" / ".join(pc(value(model, kind, level_, k, scenario))
                                  for k in ("sensitivity", "specificity", "positive_screen_burden")))
        t[1042].append(row)

    seed_metrics = c.csv("seed_metrics.csv")
    t[1047] = []
    for seed in SEEDS:
        for label, scenario in (("Both clean", "clean"), ("Eyelid blurred", "eyelid_only"),
                                ("Fingernail blurred", "nail_only"), ("Both blurred", "both")):
            row = [str(seed), label]
            for model, own in (("fusion", None), ("matched_eyelid", "eyelid"), ("matched_nail", "nail")):
                wanted = scenario
                if own == "eyelid" and scenario == "nail_only" or own == "nail" and scenario == "eyelid_only":
                    wanted = "clean"
                if own and scenario == "both":
                    wanted = own + "_only"
                if own == "eyelid" and scenario == "eyelid_only":
                    wanted = "eyelid_only"
                if own == "nail" and scenario == "nail_only":
                    wanted = "nail_only"
                rows = [r for r in seed_metrics if r["model"] == model and r["model_seed"] == str(seed)
                        and (r["kind"] == "clean" if wanted == "clean" else
                             r["kind"] == "blur" and r["level"] == "high" and r["scenario"] == wanted)]
                row.append(f"{rows[0]['tp']} / {rows[0]['fp']}" if rows else "MISSING")
            t[1047].append(row)

    clean = c.robust / "clean_tests"
    read = lambda name: list(csv.DictReader((clean / name).open(newline="")))
    t[1106] = []
    for label, key in (("Matched eyelid", "eyelid_control"), ("Matched nail", "nail_control"),
                       ("Geometric fusion", "fusion")):
        r = matched[key]
        t[1106].append([label, f"{r['tp']}/{r['fn']}", f"{r['tn']}/{r['fp']}", pc(r["sens"], 1), pc(r["spec"], 1),
                        pc(r["acc"], 1), pc(r["prec"], 1), pc(r["f1"], 1), f"{r['auroc']:.3f}", f"{r['ap']:.3f}",
                        pc(r["ref"], 1)])
    t["raw_clean"] = {name: read(f"{name}.csv") for name in (
        "matched_clean_omnibus", "matched_clean_pairs", "matched_clean_rank_metrics",
        "model_condition_interactions", "secondary_anova", "degradation_changes")}
    return t


def extras(c: Cohort, refit, embeddings, reviewed) -> dict:
    """Demographics and training-only operating points (aggregates only)."""
    import statistics
    y, folds, ids = c.y, c.folds, c.m["subjects"].tolist()
    out = {}
    with refit.review.METADATA.open(newline="", encoding="utf-8-sig") as handle:
        people = {r["subject_id"]: r for r in csv.DictReader(handle)}
    ages = [int(people[s]["age"]) for s in ids]
    bands = [sum(lo <= a <= hi for a in ages) for lo, hi in ((15, 17), (18, 29), (30, 44), (45, 65), (66, 200))]
    sex = [people[s]["sex"] for s in ids]
    out["878"] = [str(c.n), f"{min(ages)}–{max(ages)} ({statistics.median(ages):g})", *map(str, bands),
                  f"{sex.count('F')}/{sex.count('M')}", f"{c.positives}/{c.n - c.positives}/0"]

    x = embeddings[[reviewed.index(s) for s in ids]]
    color = np.empty((c.n, 0))
    study = refit.nail_study
    out["1095"] = []
    for f in range(1, 6):
        tr = np.flatnonzero(folds != f)
        inner = np.full(len(tr), np.nan)
        names = np.asarray(ids)
        for a, b in study.inner_partitions(names[tr], y[tr]):
            model = study.fit(x[tr[a]], None, y[tr[a]], color[tr[a]], "S2")
            inner[b] = study.predict(model, x[tr[b]], color[tr[b]])
        cutoff = study.choose_cutoff(y[tr], inner, minimum_specificity=.85, maximum_referral=1.)["threshold"]
        head = joblib.load(RUN / f"cohort{c.n}" / f"nail_original85_fold_{f}.joblib")
        r = measure(y[tr], inner, inner >= cutoff)
        out["1095"].append([str(f), str(int(head["classifier"].n_iter_[0])),
                            pc(float(head["pca"].explained_variance_ratio_.sum()), 1), f"{cutoff:.4f}",
                            pc(r["sens"], 1), pc(r["spec"], 1), pc(r["acc"], 1), pc(r["ref"], 1)])

    mi = list(c.s["methods"]).index(FUSION)
    pi = list(analyze.m.POLICIES).index("joint50")
    out["1097"] = []
    for f in range(1, 6):
        with np.load(RUN / "fusion_search" / f"cohort{c.n}" / "scopes" / f"seed_{SEEDS[0]}_fold_{f}_inner_private.npz",
                     allow_pickle=False) as a:
            train, inner = a["training_indices"], a["inner_scores"][mi]
        cutoff = float(np.unique(c.s["thresholds"][0, mi, pi][folds == f]).item())
        r = measure(y[train], inner, inner >= cutoff)
        out["1097"].append([str(f), f"{cutoff:.4f}", pc(r["sens"], 1), pc(r["spec"], 1), pc(r["acc"], 1),
                            pc(r["ref"], 1)])
    return out


def main() -> None:
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("refit114", HERE / "run.py")
    refit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refit)
    import torch  # one thread each, as in run.py, to avoid an OpenMP crash with LightGBM
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reviewed = sorted(i["subject_id"] for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"])
    embeddings, _ = refit.embed_nails(reviewed)
    with np.load(refit.AUG / "nail_inputs_private.npz", allow_pickle=False) as a:
        previous = a["subjects"].tolist()
    embeddings[[reviewed.index(s) for s in previous]] = np.load(
        refit.AUG / "feature_cache/nail_original.npy", allow_pickle=False)
    for n in (113, 114):
        c = Cohort(n)
        values = tables(c)
        values.update(extras(c, refit, embeddings, reviewed))
        (OUT / f"values{n}.json").write_text(json.dumps(values, indent=1, default=int))
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
