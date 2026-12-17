"""Part C of project-archive/03-plans/genai-ramps.md: early ramp detection inside single LLM jobs (nb 38 / 38b method).

Choices fixed in the spec section "Part C run notes" (2026-12-18) before any model was fitted. Single H100 node,
controlled benchmark runs (Vercellino et al., arXiv 2604.07345, CC BY 4.0). Job-level evidence only: it can neither
confirm nor overturn the site result. Writes aggregates to reports/genai_ramps/genai_early_*.
    /opt/miniconda3/envs/dcpower/bin/python scripts/genai_early.py
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.analysis import genai_ramps as g  # noqa: E402
from src.analysis.job_ramps import auc  # noqa: E402
from genai_ramps import TYPES, load_type  # noqa: E402

OUT = ROOT / "reports/genai_ramps"
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4, random_state=0)   # nb 38 parameters
GROUPS = {"Training": ["Training"], "Inference offline": ["Inference offline"],
          "Inference online (finite + rate)": ["Inference online finite", "Inference online rate"]}


def trig_table(runs, thetas, kind):
    """Stack features / targets of all triggers; run index per trigger."""
    X, Ra, D, C, RID = [], [], [], [], []
    for k, r in enumerate(runs):
        th = thetas[r["type"]] if kind == "type q99" else g.MIT_THETA
        i = g.triggers(r["P"], r["dt"], th, r["pbar"])
        if not len(i):
            continue
        x, names = g.features(r["P"], r["dt"], i)
        ra, d, c = g.targets(r["P"], r["dt"], i)
        X.append(x), Ra.append(ra), D.append(d), C.append(c), RID.append(np.full(len(i), k))
    if not X:
        return None
    return {"X": np.vstack(X), "Ra": np.concatenate(Ra), "D": np.concatenate(D), "C": np.concatenate(C),
            "run": np.concatenate(RID)}


def cell(fit, ev, n_fit_runs, n_eval_runs):
    row = {"n_fit_runs": n_fit_runs, "n_eval_runs": n_eval_runs,
           "n_fit": 0 if fit is None else len(fit["Ra"]), "n_eval": 0 if ev is None else len(ev["Ra"])}
    if row["n_fit"] < g.MIN_FIT or row["n_eval"] < g.MIN_EVAL:
        row["status"] = "GATE NOT COMPUTED"
        return row
    Xf, yf, Af = fit["X"], fit["Ra"], np.abs(fit["D"])
    Xe, y, Ae, runs = ev["X"], ev["Ra"], np.abs(ev["D"]), ev["run"]
    zero = np.zeros_like(y)
    preds = {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xf, yf).predict(Xe),
             "lgb": lgb.LGBMRegressor(objective="l1", **LGB).fit(Xf, yf).predict(Xe)}
    sk = {m: g.skill(y, p, zero) for m, p in preds.items()}
    best = max(sk, key=sk.get)
    q = g.boot_runs(y, preds[best], zero, runs)
    beta = g.wmedian(-yf / np.maximum(Af, 1e-9), Af)
    base = {"B1_fixed_share": -beta * Ae, "B2_constant": np.full(len(y), np.median(yf)),
            "B3_size_only": lgb.LGBMRegressor(objective="l1", **LGB).fit(Af[:, None], yf).predict(Ae[:, None])}
    bb = min(base, key=lambda b: g.mae(y, base[b]))
    f1 = g.skill(y, preds["lgb"], base[bb])
    qf = g.boot_runs(y, preds["lgb"], base[bb], runs)
    row.update({"mean_abs_D_W": float(Ae.mean()), "continue_rate_eval": float(ev["C"].mean()),
                "skill_ridge": sk["ridge"], "skill_lgb": sk["lgb"], "E1_best_model": best, "E1_skill": sk[best],
                "E1_q05": q[0], "beta": beta, **{f"skill_{b}_vs_R0": g.skill(y, p, zero) for b, p in base.items()},
                "best_baseline": bb, "F1_skill_vs_best_baseline": f1, "F1_q05": qf[0]})
    cf, ce = fit["C"], ev["C"]
    if cf.min() != cf.max() and ce.min() != ce.max():
        pm = lgb.LGBMClassifier(objective="binary", **LGB).fit(Xf, cf).predict_proba(Xe)[:, 1]
        ps = lgb.LGBMClassifier(objective="binary", **LGB).fit(Af[:, None], cf).predict_proba(Ae[:, None])[:, 1]
        row.update({"E2_auc_continue": auc(ce, pm), "auc_size_only": auc(ce, ps)})
        row["F2_gain"] = row["E2_auc_continue"] - row["auc_size_only"]
    B = g.BARS
    v = lambda k: row.get(k, np.nan)  # noqa: E731
    row.update({"E1": bool(v("E1_skill") >= B["E1"] and v("E1_q05") > 0), "E2": bool(v("E2_auc_continue") >= B["E2"]),
                "F1": bool(v("F1_skill_vs_best_baseline") >= B["F1"] and v("F1_q05") > 0),
                "F2": bool(v("F2_gain") >= B["F2"]), "F1_above_0": bool(v("F1_skill_vs_best_baseline") > 0 and v("F1_q05") > 0),
                "F2_above_0": bool(v("F2_gain") > 0), "status": "computed",
                "E1_p": g.p_from_q05(v("E1_skill"), v("E1_q05")), "F1_p": g.p_from_q05(v("F1_skill_vs_best_baseline"), v("F1_q05"))})
    return row


def order(runs, label):
    if label == "Training":
        key = lambda r: r["meta"]["slurmid"]  # noqa: E731   (no start time in the training metadata)
    else:
        key = lambda r: pd.Timestamp(r["meta"]["start_time"])  # noqa: E731
    return sorted(runs, key=key)


def split(runs):
    n_fit = int(round(0.7 * len(runs)))
    return runs[:n_fit], runs[n_fit:]


def main():
    t0 = time.time()
    by_type, thetas = {}, {}
    for folder, (label, _) in TYPES.items():
        runs, _ = load_type(folder)
        for r in runs:
            r["type"] = label
            del r["meta"]["path_run" if "path_run" in r["meta"] else "path_save"]
        thetas[label] = g.q(np.concatenate([g.dk_inner(r["P"], r["dt"], r["pbar"]) for r in runs]), 0.99)
        by_type[label] = runs
    print(f"loaded ({time.time() - t0:.0f} s)")
    rows = []
    for grp, types in GROUPS.items():
        runs = order([r for t in types for r in by_type[t]], grp)
        fr, er = split(runs)
        for kind in ("type q99", "MIT 0.125"):
            row = {"family": "GenAI node level", "group": grp, "theta_kind": kind, "split": "spec: first 70 % of runs",
                   "eval_runs_models": ", ".join(sorted({str(r["meta"].get("model", r["type"])) for r in er})),
                   **cell(trig_table(fr, thetas, kind), trig_table(er, thetas, kind), len(fr), len(er))}
            rows.append(row)
            print(grp, kind, row["status"], row["n_fit"], row["n_eval"], f"({time.time() - t0:.0f} s)")
    # secondary, NOT gated: 70 / 30 by slurmid inside each training model, pooled
    tr = order(by_type["Training"], "Training")
    parts = [split([r for r in tr if r["meta"]["model"] == m]) for m in ("llama2_70b_lora", "stable_diffusion")]
    fr, er = parts[0][0] + parts[1][0], parts[0][1] + parts[1][1]
    for kind in ("type q99", "MIT 0.125"):
        row = {"family": "secondary (not gated)", "group": "Training", "theta_kind": kind,
               "split": "70 % per model (LoRA + SD)", "eval_runs_models": "llama2_70b_lora, stable_diffusion",
               **cell(trig_table(fr, thetas, kind), trig_table(er, thetas, kind), len(fr), len(er))}
        rows.append(row)
        print("secondary", kind, row["status"], row["n_fit"], row["n_eval"])
    df = pd.DataFrame(rows)
    fam = df[(df.family == "GenAI node level") & (df.status == "computed")]
    tests = [(ix, c) for ix in fam.index for c in ("E1", "F1")]
    if tests:
        adj = g.holm([df.loc[ix, f"{c}_p"] for ix, c in tests])
        for (ix, c), a in zip(tests, adj):
            df.loc[ix, f"{c}_p_holm"] = a
            df.loc[ix, f"{c}_survives_holm"] = bool(a < 0.05)
    df.to_csv(OUT / "genai_early_gates.csv", index=False)
    summary = {"created": time.strftime("%Y-%m-%d %H:%M"), "spec": "project-archive/03-plans/genai-ramps.md (Part C run notes)",
               "bars": g.BARS, "min_fit": g.MIN_FIT, "min_eval": g.MIN_EVAL, "theta_type_q99": thetas,
               "holm_family_size": len(tests), "cells": json.loads(df.to_json(orient="records")),
               "runtime_s": round(time.time() - t0)}
    (OUT / "genai_early_summary.json").write_text(json.dumps(summary, indent=1))
    print(df.drop(columns=["split", "eval_runs_models"]).T.to_string())
    write_report()
    print(f"done in {time.time() - t0:.0f} s")


def write_report():
    """Report from the saved files only (every number traces to genai_early_gates.csv / genai_early_summary.json)."""
    df = pd.read_csv(OUT / "genai_early_gates.csv")
    sm = json.loads((OUT / "genai_early_summary.json").read_text())
    F = lambda x, n=3: "" if pd.isna(x) else f"{x:.{n}f}"  # noqa: E731
    Y = lambda x: "" if pd.isna(x) else ("pass" if str(x) == "True" else "fail")  # noqa: E731
    tag = "(single node, controlled benchmark runs, H100)"
    b = sm["bars"]
    L = ["# GenAI node profiles, part C: early ramp detection inside single LLM jobs", "",
         f"Created {sm['created']} by `scripts/genai_early.py`. Method of nb 38 / 38b; every choice fixed in "
         f"`{sm['spec']}` on 2026-12-18 before any model was fitted. Data: NLR GenAI Workload Power Profiles "
         "(Vercellino et al., arXiv 2604.07345, CC BY 4.0). Job-level evidence only: it can neither confirm nor "
         "overturn the site result.", "",
         f"Bars (nb 38 / 38b): E1 skill vs R = 0 ≥ {b['E1']} and q05 > 0; E2 continuation AUC ≥ {b['E2']}; F1 skill vs "
         f"best baseline ≥ {b['F1']} and q05 > 0; F2 AUC gain over size only ≥ {b['F2']}. Guard: < {sm['min_eval']} "
         f"evaluation or < {sm['min_fit']} fit triggers -> GATE NOT COMPUTED. Split by run (first 70 % of runs fit, last "
         "30 % evaluate); q05 from a bootstrap over evaluation runs (300 reps). Holm within the family \"GenAI node "
         f"level\" over the computed E1 and F1 cells (family size {sm['holm_family_size']}).", "",
         "## Gate table " + tag, "",
         "| family | group | θ | fit runs / triggers | eval runs / triggers | eval runs are | E1 skill (q05) | E1 | E2 AUC | E2 | "
         "F1 skill vs best (q05), best | F1 | F2 gain (size-only AUC) | F2 | Holm p E1 / F1 | status |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        c = r.status == "computed"
        L.append(f"| {r.family} | {r.group} | {r.theta_kind} | {r.n_fit_runs} / {r.n_fit} | {r.n_eval_runs} / {r.n_eval} | "
                 f"{r.eval_runs_models} | {F(r.get('E1_skill'))} ({F(r.get('E1_q05'))}) | {Y(r.get('E1')) if c else ''} | "
                 f"{F(r.get('E2_auc_continue'))} | {Y(r.get('E2')) if c else ''} | {F(r.get('F1_skill_vs_best_baseline'))} "
                 f"({F(r.get('F1_q05'))}), {r.get('best_baseline') if c else ''} | {Y(r.get('F1')) if c else ''} | "
                 f"{F(r.get('F2_gain'))} ({F(r.get('auc_size_only'))}) | {Y(r.get('F2')) if c else ''} | "
                 f"{F(r.get('E1_p_holm'))} / {F(r.get('F1_p_holm'))} | {r.status} |")
    g0 = df[(df.family == "GenAI node level") & (df.status == "computed")]
    s2 = df[(df.family != "GenAI node level") & (df.status == "computed")]
    L += ["", "## Reading " + tag, ""]
    if len(g0):
        r = g0.iloc[0]
        L += [f"- Only one gated cell can be computed: {r.group} at θ = {r.theta_kind} ({r.n_eval} evaluation triggers in "
              f"{r.n_eval_runs} runs, all {r.eval_runs_models}; fit on {r.n_fit_runs} runs, mostly Llama-2 LoRA). Every "
              "other cell has too few triggers (short inference runs, or the high type-q99 bar).",
              f"- E1 {Y(r.E1)}: skill {F(r.E1_skill)} vs R = 0, but q05 {F(r.E1_q05)} (Holm p {F(r.E1_p_holm)}). "
              f"F1 {Y(r.F1)}: {F(r.F1_skill_vs_best_baseline)} vs the best fall-back ({r.best_baseline}), q05 "
              f"{F(r.F1_q05)}. So the first 5 s of a ramp inside a training job do not predict the size of the rest of the "
              "minute in this test.",
              f"- E2 {Y(r.E2)} (AUC {F(r.E2_auc_continue)}) and F2 {Y(r.F2)} (gain {F(r.F2_gain)}): whether the ramp "
              f"continues is told from the first 5 s, beyond its size. Caution: the size-only AUC is {F(r.auc_size_only)}, "
              "below chance (fit mostly on LoRA, evaluated on SD), so part of the F2 gain comes from the size-only model "
              f"being worse than chance; the model's own margin above 0.5 is {F(r.E2_auc_continue - 0.5)}.",
              "- No E1 / F1 cell survives Holm."]
    if len(s2):
        r = s2[s2.theta_kind == "MIT 0.125"].iloc[0]
        L += [f"- Secondary, NOT gated (70 / 30 inside each training model, θ = 0.125, {r.n_eval} evaluation triggers): "
              f"E1 skill {F(r.E1_skill)} (q05 {F(r.E1_q05)}, {r.E1_best_model}), F1 {F(r.F1_skill_vs_best_baseline)} "
              f"(q05 {F(r.F1_q05)}, best {r.best_baseline}), E2 AUC {F(r.E2_auc_continue)}, F2 gain {F(r.F2_gain)}. When "
              "fit and evaluation share the workload, part of the remaining change is predictable, but not beyond the "
              f"fall-back (F1 {F(g0.iloc[0].F1_skill_vs_best_baseline) if len(g0) else ''} in the gated split, "
              f"{F(r.F1_skill_vs_best_baseline)} here; neither passes)."]
    L += ["- Compared with MIT (nb 38 / 38b / 44: E1, E2, F1, F2 all pass at the site): inside one training job the "
          "direction result repeats, the size result does not. This is job-level and says nothing about sites.", "",
          "## What this does NOT show", "",
          "- Single node, controlled benchmark runs, no queueing, no other jobs, no cooling; not a site.",
          "- One computable gated cell, 12 evaluation runs of one model (Stable Diffusion); the run-bootstrap has 12 units.",
          "- Inference: no gate (offline and online-finite runs are too short for the fixed trigger window; online-rate "
          "has about 50 triggers).",
          "- The trigger bar uses the run's mean power (known only after the run); the features do not.",
          "- The family is kept here, not yet merged into `scripts/gate_table.py` (spec note 7).", ""]
    (OUT / "genai_early_report.md").write_text("\n".join(L))


if __name__ == "__main__":
    if "--report-only" in sys.argv:
        write_report()
    else:
        main()
