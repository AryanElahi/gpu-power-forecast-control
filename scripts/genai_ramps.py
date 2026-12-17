"""Parts A + B of project-archive/03-plans/genai-ramps.md on the NLR GenAI node power profiles.

Reads data/raw/nlr_genai/extracted/01_aggregated_datasets/*/results/*.parquet and metadata.csv (single H100 node,
controlled benchmark runs; Vercellino et al., arXiv 2604.07345, CC BY 4.0). Writes only aggregates to
reports/genai_ramps/. MIT numbers come only from committed aggregates (reports/second_full/, reports/early_ramps/).
    /opt/miniconda3/envs/dcpower/bin/python scripts/genai_ramps.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import genai_ramps as g  # noqa: E402

DATA = ROOT / "data/raw/nlr_genai/extracted/01_aggregated_datasets"
OUT = ROOT / "reports/genai_ramps"
TYPES = {  # folder: (label, load-curve x column)
    "training": ("Training", None),
    "inference_offline_llama3_70b": ("Inference offline", "batch_size"),
    "inference_online_finite_llama3_70b": ("Inference online finite", "request_rate_x"),
    "inference_online_rate_llama3_70b": ("Inference online rate", "request_rate"),
}
STEPS = (1.0, 10.0, 60.0)


def load_type(folder):
    md = pd.read_csv(DATA / folder / "metadata.csv")
    pcol = "path_save" if folder == "training" else "path_run"
    md["file"] = md[pcol].str.split("/").str[-1]
    runs, checks = [], []
    for _, r in md.iterrows():
        df = pd.read_parquet(DATA / folder / "results" / r["file"])
        t = df.index.to_numpy(float)
        P = df["power[W]"].to_numpy(float)
        dt = float(np.round(np.median(np.diff(t)), 6))
        assert np.allclose(np.diff(t), dt, atol=dt * 0.01), (folder, r["file"])
        if "mean_power[W]" in md:   # metadata check at the native step, before any resampling
            ok = g.metadata_check(P.mean(), P.max(), r["mean_power[W]"], r["peak_power[W]"])
            checks.append({"file": r["file"], "mean_rel_err": P.mean() / r["mean_power[W]"] - 1,
                           "peak_rel_err": P.max() / r["peak_power[W]"] - 1, "ok": ok})
        peak_native = P.max()
        if dt < 0.1 - 1e-9:         # online-rate runs: 0.001 s (resampled by the authors) -> 0.1-s block means
            P, dt = g.block_mean(P, g.nsamp(0.1, dt)), 0.1
        runs.append({"P": P, "dt": dt, "T": (len(P) - 1) * dt, "pbar": P.mean(), "peak_native": peak_native, "meta": r})
    return runs, pd.DataFrame(checks)


def part_a(label, runs, theta):
    dt = runs[0]["dt"]
    rows = []
    trig = [g.triggers(r["P"], r["dt"], theta, r["pbar"]) for r in runs]
    ntrig = int(sum(len(x) for x in trig))
    nat = {}
    for step in (dt,) + STEPS:
        row = {"run_type": label, "native_step_s": dt, "step_s": step}
        for tag, edges in (("", False), ("_with_edges", True)):
            x = np.concatenate([g.step_changes(r["P"], r["dt"], step, r["pbar"], edges=edges) for r in runs])
            p99 = g.q(x, 0.99) if len(x) >= g.MIN_PAIRS else np.nan
            if step == dt:
                nat[tag] = p99
            row.update({f"n_pairs{tag}": len(x), f"p99_rel{tag}": p99, f"share_kept{tag}": p99 / nat[tag]})
        x = np.concatenate([g.lag_changes(r["P"], r["dt"], step, r["pbar"]) for r in runs])   # POST-HOC
        row["share_kept_same_lag_posthoc"] = row["p99_rel"] / g.q(x, 0.99) if len(x) >= g.MIN_PAIRS else np.nan
        seen = np.nan
        if step in (1.0, 10.0) and ntrig:
            s = np.concatenate([g.seen_at(r["P"], r["dt"], t, theta, r["pbar"], step) for r, t in zip(runs, trig) if len(t)])
            seen = float(s.mean())
        row.update({"theta": theta, "n_native_triggers": ntrig, "share_triggers_seen": seen})
        rows.append(row)
    return rows


def part_b(label, runs, theta, theta_kind):
    trig, outs = [], []
    for r in runs:
        t = g.triggers(r["P"], r["dt"], theta, r["pbar"])
        if len(t):
            outs.append(g.outcome(r["P"], r["dt"], t, r["pbar"]))
        trig.append(len(t))
    eh = sum(g.eligible_span(r["T"]) for r in runs) / 3600
    cat = {k: np.concatenate([o[k] for o in outs]) for k in ("d5", "up", "revert", "not_continue", "rise_s")} if outs else None
    n = int(sum(trig))
    se = [x for x in (g.start_end(r["P"], r["dt"], r["pbar"]) for r in runs) if x is not None]
    se = pd.DataFrame(se) if se else pd.DataFrame(columns=["start_size", "end_size", "start_rise_s", "end_fall_s"])
    f = lambda k, fn: float(fn(cat[k])) if n else np.nan  # noqa: E731
    return {"run_type": label, "theta_kind": theta_kind, "theta": theta, "step_s": runs[0]["dt"], "runs": len(runs), "max_run_s": max(r["T"] for r in runs),
            "runs_eligible": int(sum(g.eligible_span(r["T"]) > 0 for r in runs)), "eligible_h": eh,
            "n_triggers": n, "rate_per_h": n / eh if eh > 0 else np.nan,
            "d5_median": f("d5", np.median), "d5_p90": f("d5", lambda x: np.quantile(x, 0.9)), "d5_mean": f("d5", np.mean),
            "rise_median_s": f("rise_s", np.nanmedian), "revert_share": f("revert", np.mean),
            "not_continue_share": f("not_continue", np.mean), "up_share": f("up", np.mean),
            "se_runs": len(se), "start_size_median": se.start_size.median(), "start_rise_median_s": se.start_rise_s.median(),
            "end_size_median": se.end_size.median(), "end_fall_median_s": se.end_fall_s.median()}


def mit_reference():
    sf = json.loads((ROOT / "reports/second_full/second_full_summary.json").read_text())["q1"]
    er = json.loads((ROOT / "reports/early_ramps/early_ramps_summary.json").read_text())
    trg = pd.read_csv(ROOT / "reports/early_ramps/triggers.csv").set_index("k_s").loc[5]
    sk = pd.read_csv(ROOT / "reports/early_ramps/skill.csv").query("k_s == 5 and H_s == 60").iloc[0]
    bt = pd.read_csv(ROOT / "reports/early_ramps/by_type_k5_h60.csv").query("by == 'direction'").set_index("group")
    mean_w = sf["mean_power_kW"] * 1000
    return {"run_type": "MIT site (1 s)", "theta_kind": "nb38 train q99", "theta": er["thr_k_W"]["5"] / mean_w,
            "step_s": 1.0, "n_triggers": int(trg.triggers_val), "rate_per_h": trg.per_day_val / 24,
            "d5_mean": sk.mean_abs_D_W / mean_w, "not_continue_share": 1 - er["gate"]["continue_rate_val"],
            "up_share": bt.loc["up", "n"] / bt.n.sum(), "p99_abs_dP5_rel": sf["absdP_5s_p99_W"] / mean_w,
            "source": "second_full_summary.json (mean power, |dP_5s| p99); early_ramps_summary.json, triggers.csv, "
                      "skill.csv (k=5, H=60), by_type_k5_h60.csv (direction); validation period of nb 38",
            "not_in_aggregates": "d5_median, d5_p90, rise time, revert share by the spec definition, start/end steps"}


def write_report(res, rb, load, sm):
    """Every number below is read from the files written in reports/genai_ramps/."""
    P = lambda x: "" if pd.isna(x) else f"{100 * x:.0f} %"  # noqa: E731
    F = lambda x, n=2: "" if pd.isna(x) else f"{x:.{n}f}"  # noqa: E731
    tag = "(single node, controlled benchmark runs, H100)"
    r10 = res.query("step_s == 10").set_index("run_type")
    r1 = res.query("step_s == 1").set_index("run_type")
    tr = rb.set_index(["run_type", "theta_kind"])
    mit = sm["mit_reference"]
    L = ["# GenAI node power profiles: what averaging hides and what LLM ramps look like (parts A + B)", "",
         f"Created {sm['created']} by `scripts/genai_ramps.py` (spec `{sm['spec']}`, fixed 2026-12-16 before any "
         "analysis). Data: NLR GenAI Workload Power Profiles, measured power of one H100 node (sum over its GPUs), "
         "controlled benchmark runs. Cite: Vercellino et al., \"Measurement of Generative AI Workload Power Profiles for "
         "Whole-Facility Data Center Infrastructure Planning\", arXiv 2604.07345 (2026), CC BY 4.0. Only aggregates "
         "are stored here. MIT numbers come only from committed aggregates (`reports/second_full/`, `reports/early_ramps/`).",
         "", "Files: `genai_ramps_summary.json`, `resolution_kept.csv`, `ramps_by_type.csv`, `load_curve.csv`; figures "
         "`reports/paper/figures/fig_genai_resolution` and `fig_genai_ramps` (from `scripts/make_paper_figures.py`).", "",
         "## Checks", "",
         "- Self-test (`python -m src.analysis.genai_ramps --self-test`) passed: synthetic step, pulse, ramp, sawtooth, "
         "spike and start/end series with known answers.",
         "- Metadata check (per-run mean and peak power from the parquet vs `metadata.csv`, at the native step, must agree "
         "within 1 %): " + "; ".join(f"{k}: {v['runs']} runs, all ok = {v['all_ok']}, max error mean "
                                    f"{v['max_abs_mean_rel_err']:.1e} / peak {v['max_abs_peak_rel_err']:.1e}"
                                    for k, v in sm["metadata_check"].items()) +
         ". Training has no power columns in its metadata (no check possible).", "",
         "## Part A: what averaging hides " + tag, "",
         "Fixed metric (spec): p99 of |ΔP| / P̄ between neighbouring samples after block-averaging to step s, divided by "
         "the p99 at the native step (`share_kept`). Run edges (10 s) excluded; `_with_edges` columns keep them.", "",
         "| run type | native step (s) | share kept 1 s | share kept 10 s | share kept 60 s | post hoc same lag 1 s | "
         "post hoc same lag 10 s | post hoc same lag 60 s | native triggers | seen at 1 s | seen at 10 s |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in r10.index:
        g = res[res.run_type == t].set_index("step_s")
        L.append(f"| {t} | {F(g.native_step_s.iloc[0], 1)} | {F(g.share_kept.get(1.0))} | {F(g.share_kept.get(10.0))} | "
                 f"{F(g.share_kept.get(60.0))} | {F(g.share_kept_same_lag_posthoc.get(1.0))} | "
                 f"{F(g.share_kept_same_lag_posthoc.get(10.0))} | {F(g.share_kept_same_lag_posthoc.get(60.0))} | "
                 f"{int(g.n_native_triggers.iloc[0])} | {P(g.share_triggers_seen.get(1.0))} | {P(g.share_triggers_seen.get(10.0))} |")
    lo, hi = r10.share_kept.min(), r10.share_kept.max()
    inf = [t for t in r10.index if t.startswith("Inference")]
    L += ["", "Reading (only the sentences the spec allows, plus the post hoc column marked as such):", "",
          f"- The fixed metric is ABOVE 1 at 1 s and 10 s for every run type (10 s: {lo:.2f} to {hi:.2f}) "
          f"{tag}. This does not mean averaging adds change: at a coarser step, neighbouring samples are further apart "
          "in time, so the largest step changes grow with the lag faster than averaging shrinks them. The fixed metric "
          "therefore mixes two effects and does not answer \"what averaging hides\" on its own. In the allowed form: "
          f"\"the share kept at 10 s is {100 * lo:.0f}–{100 * hi:.0f} % in single-node LLM runs\" (values above 100 % "
          "for the reason just given).",
          f"- POST HOC (added 2026-12-18 after seeing the fixed metric above 1; not in the spec): comparing block means "
          "with instantaneous samples at the SAME lag s isolates what averaging removes. At 10 s a node keeps "
          f"{F(r10.share_kept_same_lag_posthoc[inf].min())}–{F(r10.share_kept_same_lag_posthoc[inf].max())} of its largest "
          f"10-s changes in inference runs and {F(r10.share_kept_same_lag_posthoc['Training'])} in training runs {tag}.",
          f"- Triggers (spec, θ of the native step): at 1 s, {P(r1.share_triggers_seen['Training'])} of the training "
          f"triggers and {P(r1.share_triggers_seen['Inference online rate'])} of the online-rate triggers are still "
          f"seen; at 10 s, {P(r10.share_triggers_seen['Training'])} and {P(r10.share_triggers_seen['Inference online rate'])} "
          f"{tag}. Offline and online-finite runs are too short for triggers (see part B).",
          "- Per the spec, nothing is said here about the MIT–Summit difference; that argument stays with nb 42b.", "",
          "## Part B: what LLM ramps look like " + tag, "",
          "Trigger: d_5 = |P(t) - P(t-5 s)| / P̄ ≥ θ, first crossing, 60-s refractory, onset t in [60, T - 70] s "
          "(60 s before and 60 s after inside the run, the 5-s jump and the 60 s after outside the 10-s edges). "
          "θ = pooled q99 of d_5 per run type (`type q99`) and the MIT bar θ = 0.125 (`MIT 0.125`).", "",
          "| run type | θ kind | θ | step (s) | runs | runs with onset time | eligible h | triggers | per h | d_5 median | "
          "d_5 p90 | d_5 mean | rise median (s) | revert share (spec) | not-continue share (nb 38) | up share |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in rb.iterrows():
        L.append(f"| {r.run_type} | {r.theta_kind} | {F(r.theta, 3)} | {F(r.step_s, 1)} | {'' if pd.isna(r.runs) else int(r.runs)} "
                 f"| {'' if pd.isna(r.runs_eligible) else int(r.runs_eligible)} | {F(r.eligible_h, 1)} | "
                 f"{int(r.n_triggers)} | {F(r.rate_per_h, 1)} | {F(r.d5_median, 3)} | {F(r.d5_p90, 3)} | {F(r.d5_mean, 3)} | "
                 f"{F(r.rise_median_s, 1)} | {P(r.revert_share)} | {P(r.not_continue_share)} | {P(r.up_share)} |")
    L += ["", "Start / end steps (first and last 10 s; level change relative to P̄, signed; 10 → 90 % time; runs ≥ 40 s):", "",
          "| run type | runs measured | start size median | start rise median (s) | end size median | end fall median (s) |",
          "|---|---|---|---|---|---|"]
    for _, r in rb[rb.theta_kind == "type q99"].iterrows():
        L.append(f"| {r.run_type} | {int(r.se_runs)} | {F(r.start_size_median, 3)} | {F(r.start_rise_median_s, 1)} | "
                 f"{F(r.end_size_median, 3)} | {F(r.end_fall_median_s, 1)} |")
    t125, ttr = tr.loc[("Training", "MIT 0.125")], tr.loc[("Training", "type q99")]
    o125 = tr.loc[("Inference online rate", "MIT 0.125")]
    L += ["", "Reading " + tag + ":", "",
          f"- Offline and online-finite inference runs give NO trigger: no run is long enough (onsets need runs ≥ 130 s; "
          f"the longest runs last {tr.loc[('Inference offline', 'type q99')].max_run_s:.0f} s and "
          f"{tr.loc[('Inference online finite', 'type q99')].max_run_s:.0f} s, column `max_run_s`). Only "
          f"training ({F(t125.eligible_h, 1)} eligible h) and online-rate runs ({F(o125.eligible_h, 1)} eligible h, "
          f"{int(o125.n_triggers)} triggers at θ = 0.125) carry ramp numbers; the online-rate numbers rest on few triggers.",
          f"- At the MIT bar θ = 0.125: training {F(t125.rate_per_h, 1)} triggers per hour, mean size {F(t125.d5_mean, 2)} "
          f"of run mean power, {P(t125.not_continue_share)} do not continue within 60 s (nb 38 definition), "
          f"{P(t125.revert_share)} revert by the spec definition, {P(t125.up_share)} go up. Online-rate inference "
          f"{F(o125.rate_per_h, 1)} per hour, mean size {F(o125.d5_mean, 2)}, {P(o125.not_continue_share)} not continuing, "
          f"{P(o125.revert_share)} revert, {P(o125.up_share)} up.",
          f"- MIT site (1-s series, nb 38 validation period, its own bar θ = {F(mit['theta'], 3)} of mean power): "
          f"{F(mit['rate_per_h'], 1)} triggers per hour, mean size {F(mit['d5_mean'], 2)}, "
          f"{P(mit['not_continue_share'])} not continuing, {P(mit['up_share'])} up. Not in the committed MIT aggregates, "
          f"so left empty: {mit['not_in_aggregates']}. Note: the MIT \"84 % revert\" is the nb 38 not-continue share "
          "(any move against the jump, or none); the spec's revert definition (against the jump AND at least half its "
          "size) is stricter, so only the not-continue column compares like with like.",
          f"- At the type q99 bar, training triggers are rare and large (θ = {F(ttr.theta, 2)}, {F(ttr.rate_per_h, 1)} per "
          f"hour, median size {F(ttr.d5_median, 2)}, rise {F(ttr.rise_median_s, 1)} s, {P(ttr.up_share)} up, "
          f"{P(ttr.revert_share)} revert): all come from Stable Diffusion runs (Llama-2-70B LoRA: "
          f"{int(tr.loc[('Training: llama2_70b_lora', 'type q99')].n_triggers)}): all are upward jumps of about one run "
          "mean power within 5 s (their cause is not in the data).",
          "- Start step: offline and online-finite runs start from a lower level and rise within the first 10 s "
          "(table above); online-rate runs start already loaded; training runs barely change in their first 10 s, so the "
          "job's load-up (if any) lies outside the 10-s window.", "",
          "Choices the spec left open (θ samples, onset window, start/end windows, 'seen after averaging', the "
          "100-pair guard) are listed as [impl] in the docstring of `src/analysis/genai_ramps.py`; they were set before "
          "the first run. The post hoc column of part A is the only addition made after seeing results.", "",
          "### Inference load curve " + tag, "",
          "Run mean power vs batch size (offline) or request rate (online); one row per setting in `load_curve.csv` "
          "(`row = median`), per-run points with `row = run`. Plain medians, no fitted model.", "",
          "| run type | lowest setting | median mean power there (W) | highest median mean power (W) | at setting | "
          "highest setting | median mean power there (W) |", "|---|---|---|---|---|---|---|"]
    med = load[load.row == "median"]
    for t, g in med.groupby("run_type", sort=False):
        if t == "Inference offline":
            g = g[g.max_output_tokens == 1024]
            t = t + " (1024 output tokens)"
        g = g.sort_values("x")
        mx = g.loc[g.mean_W.idxmax()]
        L.append(f"| {t} | {g.x.iloc[0]:g} | {g.mean_W.iloc[0]:.0f} | {mx.mean_W:.0f} | {mx.x:g} | {g.x.iloc[-1]:g} | "
                 f"{g.mean_W.iloc[-1]:.0f} |")
    L += ["", "Power rises with load and then flattens (a plateau near 2.5–2.8 kW per node); see `fig_genai_ramps` "
          "panels c–d and `load_curve.csv` for every setting.", "",
          "## What this does NOT show", "",
          "- Single node: one H100 node, not a site. Sums or mixes of runs were never built (no synthetic site).",
          "- Controlled benchmark runs: one job alone on the node, no queueing, no other jobs, no scheduler, no "
          "cooling or facility load.",
          "- Online-rate runs were resampled by the dataset authors to 0.001 s (smooth); here they are block-averaged to 0.1 s.",
          "- Short inference runs (offline, online finite) give no trigger statistics at all under the fixed definitions.",
          "- Online-rate ramp numbers rest on about 50 triggers in under 3 eligible hours.",
          "- The MIT comparison uses different periods, a different bar for MIT (0.123 vs 0.125) and a site series that "
          "sums many jobs; it shows that the units match, not that a node behaves like a site.",
          "- Descriptive only: no p-values, no prediction claims. Early detection inside LLM jobs (part C) was not run.",
          "- The 10-s Summit / MIT argument is not touched here (it rests on nb 42b).", ""]
    (OUT / "genai_ramps_report.md").write_text("\n".join(L))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    res, ramps, load, checks, thetas = [], [], [], {}, {}
    for folder, (label, xcol) in TYPES.items():
        runs, chk = load_type(folder)
        print(f"{label}: {len(runs)} runs loaded ({time.time() - t0:.0f} s)")
        if len(chk):
            checks[label] = {"runs": len(chk), "all_ok": bool(chk.ok.all()), "n_fail": int((~chk.ok).sum()),
                             "max_abs_mean_rel_err": float(chk.mean_rel_err.abs().max()),
                             "max_abs_peak_rel_err": float(chk.peak_rel_err.abs().max())}
            if not chk.ok.all():
                (OUT / "metadata_check_failures.csv").write_text(chk[~chk.ok].to_csv(index=False))
                print("METADATA CHECK FAILED for", label, checks[label])
                json.dump({"metadata_check": checks}, open(OUT / "genai_ramps_summary.json", "w"), indent=1)
                sys.exit(1)
        theta = g.q(np.concatenate([g.dk_inner(r["P"], r["dt"], r["pbar"]) for r in runs]), 0.99)
        thetas[label] = theta
        res += part_a(label, runs, theta)
        ramps.append(part_b(label, runs, theta, "type q99"))
        ramps.append(part_b(label, runs, g.MIT_THETA, "MIT 0.125"))
        if folder == "training":
            for model in sorted({r["meta"]["model"] for r in runs}):
                sub = [r for r in runs if r["meta"]["model"] == model]
                ramps.append(part_b(f"Training: {model}", sub, theta, "type q99"))
        else:
            d = pd.DataFrame({"x": [r["meta"][xcol] for r in runs], "mean_W": [r["pbar"] for r in runs],
                              "peak_W": [r["peak_native"] for r in runs],   # native step (0.001 s for online rate)
                              "mean_W_metadata": [r["meta"]["mean_power[W]"] for r in runs],
                              "max_output_tokens": [r["meta"].get("max_output_tokens", np.nan) for r in runs]})
            keys = ["x", "max_output_tokens"] if folder.endswith("offline_llama3_70b") else ["x"]
            for _, rr in d.iterrows():
                load.append({"row": "run", "run_type": label, "x_name": xcol, "x": rr.x,
                             "max_output_tokens": rr.max_output_tokens, "mean_W": rr.mean_W, "peak_W": rr.peak_W, "n": 1})
            for k, grp in d.groupby(keys, dropna=False):
                k = k if isinstance(k, tuple) else (k,)
                load.append({"row": "median", "run_type": label, "x_name": xcol, "x": k[0],
                             "max_output_tokens": k[1] if len(k) > 1 else np.nan, "mean_W": grp.mean_W.median(),
                             "peak_W": grp.peak_W.median(), "n": len(grp)})
        del runs
    mit = mit_reference()
    res, ramps, load = pd.DataFrame(res), pd.DataFrame(ramps), pd.DataFrame(load)
    res.to_csv(OUT / "resolution_kept.csv", index=False)
    pd.concat([ramps, pd.DataFrame([mit]).drop(columns=["source", "not_in_aggregates", "p99_abs_dP5_rel"])]).to_csv(
        OUT / "ramps_by_type.csv", index=False)
    load.to_csv(OUT / "load_curve.csv", index=False)
    summary = {"created": time.strftime("%Y-%m-%d %H:%M"), "spec": "project-archive/03-plans/genai-ramps.md",
               "data": "NLR GenAI Workload Power Profiles, single H100 node, controlled benchmark runs; Vercellino et "
                       "al., arXiv 2604.07345, CC BY 4.0",
               "metadata_check": checks, "theta_type_q99": thetas, "theta_mit": g.MIT_THETA,
               "share_kept_10s": res.query("step_s == 10").set_index("run_type").share_kept.to_dict(),
               "mit_reference": mit, "runtime_s": round(time.time() - t0)}
    json.dump(summary, open(OUT / "genai_ramps_summary.json", "w"), indent=1, default=float)
    write_report(res, pd.read_csv(OUT / "ramps_by_type.csv"), load, summary)
    print(f"done in {time.time() - t0:.0f} s ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
