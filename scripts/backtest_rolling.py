"""Rolling-origin BACKTEST over the train + validation months (supervisor point 5: "a wider period").

The September test month (from 2021-08-30 08:24 local, i_va) is NOT used: every origin t here has t + h < i_va.

Design (provisional, chosen by the assistant):
  folds        expanding window, one fold per calendar month M (New York wall clock) in 2021-05 .. 2021-08;
               the August fold ends at the test start (2021-08-30 08:24)
  train        all usable origins (ok_h{h}) with t + h < first minute of M  (same pair rule as the frozen split:
               no target minute of a training pair lies inside the evaluation month)
  evaluate     usable origins with t >= first minute of M and t + h < first minute of M+1 (or < i_va)
  models       lightgbm_cov (LightGBM + scheduler features, kind gbm_cov), lightgbm (kind gbm), persistence;
               LightGBM uses the FROZEN tuned parameters and boosting rounds (reports/classical/classical_summary.json,
               chosen on the validation split in notebook 08) and the frozen target P(t+h) - P(t)
               (src/evaluation/frozen.py: predict_lightgbm); refit per fold, seeds as given by --seeds
  metrics      as scripts/meeting_stats.py: MAE, RMSE, MAPE, R2, MAE on ramp / normal minutes (labels ramp_h{h},
               train p95 thresholds), relative MAE difference with a day-block bootstrap 95 % interval
               (block_boot_rel) and Diebold-Mariano p (dm_from_loss, HAC 60 lags), imported from meeting_stats;
               losses of multi-seed models are averaged over seeds per minute; plus a pooled row over all folds
               (bootstrap over the days of all folds)

Outputs: reports/backtest_rolling/backtest_by_fold.csv, backtest_summary.json, backtest_report.md

Run: /opt/miniconda3/envs/dcpower/bin/python scripts/backtest_rolling.py [--self-test] [--seeds 0,1,2]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from meeting_stats import block_boot_rel, dm_from_loss  # noqa: E402
from models import tabular_features as TF  # noqa: E402
from src.evaluation.frozen import _lgb_params  # noqa: E402

OUT = ROOT / "reports" / "backtest_rolling"
HS = (1, 5, 15)
MONTHS = ("2021-05", "2021-06", "2021-07", "2021-08")
OURS, NOSCHED, PERS = "lightgbm_cov", "lightgbm", "persistence"
ARM = {OURS: "gbm_cov", NOSCHED: "gbm"}
MIN_TRAIN = 30 * 1440 // 2       # skip a fold with fewer than ~15 days of usable training origins
MIN_EVAL_DAYS = 7
SEPT_MAE = {1: (0.213, 0.225, 0.241), 5: (0.364, 0.382, 0.400), 15: (0.584, 0.601, 0.622)}   # September test (ours, no sched, pers)
NEEDED = (["minute_epoch", "minute_local", "P_kW", "valid", "mod5", "hour_sin", "hour_cos", "L24_kW", "gpus_alloc",
           "n_gpu_equiv"] + [f"d{k}_{c}" for c in TF.COVARIATES for k in (1, 5)]
          + [f"{p}_h{h}" for h in HS for p in ("ok", "ramp")])


# ------------------------------------------------------------------ folds
def make_folds(month_str, ok, h, i_va, months=MONTHS):
    """[(month, train_idx, eval_idx, start, end)] with train t + h < start and eval start <= t, t + h < end <= i_va."""
    folds = []
    pos = np.arange(len(ok))
    for m in months:
        hit = np.flatnonzero(month_str == m)
        if len(hit) == 0:
            continue
        start = int(hit[0])
        end = min(int(hit[-1]) + 1, i_va)
        tr = pos[ok & (pos + h < start)]
        ev = pos[ok & (pos >= start) & (pos + h < end)]
        folds.append((m, tr, ev, start, end))
    return folds


# ------------------------------------------------------------------ models
def fit_predict(A, tr, ev, h, model, tune, seeds):
    """{seed: forecasts on ev} for a LightGBM arm, frozen parameters and rounds."""
    import lightgbm as lgb
    P = A["P"]
    Xtr, names = TF.features(A, tr, ARM[model])
    dtr = lgb.Dataset(Xtr, P[tr + h] - P[tr], feature_name=names, params={"feature_pre_filter": False},
                      free_raw_data=True)
    X, _ = TF.features(A, ev, ARM[model])
    out = {}
    for s in seeds:
        b = lgb.train(_lgb_params(tune["params"], s), dtr, num_boost_round=max(int(tune["rounds"]), 1))
        out[s] = P[ev] + b.predict(X)
    del Xtr, dtr, X
    return out


# ------------------------------------------------------------------ metrics
def acc_row(y, ae, se, ramp):
    normal = ramp == 0
    rmask = ramp == 1
    return {"n": len(ae), "MAE": ae.mean(), "RMSE": math.sqrt(se.mean()), "MAPE_pct": 100 * np.mean(ae / np.abs(y)),
            "R2": 1 - se.sum() / np.sum((y - y.mean()) ** 2), "n_ramp": int(rmask.sum()),
            "MAE_normal": ae[normal].mean(), "MAE_ramp": ae[rmask].mean() if rmask.any() else float("nan")}


def compare(la, lb, day, ramp, n_boot):
    out = {}
    for name, mk in (("", np.ones(len(la), bool)), ("_ramp", ramp == 1)):
        if mk.sum() < 10:
            continue
        est, lo, hi, _ = block_boot_rel(la[mk], lb[mk], day[mk], n_boot=n_boot)
        _, p = dm_from_loss((la - lb)[mk])
        out.update({f"rel{name}": est, f"lo{name}": lo, f"hi{name}": hi, f"DM_p{name}": p})
    return out


def score_block(rec, label, n_boot):
    """rec: dict with y, day, ramp and per-model loss arrays (ae_<m>, se_<m>). Returns rows (one per model)."""
    rows = []
    for m in (OURS, NOSCHED, PERS):
        r = {"fold": label, "model": m, **acc_row(rec["y"], rec[f"ae_{m}"], rec[f"se_{m}"], rec["ramp"])}
        r["days"] = int(len(np.unique(rec["day"])))
        refs = {OURS: (NOSCHED, PERS), NOSCHED: (PERS,), PERS: ()}[m]
        for ref in refs:
            c = compare(rec[f"ae_{m}"], rec[f"ae_{ref}"], rec["day"], rec["ramp"], n_boot)
            r.update({f"{k}_vs_{ref}": v for k, v in c.items()})
        rows.append(r)
    return rows


# ------------------------------------------------------------------ run
def run(md, tuned, i_va, seeds, n_boot, log=print, months=MONTHS):
    A = TF.arrays(md)
    P = A["P"]
    month_str = md["minute_local"].dt.strftime("%Y-%m").to_numpy()
    EP = md["minute_epoch"].to_numpy()
    rows, skipped, fold_info = [], [], []
    for h in HS:
        ok = md[f"ok_h{h}"].to_numpy().astype(bool)
        rampall = md[f"ramp_h{h}"].fill_null(-1).to_numpy()
        pooled = []
        for m, tr, ev, start, end in make_folds(month_str, ok, h, i_va, months):
            assert len(tr) == 0 or tr.max() + h < start, "leak: training target inside eval month"
            assert ev.max() + h < i_va, "test split touched"
            ev_days = (EP[ev] + 60 * h) // 86400
            if len(tr) < MIN_TRAIN or len(np.unique(ev_days)) < MIN_EVAL_DAYS:
                skipped.append({"h": h, "fold": m, "n_train": int(len(tr)), "eval_days": int(len(np.unique(ev_days))),
                                "reason": "too little training data or too few evaluation days"})
                log(f"  skip h={h} {m}: n_train={len(tr)}")
                continue
            t0 = time.time()
            y = P[ev + h]
            rec = {"y": y, "day": ev_days, "ramp": rampall[ev]}
            for mod in (OURS, NOSCHED):
                fc = fit_predict(A, tr, ev, h, mod, tuned[f"{h}|{ARM[mod]}"], seeds)
                ae = np.mean([np.abs(v - y) for v in fc.values()], axis=0)
                sq = np.mean([(v - y) ** 2 for v in fc.values()], axis=0)
                rec[f"ae_{mod}"], rec[f"se_{mod}"] = ae, sq
            rec[f"ae_{PERS}"], rec[f"se_{PERS}"] = np.abs(P[ev] - y), (P[ev] - y) ** 2
            for r in score_block(rec, m, n_boot):
                r.update({"h": h, "seeds": len(seeds) if r["model"] != PERS else 1, "n_train": int(len(tr)),
                          "train_end_excl": str(md["minute_local"][start]), "eval_start": str(md["minute_local"][start]),
                          "eval_end_excl": str(md["minute_local"][end]) if end < len(md) else "end"})
                rows.append(r)
            pooled.append(rec)
            fold_info.append({"h": h, "fold": m, "n_train": int(len(tr)), "n_eval": int(len(ev)),
                              "train_first": str(md["minute_local"][int(tr.min())]),
                              "eval_start": str(md["minute_local"][start]),
                              "eval_end_excl": str(md["minute_local"][end]), "seconds": round(time.time() - t0, 1)})
            log(f"  h={h:>2} {m}: train {len(tr):,} eval {len(ev):,}  {time.time() - t0:.0f} s")
        if pooled:
            cat = {k: np.concatenate([p[k] for p in pooled]) for k in pooled[0]}
            for r in score_block(cat, "pooled", n_boot):
                r.update({"h": h, "seeds": len(seeds) if r["model"] != PERS else 1})
                rows.append(r)
    return pd.DataFrame(rows), skipped, fold_info


# ------------------------------------------------------------------ report
def fmt_ci(r, ref, suf=""):
    k = f"rel{suf}_vs_{ref}"
    if k not in r or pd.isna(r[k]):
        return "n/a"
    return f"{100 * r[k]:+.1f} % [{100 * r[f'lo{suf}_vs_{ref}']:+.1f}, {100 * r[f'hi{suf}_vs_{ref}']:+.1f}]"


def write_report(df, skipped, fold_info, seeds, runtime, n_boot):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["h", "fold", "model", "seeds", "n_train", "n", "days", "n_ramp", "MAE", "RMSE", "MAPE_pct", "R2",
            "MAE_normal", "MAE_ramp"]
    rest = [c for c in df.columns if c not in cols and c not in ("train_end_excl",)]
    df[cols + rest].to_csv(OUT / "backtest_by_fold.csv", index=False)

    ours = df[df.model == OURS].set_index(["h", "fold"])
    nos = df[df.model == NOSCHED].set_index(["h", "fold"])
    per = df[df.model == PERS].set_index(["h", "fold"])
    L = ["# Rolling-origin BACKTEST (train + validation months, NOT the test month)", "",
         "Supervisor point 5 (\"results for another month or a wider period\"). Every number here comes from months",
         "BEFORE the September test month (test split from 2021-08-30 08:24 local is not touched: every origin has",
         "t + h < test start). Generated by `scripts/backtest_rolling.py`.", "",
         "## Design (provisional)", "",
         "- Expanding window, one fold per calendar month (New York wall clock): May, June, July, August 2021",
         "  (August ends at the test start, 2021-08-30 08:24). Data starts 2021-03-04, so the May fold trains on",
         "  about 8 weeks (March + April).",
         "- Train on every usable origin (`ok_h{h}`) whose target minute t + h lies before the first minute of the",
         "  month (the same pair rule as the frozen train/val/test split); evaluate on usable origins of the month.",
         "  Maintenance windows, outages and the DST gap are already excluded by `ok_h{h}`, so no fold was dropped for",
         "  a data problem (each month has one maintenance day, removed by the validity rules).",
         "- Models: `lightgbm_cov` (ours: LightGBM + Slurm scheduler features), `lightgbm` (same model, power +",
         "  calendar only), `persistence`. LightGBM uses the frozen tuned parameters and boosting rounds of notebook 08",
         "  (`reports/classical/classical_summary.json`) and the frozen target P(t+h) - P(t) (as",
         "  `src/evaluation/frozen.py`), refit on each fold's training data.",
         f"- Seeds: {len(seeds)} ({', '.join(map(str, seeds))}); per-minute losses averaged over seeds (as meeting_stats).",
         "- Metrics as `scripts/meeting_stats.py`: MAE, RMSE, MAPE, R2, MAE on ramp / normal minutes (labels",
         "  `ramp_h{h}`, train p95 thresholds). Relative MAE difference = MAE(model) / MAE(reference) - 1 with a",
         f"  day-block bootstrap 95 % interval ({n_boot} draws) and a Diebold-Mariano p-value (HAC, 60 lags).",
         "  Pooled rows: all folds of a horizon together, bootstrap over all their days.", "",
         "## MAE per month (kW) and scheduler gain", "",
         "Scheduler gain = MAE(ours) / MAE(ours without scheduler) - 1 (negative = the scheduler features help).", ""]
    for h in HS:
        L += [f"### h = {h} min", "",
              "| Fold | Eval minutes | Train minutes | Ours (sched.) | Without sched. | Persistence | Scheduler gain [95 % CI] | DM p | Ours vs persistence [95 % CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
        folds = [f for f in list(dict.fromkeys(df[df.h == h].fold))]
        for f in folds:
            o, n_, p = ours.loc[(h, f)], nos.loc[(h, f)], per.loc[(h, f)]
            ntr = "all folds" if f == "pooled" else f"{int(o.n_train):,}"
            L.append(f"| {f} | {int(o.n):,} | {ntr} | {o.MAE:.3f} | {n_.MAE:.3f} | {p.MAE:.3f} | "
                     f"{fmt_ci(o, NOSCHED)} | {o.DM_p_vs_lightgbm:.2g} | {fmt_ci(o, PERS)} |")
        s = SEPT_MAE[h]
        L += [f"| *Sept. TEST (reference, frozen)* | | | *{s[0]:.3f}* | *{s[1]:.3f}* | *{s[2]:.3f}* | "
              f"*{100 * (s[0] / s[1] - 1):+.1f} %* | | *{100 * (s[0] / s[2] - 1):+.1f} %* |", ""]

    L += ["## Ramp vs normal minutes (MAE kW)", "",
          "| h | Fold | Ramp minutes | Ours ramp | No sched. ramp | Pers. ramp | Ours normal | No sched. normal | Scheduler gain on ramp minutes [95 % CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for h in HS:
        for f in list(dict.fromkeys(df[df.h == h].fold)):
            o, n_, p = ours.loc[(h, f)], nos.loc[(h, f)], per.loc[(h, f)]
            L.append(f"| {h} | {f} | {int(o.n_ramp):,} | {o.MAE_ramp:.3f} | {n_.MAE_ramp:.3f} | {p.MAE_ramp:.3f} | "
                     f"{o.MAE_normal:.3f} | {n_.MAE_normal:.3f} | {fmt_ci(o, NOSCHED, '_ramp')} |")
    L.append("")

    # does the scheduler interval exclude 0 every month?
    summ = {}
    L += ["## Does the scheduler gain hold every month?", ""]
    for h in HS:
        sub = ours.loc[h]
        months = sub.drop(index="pooled", errors="ignore")
        excl = months.hi_vs_lightgbm < 0
        better = months.rel_vs_lightgbm < 0
        beats_p = months.hi_vs_persistence < 0
        summ[h] = {"months": len(months), "gain_negative": int(better.sum()), "ci_excludes_0": int(excl.sum()),
                   "ours_beats_persistence_ci": int(beats_p.sum())}
        L.append(f"- h = {h}: scheduler gain negative in {int(better.sum())} / {len(months)} months, 95 % interval "
                 f"entirely below 0 in {int(excl.sum())} / {len(months)}; ours better than persistence (interval below 0) "
                 f"in {int(beats_p.sum())} / {len(months)}. Pooled gain {fmt_ci(sub.loc['pooled'], NOSCHED)}.")
    L.append("")
    if skipped:
        L += ["## Skipped folds", ""] + [f"- h = {s['h']}, {s['fold']}: {s['reason']} (train {s['n_train']})" for s in skipped] + [""]
    L += ["## Caveats", "",
          "- BACKTEST on train + validation months, not a test result. The headline test numbers stay the frozen",
          "  September results (`reports/week6/benchmark_test_all.csv`, `reports/meeting_2026_12/`).",
          "- The LightGBM hyper-parameters and boosting rounds were tuned on the validation split (2021-07-29 16:48 ..",
          "  2021-08-30 08:24). The August fold and the last days of the July fold therefore overlap the period used",
          "  for tuning (mildly optimistic for both LightGBM arms; persistence is not affected). The May and June",
          "  folds are free of that overlap. The parameters were NOT re-tuned per fold (frozen protocol).",
          "- The ramp thresholds (train p95) come from the whole frozen train split (to 2021-07-29), so for the May",
          "  and June folds they include data after the fold; they only define which minutes count as ramp minutes",
          "  in the scoring, they are not model inputs.",
          "- Early folds train on less data (May: ~8 weeks) than the frozen model (~5 months); their errors are",
          "  expected to be a bit higher for that reason alone.",
          "- The competitor neural models (TCN, LSTM, GRU, DLinear, NLinear, PatchTST, papers [1]-[3]) were not",
          "  retrained per fold (too heavy for this Mac); their results exist only for the September test month.",
          "- Diebold-Mariano treats the minutes of a fold as one sequence although gaps exist (as in meeting_stats).",
          "- Where the DM p-value is small but the day-block bootstrap interval includes 0, DM (60 minute lags) does",
          "  not capture day-to-day variation of the gain; the bootstrap interval is the safer reading.",
          "- Check: refitting with this code on the frozen train split reproduces the stored validation forecasts of",
          "  notebook 08 exactly (h = 15, seed 0, both arms, max difference 0.0 kW; run by hand on 2026-12-17).",
          "- Sept. TEST reference gains are computed from MAE values rounded to 3 decimals.", "",
          f"Runtime: {runtime / 60:.1f} min on the Mac (M1, 8 GB).", ""]
    (OUT / "backtest_report.md").write_text("\n".join(L))
    summary = {"label": "BACKTEST (train + validation months; September test month not used)",
               "design": {"folds": list(MONTHS), "window": "expanding", "seeds": list(seeds), "n_boot": n_boot,
                          "params": "frozen notebook-08 tuned parameters and rounds", "dm_lags": 60},
               "fold_info": fold_info, "skipped": skipped, "scheduler_gain_months": summ,
               "runtime_s": round(runtime, 1), "rows": df.to_dict("records")}
    (OUT / "backtest_summary.json").write_text(json.dumps(summary, indent=1, default=float))


# ------------------------------------------------------------------ self-test
def fake_md(n_days=150, seed=0):
    rng = np.random.default_rng(seed)
    n = n_days * 1440
    t = pd.date_range("2021-03-04", periods=n, freq="min")
    jobs = np.cumsum(rng.normal(0, 1, n)) * 0.02 + 20
    gpus = np.round(200 + 50 * np.sin(np.arange(n) / 3000) + rng.normal(0, 2, n))
    P = 0.1 * gpus + rng.normal(0, 0.3, n)
    P[1:] += 0.5 * (gpus[1:] - gpus[:-1])            # scheduler change helps predict the next power
    d = {"minute_epoch": 1614816000 + 60 * np.arange(n, dtype=np.int64), "minute_local": t, "P_kW": P, "valid": np.ones(n, bool),
         "mod5": (np.arange(n) % 5), "hour_sin": np.sin(2 * np.pi * t.hour / 24), "hour_cos": np.cos(2 * np.pi * t.hour / 24),
         "L24_kW": pd.Series(P).rolling(1440, min_periods=720).mean().to_numpy(), "gpus_alloc": gpus,
         "n_gpu_equiv": gpus - 1}
    for c in TF.COVARIATES:
        v = gpus if c == "gpus_alloc" else jobs + rng.normal(0, 0.1, n)
        for k in (1, 5):
            d[f"d{k}_{c}"] = np.r_[np.full(k, np.nan), v[k:] - v[:-k]]
    for h in HS:
        ok = np.zeros(n, bool)
        ok[60:n - h] = True
        d[f"ok_h{h}"] = ok
        rel = np.abs(np.r_[P[h:] - P[:-h], np.zeros(h)]) / d["L24_kW"]
        d[f"ramp_h{h}"] = np.where(np.isfinite(rel), (rel > np.nanquantile(rel, 0.95)).astype(float), np.nan)
    return pl.from_pandas(pd.DataFrame(d))


def self_test():
    md = fake_md()
    i_va = int(np.flatnonzero(md["minute_local"].dt.strftime("%Y-%m-%d").to_numpy() == "2021-07-20")[0])
    month_str = md["minute_local"].dt.strftime("%Y-%m").to_numpy()
    ok = md["ok_h5"].to_numpy()
    fo = make_folds(month_str, ok, 5, i_va, ("2021-03", "2021-05", "2021-07"))
    for m, tr, ev, s, e in fo:
        assert len(tr) == 0 or tr.max() + 5 < s
        assert ev.min() >= s and ev.max() + 5 < e <= i_va
    assert fo[-1][4] == i_va                                   # last fold cut at the "test" start
    tuned = {f"{h}|{a}": {"params": {"objective": "regression_l1", "learning_rate": 0.1, "num_leaves": 15,
                                     "min_data_in_leaf": 50, "feature_fraction": 0.9, "bagging_fraction": 0.9},
                          "rounds": 40} for h in HS for a in ("gbm", "gbm_cov")}
    df, skipped, _ = run(md, tuned, i_va, seeds=(0, 1), n_boot=200, log=lambda *a: None,
                         months=("2021-03", "2021-05", "2021-06", "2021-07"))
    assert any(s["fold"] == "2021-03" for s in skipped), "March fold (no training data) must be skipped"
    assert set(df.fold) == {"2021-05", "2021-06", "2021-07", "pooled"}, set(df.fold)
    o = df[(df.model == OURS) & (df.fold == "pooled") & (df.h == 1)].iloc[0]
    assert o.rel_vs_lightgbm < 0 and o.hi_vs_lightgbm < 0, "synthetic scheduler signal not found"
    p = df[(df.model == PERS) & (df.fold == "2021-05") & (df.h == 5)].iloc[0]
    hit = np.flatnonzero(month_str == "2021-05")
    t = np.arange(hit[0], hit[-1] + 1)
    t = t[t + 5 <= hit[-1]]
    Pv = md["P_kW"].to_numpy()
    assert abs(p.MAE - np.abs(Pv[t + 5] - Pv[t]).mean()) < 1e-12, "persistence MAE mismatch"
    pooled_n = df[(df.model == PERS) & (df.fold == "pooled") & (df.h == 5)].n.iloc[0]
    assert pooled_n == df[(df.model == PERS) & (df.fold != "pooled") & (df.h == 5)].n.sum()
    print("backtest self-test passed")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    self_test()
    if a.self_test:
        return
    seeds = tuple(int(s) for s in a.seeds.split(","))
    t0 = time.time()
    meta = json.loads((ROOT / "data/processed/model_dataset_meta.json").read_text())
    md = pl.read_parquet(ROOT / "data/processed/model_dataset.parquet", columns=NEEDED)
    i_va = int(meta["split"]["i_va"])
    assert str(md["minute_local"][i_va])[:16] == meta["split"]["test_start"], "test start mismatch"
    md = md.head(i_va + 1)                                     # drop the test month from memory entirely
    tuned = json.loads((ROOT / "reports/classical/classical_summary.json").read_text())["lightgbm"]
    df, skipped, fold_info = run(md, tuned, i_va, seeds, a.n_boot)
    write_report(df, skipped, fold_info, seeds, time.time() - t0, a.n_boot)
    show = df[["h", "fold", "model", "n", "MAE", "MAE_ramp", "rel_vs_lightgbm", "lo_vs_lightgbm", "hi_vs_lightgbm",
               "DM_p_vs_lightgbm"]]
    print(show.round(4).to_string())
    print(f"runtime {(time.time() - t0) / 60:.1f} min; written to {OUT}")


if __name__ == "__main__":
    main()
