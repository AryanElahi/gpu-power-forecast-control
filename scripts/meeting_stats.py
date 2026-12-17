"""Answers to the supervisor's points 1-4 (email of 2026-12, see project-archive/05-meeting-2026-12-wed/).

Uses only predictions already saved for the MIT September test month (no test data is opened again):
  reports/week4/test_predictions.parquet          our models + the competitor architectures run in week 4
  reports/competitor_repro/preds_sept/*.parquet   Yao et al. models run with their code (session 6)
  data/processed/model_dataset.parquet            ramp labels (ramp_h{h}) and L24, as in week 4
All models are scored on the same origin minutes per horizon (as the supervisor chart).

  1. same input information: our LightGBM with vs without scheduler features, against the power-only competitors
  2. delay: lag (minutes) at which the truth best matches each forecast, on all minutes and on ramp minutes;
     share of the real ramp change the forecast predicted
  3. errors on ramp vs normal minutes (labels of the modelling dataset, train p95 thresholds)
  4. significance: Diebold-Mariano (HAC, 60 lags) and a day-block bootstrap of the relative MAE difference,
     ours vs every other model; Holm over the competitors of each horizon
  + paper-style metrics (MAE, RMSE, MAPE, R2) and daily wins.

Losses of multi-seed models are averaged over seeds per minute, so their mean equals the mean of the per-seed MAEs
used in the supervisor chart. Delay, captured share and ramp recall use seed 0.

Run: /opt/miniconda3/envs/dcpower/bin/python scripts/meeting_stats.py [--self-test]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import metrics as M  # noqa: E402

REP = ROOT / "reports"
OUT = REP / "meeting_2026_12"
HS = [1, 5, 15]
OURS, NOSCHED = "lightgbm_cov", "lightgbm"
COMP = {"qtcn": "TCN [1]", "qlgbm_rel": "LightGBM [1]", "lstm": "LSTM [2]", "gru": "GRU [2]",
        "dlinear": "DLinear [3]", "nlinear": "NLinear [3]", "patchtst": "PatchTST [3]"}
LABEL = {OURS: "Ours: LightGBM + scheduler", NOSCHED: "Ours without scheduler (power + calendar)",
         "persistence": "Persistence", **COMP}
MODELS = list(LABEL)
N_BOOT, SEED = 2000, 0
LAGS = range(-3, 21)


# ------------------------------------------------------------------ statistics
def dm_from_loss(d, lag=60):
    """Diebold-Mariano on a loss-difference series d (model minus reference), Bartlett HAC variance."""
    d = np.asarray(d, float)
    n = len(d)
    dc = d - d.mean()
    lrv = np.dot(dc, dc) / n
    for k in range(1, min(lag, n - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    if lrv <= 0:
        return float("nan"), float("nan")
    stat = d.mean() / math.sqrt(lrv / n)
    return float(stat), float(math.erfc(abs(stat) / math.sqrt(2.0)))


def block_boot_rel(la, lb, day, n_boot=N_BOOT, seed=SEED):
    """Day-block bootstrap of MAE_a / MAE_b - 1. Returns (estimate, q025, q975, share of draws >= 0)."""
    days = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in days}
    sa = np.array([la[idx[d]].sum() for d in days])
    sb = np.array([lb[idx[d]].sum() for d in days])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(days), size=(n_boot, len(days)))
    r = sa[draw].sum(1) / sb[draw].sum(1) - 1
    return float(la.sum() / lb.sum() - 1), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975)), float((r >= 0).mean())


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def best_lag(fc, truth, mask=None):
    """fc, truth: Series on the target-minute index (seconds). Lag L (min) minimising MAE(fc(T), truth(T - L))."""
    res = {}
    for L in LAGS:
        sh = truth.copy()
        sh.index = sh.index + 60 * L
        j = pd.concat([fc.rename("f"), sh.rename("y")], axis=1, join="inner")
        if mask is not None:
            j = j[j.index.isin(mask)]
        if len(j) > 50:
            res[L] = float(np.abs(j.f - j.y).mean())
    return min(res, key=res.get) if res else float("nan")


def self_test():
    rng = np.random.default_rng(1)
    t = np.arange(5000) * 60
    y = pd.Series(np.cumsum(rng.normal(0, 1, len(t))), index=t)
    fc = y.copy()
    fc.index = fc.index + 3 * 60                       # forecast = truth delayed by 3 minutes
    assert best_lag(fc, y) == 3, best_lag(fc, y)
    d = rng.normal(0, 1, 4000)
    assert abs(dm_from_loss(d)[1] - 0.5) < 0.5          # no effect -> p not tiny
    assert dm_from_loss(d - 1.0)[1] < 1e-6               # clear effect
    la, lb = np.full(100, 0.9), np.full(100, 1.0)
    est, lo, hi, _ = block_boot_rel(la, lb, np.repeat(np.arange(10), 10))
    assert abs(est + 0.1) < 1e-12 and abs(lo + 0.1) < 1e-12 and abs(hi + 0.1) < 1e-12
    assert list(np.round(holm([0.01, 0.04, 0.03, 0.2]), 6)) == [0.04, 0.09, 0.09, 0.2]
    print("self-test passed")


# ------------------------------------------------------------------ data
def load():
    t = pd.read_parquet(REP / "week4/test_predictions.parquet")
    truth = (t[t.model == "persistence"][["h", "minute_epoch", "y", "p0"]]
             .drop_duplicates(["h", "minute_epoch"]))
    parts = [t[t.model.isin(MODELS)][["model", "seed", "h", "minute_epoch", "yhat"]]]
    for m in ("qtcn", "qlgbm_rel"):
        c = pd.read_parquet(REP / f"competitor_repro/preds_sept/{m}.parquet")
        c["seed"] = 0
        parts.append(c[["model", "seed", "h", "minute_epoch", "yhat"]])
    p = pd.concat(parts, ignore_index=True)
    p = p[~((p.model == "persistence") & p.seed.ne(0))]
    p = p.merge(truth, on=["h", "minute_epoch"], how="inner")
    md = pd.read_parquet(ROOT / "data/processed/model_dataset.parquet",
                         columns=["minute_epoch", "L24_kW"] + [f"ramp_h{h}" for h in HS])
    md["minute_epoch"] = md.minute_epoch.astype("int64")
    thr = json.loads((ROOT / "data/processed/model_dataset_meta.json").read_text())["thresholds"]
    return p, md, thr


def common_minutes(d):
    s = None
    for _, g in d.groupby("model"):
        cur = set(g.minute_epoch[g.yhat.notna()])
        s = cur if s is None else s & cur
    return s


# ------------------------------------------------------------------ main
def main():
    p, md, thr = load()
    acc, sig, delay, daily = [], [], [], []
    for h in HS:
        d = p[p.h == h]
        keep = common_minutes(d)
        d = d[d.minute_epoch.isin(keep)].copy()
        d["ae"] = (d.yhat - d.y).abs()
        d["se"] = (d.yhat - d.y) ** 2
        lab = md[["minute_epoch", "L24_kW", f"ramp_h{h}"]].rename(columns={f"ramp_h{h}": "ramp"})
        base = (d[d.model == OURS].query("seed == 0")[["minute_epoch", "y", "p0"]]
                .merge(lab, on="minute_epoch", how="left").sort_values("minute_epoch").reset_index(drop=True))
        loss = d.groupby(["model", "minute_epoch"]).ae.mean().unstack(0).loc[base.minute_epoch]
        sq = d.groupby(["model", "minute_epoch"]).se.mean().unstack(0).loc[base.minute_epoch]
        s0 = d[d.seed == 0].pivot(index="minute_epoch", columns="model", values="yhat").loc[base.minute_epoch]
        y, p0 = base.y.to_numpy(), base.p0.to_numpy()
        ramp = base.ramp.to_numpy() == 1
        normal = base.ramp.to_numpy() == 0
        day = (base.minute_epoch.to_numpy() + 60 * h) // 86400
        tgt = base.minute_epoch.to_numpy() + 60 * h                       # target minute (local clock)
        truth = pd.Series(y, index=tgt)
        ramp_t = set(tgt[ramp])
        up = (y - p0) > 0
        for m in MODELS:
            if m not in loss:
                continue
            ae, se = loss[m].to_numpy(), sq[m].to_numpy()
            n_seeds = d[d.model == m].seed.nunique()
            yh = s0[m].to_numpy()
            rs = M.ramp_scores(y, yh, p0, base.L24_kW.to_numpy(), base.ramp.to_numpy(), thr[str(h)]["rel_p95"])
            chg = y - p0
            cap = np.clip((yh - p0)[ramp] / chg[ramp], -1, 2)
            acc.append({"h": h, "model": m, "label": LABEL[m], "seeds": n_seeds, "n": len(ae),
                        "MAE": ae.mean(), "RMSE": math.sqrt(se.mean()),
                        "MAPE_pct": 100 * np.mean(ae / np.abs(y)), "R2": 1 - se.sum() / np.sum((y - y.mean()) ** 2),
                        "n_ramp": int(ramp.sum()), "MAE_normal": ae[normal].mean(), "MAE_ramp": ae[ramp].mean(),
                        "MAE_ramp_up": ae[ramp & up].mean(), "MAE_ramp_down": ae[ramp & ~up].mean(),
                        "ramp_to_normal": ae[ramp].mean() / ae[normal].mean(),
                        "ramp_recall_s0": rs["ramp_recall"], "ramp_precision_s0": rs["ramp_precision"],
                        "captured_share_median_s0": float(np.median(cap))})
            fc = pd.Series(yh, index=tgt)
            delay.append({"h": h, "model": m, "label": LABEL[m], "lag_all_min": best_lag(fc, truth),
                          "lag_ramp_min": best_lag(fc, truth, ramp_t)})
        # significance: ours vs everyone, and ours-without-scheduler vs everyone
        for ref_m in (OURS, NOSCHED):
            rows = []
            for m in MODELS:
                if m == ref_m or m not in loss:
                    continue
                la, lb = loss[ref_m].to_numpy(), loss[m].to_numpy()
                st, pv = dm_from_loss(la - lb)
                est, lo, hi, p_boot = block_boot_rel(la, lb, day)
                for name, mask in (("all", np.ones_like(ramp)), ("ramp", ramp)):
                    if name == "ramp":
                        st, pv = dm_from_loss((la - lb)[mask])
                        est, lo, hi, p_boot = block_boot_rel(la[mask], lb[mask], day[mask])
                    rows.append({"h": h, "model": ref_m, "vs": m, "vs_label": LABEL[m], "minutes": name,
                                 "rel_MAE_diff": est, "ci95_lo": lo, "ci95_hi": hi, "DM_stat": st, "DM_p": pv,
                                 "boot_share_not_better": p_boot})
            df = pd.DataFrame(rows)
            for name in ("all", "ramp"):
                mk = (df.minutes == name) & df.vs.isin(COMP)
                df.loc[mk, "DM_p_holm_vs_competitors"] = holm(df.loc[mk, "DM_p"])
            sig.append(df)
        # daily wins: ours vs the best competitor of this horizon
        mae_c = {m: loss[m].mean() for m in COMP if m in loss}
        bc = min(mae_c, key=mae_c.get)
        dd = pd.DataFrame({"day": day, "ours": loss[OURS].to_numpy(), "nosched": loss[NOSCHED].to_numpy(),
                           "best": loss[bc].to_numpy()}).groupby("day").mean()
        daily.append({"h": h, "best_competitor": LABEL[bc], "days": len(dd),
                      "days_ours_better": int((dd.ours < dd.best).sum()),
                      "days_nosched_better": int((dd.nosched < dd.best).sum()),
                      "days_ours_better_than_nosched": int((dd.ours < dd.nosched).sum())})

    acc, delay, daily = pd.DataFrame(acc), pd.DataFrame(delay), pd.DataFrame(daily)
    sig = pd.concat(sig, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    acc.to_csv(OUT / "accuracy_by_model.csv", index=False)
    sig.to_csv(OUT / "significance.csv", index=False)
    delay.to_csv(OUT / "delay.csv", index=False)
    daily.to_csv(OUT / "daily_wins.csv", index=False)
    summary = {"source": "saved September test predictions; nothing re-run", "n_boot": N_BOOT,
               "accuracy": acc.to_dict("records"), "significance": sig.to_dict("records"),
               "delay": delay.to_dict("records"), "daily": daily.to_dict("records")}
    (OUT / "meeting_stats_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(acc[["h", "model", "MAE", "MAE_ramp", "MAE_normal", "ramp_recall_s0", "captured_share_median_s0"]]
          .round(4).to_string())
    print(delay.to_string())
    print(daily.to_string())
    print(sig[sig.minutes == "all"][["h", "model", "vs", "rel_MAE_diff", "ci95_lo", "ci95_hi", "DM_p",
                                     "DM_p_holm_vs_competitors"]].round(4).to_string())
    print(sig[sig.minutes == "ramp"][["h", "model", "vs", "rel_MAE_diff", "ci95_lo", "ci95_hi", "DM_p"]]
          .round(4).to_string())


if __name__ == "__main__":
    self_test()
    if "--self-test" not in sys.argv:
        main()
