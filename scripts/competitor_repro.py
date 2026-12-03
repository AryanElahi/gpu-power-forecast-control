"""Reproduce the DCGridBench baselines (arXiv 2611.08929) on our MIT minute series, with THEIR code.

Plan and acceptance rule: project-archive/03-plans/competitor-repro.md (fixed before running).

    python scripts/competitor_repro.py --dcgb <path to the DCGridBench clone> [--models persistence qlgbm_rel qtcn]
                                       [--tasks mit-5min-1h ...] [--seeds 0 1 2] [--max-days N (smoke test)]

The series is cut at the first minute of OUR MIT test split before anything else, so September is never read.
Their test period becomes 2021-08-01..08-28 (UTC). Only aggregate metrics are written (MIT data is CC BY-NC-ND).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
TEST_PERIOD = ("2021-08-01", "2021-08-28")


def first_test_minute() -> int:
    d = pl.read_parquet(ROOT / "data/processed/model_dataset.parquet", columns=["minute_epoch", "split"])
    return int(d.filter(pl.col("split") == "test")["minute_epoch"].min())


def local_to_utc_epoch(t: np.ndarray, tz: str) -> np.ndarray:
    """Their `local_to_utc_epoch`, line for line, with the time unit made explicit: under pandas >= 3,
    to_datetime(unit="s") keeps second resolution, so their `asi8 // 10**9` would divide seconds by 1e9."""
    uniq, inv = np.unique(t, return_inverse=True)
    naive = pd.to_datetime(uniq, unit="s").as_unit("ns")
    utc = naive.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
    fixed = (utc.asi8 // 10**9).astype(np.int64)
    bad = utc.isna()
    fixed[bad] = uniq[bad] + 5 * 3600
    return fixed[inv]


def build_series(ms, cut: int, max_days: int | None = None) -> pd.DataFrame:
    """Their cluster series from our minute series: UTC, job power (0 without telemetry), + idle 40 W per unmetered
    GPU, scheduler features from the Slurm log. Rows at or after `cut` (file clock) are dropped first."""
    s = pl.read_parquet(ROOT / "data/processed/series_full_2021.parquet", columns=["minute_epoch", "power_W", "n_gpu_streams"])
    s = s.filter(pl.col("minute_epoch") < cut)
    if max_days:
        s = s.filter(pl.col("minute_epoch") >= cut - max_days * 86400)
    s = s.filter(pl.col("n_gpu_streams") > 0).to_pandas()
    t = local_to_utc_epoch(s["minute_epoch"].to_numpy(), ms.LOCAL_TZ)
    per = (pd.DataFrame({"t": t // ms.STEP_S * ms.STEP_S, "power_jobs_w": s["power_W"].fillna(0.0).to_numpy(),
                         "gpus_metered": s["n_gpu_streams"].to_numpy(float)})
             .groupby("t").sum())
    jobs = ms.load_gpu_jobs(ROOT / "data/raw/slurm-log.csv")
    grid = np.arange(per.index.min(), per.index.max() + ms.STEP_S, ms.STEP_S)
    out = ms.scheduler_features(jobs, grid).join(per, how="left")
    out[["power_jobs_w", "gpus_metered"]] = out[["power_jobs_w", "gpus_metered"]].fillna(0.0)
    out["power_w"] = out["power_jobs_w"] + np.clip(ms.TOTAL_GPUS - out["gpus_metered"], 0, None) * ms.IDLE_GPU_W
    out.index = pd.to_datetime(out.index, unit="s", utc=True)
    out.index.name = "time"
    return out


def describe(s: pd.DataFrame) -> dict:
    w = s.loc["2021-03-01":"2021-08-28"]
    d5 = w[["power_w", "gpus_alloc"]].resample("5min").mean().diff().dropna()
    ratio = (w.gpus_metered / w.gpus_alloc.where(w.gpus_alloc > 0)).clip(upper=2)
    return {"period": [str(w.index.min()), str(w.index.max())], "power_kw_mean": float(w.power_w.mean() / 1e3),
            "power_kw_max": float(w.power_w.max() / 1e3),
            "max_5min_ramp_kw": float(w.power_w.resample("5min").mean().diff().abs().max() / 1e3),
            "r2_dpower_on_dalloc_5min": float(d5.power_w.corr(d5.gpus_alloc) ** 2),
            "metered_over_alloc_median": float(ratio.median()), "metered_over_alloc_p10": float(ratio.quantile(0.1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcgb", required=True)
    ap.add_argument("--models", nargs="*", default=["persistence", "qlgbm_rel", "qtcn"])
    ap.add_argument("--tasks", nargs="*", default=["mit-5min-1h", "mit-15min-4h", "mit-1h-24h"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--max-days", type=int, default=None, help="smoke test: only the last N days before the cut")
    ap.add_argument("--out", default=str(ROOT / "reports/competitor_repro"))
    ap.add_argument("--resume", action="store_true", help="keep finished runs from repro_summary.json and skip them")
    ap.add_argument("--save-preds", action="store_true", help="also save each run's test quantiles to preds_<task>_<model>_s<seed>.npz")
    a = ap.parse_args()
    sys.path.insert(0, a.dcgb)
    from dcgridbench.data import mit_supercloud as ms
    from dcgridbench.data.windows import TASKS, origins, resample, target_windows
    from dcgridbench.metrics import scores as S
    from dcgridbench.models.baselines import MODELS

    cut = first_test_minute()
    raw = build_series(ms, cut, a.max_days)
    assert raw.index.max() < pd.Timestamp("2021-08-31", tz="UTC")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "dcgridbench_commit": "6df034f",
               "cut_file_clock_epoch": cut, "test_period": TEST_PERIOD, "data": describe(raw), "results": {}}
    print(json.dumps(summary["data"], indent=1), flush=True)
    if a.resume and (out / "repro_summary.json").exists():
        prev = json.loads((out / "repro_summary.json").read_text())
        assert prev["cut_file_clock_epoch"] == cut and list(prev["test_period"]) == list(TEST_PERIOD), "resume: different setup"
        assert abs(prev["data"]["power_kw_mean"] - summary["data"]["power_kw_mean"]) < 1e-9, "resume: different data"
        summary["results"], summary["partial"] = prev["results"], prev.get("partial", {})
        print("RESUME", {t: list(v) for t, v in summary["results"].items()}, flush=True)
    summary.setdefault("partial", {})
    rows = []
    for tname in a.tasks:
        task = dataclasses.replace(TASKS[tname], test=TEST_PERIOD)
        if a.max_days:   # smoke test: short splits inside the kept days
            days = raw.index.normalize().unique()
            n = len(days)
            task = dataclasses.replace(task, train=(str(days[1].date()), str(days[n // 2].date())),
                                       val=(str(days[n // 2 + 1].date()), str(days[3 * n // 4].date())),
                                       test=(str(days[3 * n // 4 + 1].date()), str(days[-2].date())))
        df = resample(raw, task.resolution)
        df[task.target] = df[task.target] / 1e3
        tr, va, te = (origins(df, task, s) for s in ("train", "val", "test"))
        y = target_windows(df[task.target].to_numpy(), task.horizon)[te]
        taus = np.array(task.taus)
        lo, hi, md = taus.searchsorted(0.05), taus.searchsorted(0.95), taus.searchsorted(0.5)
        for mname in a.models:
            seeds = a.seeds if mname == "qtcn" else [0]
            done = summary["results"].get(tname, {}).get(mname)
            if done and len(done["seeds"]) == len(seeds):
                print("SKIP", tname, mname, "(already done)", flush=True)
                rows.append({"task": tname, "model": mname, "n_test": done["n_test"],
                             **{k: v for k, v in done["mean"].items() if k != "seconds"}})
                continue
            key = f"{tname}|{mname}"
            per_seed = [p for p in summary["partial"].get(key, []) if p.get("seed") in seeds]
            for sd in seeds:
                if any(p.get("seed") == sd for p in per_seed):
                    print("SKIP", tname, mname, sd, "(seed already done)", flush=True)
                    continue
                print("START", tname, mname, sd, time.strftime("%H:%M:%S"), flush=True)
                t0 = time.time()
                if mname == "qtcn":
                    from dcgridbench.models.tcn import QuantileTCN
                    m = QuantileTCN(seed=sd, epochs=40, batch=512, lr=1e-3, patience=6, lookback_hours=24).fit(df, tr, task, va)
                elif mname == "qlgbm_rel":
                    m = MODELS[mname](n_jobs=8).fit(df, tr, task)
                else:
                    m = MODELS[mname]().fit(df, tr, task)
                q = m.predict(df, te, task)
                med = q[..., md]
                if a.save_preds:
                    np.savez_compressed(out / f"preds_{tname}_{mname}_s{sd}.npz", origin=df.index[te].as_unit("s").asi8,
                                        y=y, q=q, taus=taus, resolution=str(task.resolution))
                per_seed.append({"mae_kw": float(np.mean(np.abs(y - med))), "crps_kw": S.crps_from_quantiles(y, q, taus),
                                 "cov90": S.coverage(y, q[..., lo], q[..., hi]), "winkler90": S.winkler(y, q[..., lo], q[..., hi], 0.1),
                                 "seconds": time.time() - t0, "seed": sd})
                summary["partial"][key] = per_seed
                (out / "repro_summary.json").write_text(json.dumps(summary, indent=1))
                print("DONE", tname, mname, sd, {k: round(v, 3) for k, v in per_seed[-1].items()}, flush=True)
            mean = {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0] if k != "seed"}
            summary["partial"].pop(key, None)
            summary["results"].setdefault(tname, {})[mname] = {"mean": mean, "seeds": per_seed, "n_train": int(len(tr)),
                                                                 "n_val": int(len(va)), "n_test": int(len(te))}
            rows.append({"task": tname, "model": mname, "n_test": int(len(te)), **{k: v for k, v in mean.items() if k != "seconds"}})
            (out / "repro_summary.json").write_text(json.dumps(summary, indent=1))
    pd.DataFrame(rows).to_csv(out / "repro_table.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
