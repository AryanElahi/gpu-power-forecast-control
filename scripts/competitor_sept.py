"""Competitor models (arXiv 2611.08929, DCGridBench) on OUR task: 1-minute data, horizons 1 / 5 / 15 min,
September 2021 test month (opened once for this model group; student + supervisor agreed 2026-12-06).

    python scripts/competitor_sept.py --dcgb data/external/dcgridbench [--models qlgbm_rel qtcn] [--tcn-stride 5]
                                      [--device cpu|mps] [--smoke]

- Their code, unchanged hyperparameters (qlgbm_rel: 600 trees, pooled horizons; qtcn: 24 h lookback, 7 blocks,
  64 channels, AdamW, 40 epochs, patience 6), seed 0.
- Target: OUR power definition (P_kW of model_dataset, metered GPU power, NaN where not valid), so every model in the
  comparison is scored against the same real value. Scheduler features: their `scheduler_features` on the minute grid.
- Splits on the UTC minute grid: train 2021-03-04..07-28, val 07-30..08-29 (inside our train / val periods);
  test origins = exactly the origins of our frozen test pairs (reports/week4/test_predictions.parquet).
- Compute limit: TCN training origins thinned to every `--tcn-stride`-th minute (inputs stay at 1-min resolution).
- Writes reports/competitor_repro/preds_sept/<model>.parquet (minute_epoch = forecast origin, file clock, as in
  reports/week4/test_predictions.parquet; h; yhat = forecast of P(origin + h))
  [git-ignored: derived from MIT data] and reports/competitor_repro/sept_summary.json (aggregates).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from competitor_repro import local_to_utc_epoch  # noqa: E402

H = 15
HS = (1, 5, 15)


def add_progress(tcn_mod, n_train, batch, epochs, n_test):
    """Print progress of their TCN without touching its code: wrap the network's forward pass and count calls.
    Training calls run in train mode; after each epoch their code runs validation in eval mode. An epoch ends when
    the next train-mode call arrives (or when fit returns: call st["close"]())."""
    orig = tcn_mod._Net.forward
    nb_tr, nb_te = -(-n_train // batch), -(-n_test // 4096)
    st = {"phase": "fit", "ep": 0, "tr": 0, "last": None, "t0": time.time(), "ep0": time.time(), "eps": [], "te": 0}

    def close():
        now = time.time()
        dt = now - st["ep0"]
        st["eps"].append(dt)
        left = (epochs - st["ep"]) * np.mean(st["eps"])
        print(f"EPOCH {st['ep']}/{epochs} done in {dt / 60:.1f} min | elapsed {(now - st['t0']) / 60:.1f} min | "
              f"at most ~{left / 60:.0f} min left (it stops earlier if validation does not improve for 6 epochs)",
              flush=True)

    def fwd(self, x):
        now = time.time()
        if st["phase"] == "predict":
            st["te"] += 1
            print(f"  predicting the test month: chunk {st['te']}/{nb_te}", flush=True)
        elif self.training:
            if st["last"] != "train":
                if st["last"] == "eval":
                    close()
                st["ep"] += 1
                st["tr"] = 0
                st["ep0"] = now
            st["tr"] += 1
            if st["tr"] == 1 or st["tr"] % max(1, nb_tr // 4) == 0:
                print(f"  epoch {st['ep']}/{epochs}: training batch {st['tr']}/~{nb_tr}  "
                      f"({(now - st['t0']) / 60:.1f} min since start)", flush=True)
            st["last"] = "train"
        else:
            if st["last"] == "train":
                print(f"  epoch {st['ep']}/{epochs}: validation ...", flush=True)
            st["last"] = "eval"
        return orig(self, x)

    tcn_mod._Net.forward = fwd
    st["close"] = close
    return st


def build(ms, smoke=False):
    d = pd.read_parquet(ROOT / "data/processed/model_dataset.parquet", columns=["minute_epoch", "P_kW", "valid"])
    if smoke:
        d = d[(d.minute_epoch >= d.minute_epoch.max() - 75 * 86400)]
    utc = local_to_utc_epoch(d.minute_epoch.to_numpy(), ms.LOCAL_TZ)
    y = pd.Series(np.where(d.valid.to_numpy(), d.P_kW.to_numpy(), np.nan), index=utc)
    y = y[~y.index.duplicated()].sort_index()
    grid = np.arange(y.index.min(), y.index.max() + 60, 60)
    jobs = ms.load_gpu_jobs(ROOT / "data/raw/slurm-log.csv")
    df = ms.scheduler_features(jobs, grid)
    df["power_kw"] = y.reindex(grid).to_numpy()
    df.index = pd.to_datetime(df.index, unit="s", utc=True)
    return df, dict(zip(utc, d.minute_epoch.to_numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcgb", required=True)
    ap.add_argument("--models", nargs="*", default=["qlgbm_rel", "qtcn"])
    ap.add_argument("--tcn-stride", type=int, default=5)
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu (their rule)")
    ap.add_argument("--tcn-epochs", type=int, default=40, help="their value 40; lower only for tests")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.dcgb)
    from dcgridbench.data import mit_supercloud as ms
    from dcgridbench.data.windows import Task, origins
    from dcgridbench.models.baselines import MODELS

    out = ROOT / "reports/competitor_repro"
    pdir = out / ("preds_sept_smoke" if a.smoke else "preds_sept")
    pdir.mkdir(parents=True, exist_ok=True)
    df, utc2local = build(ms, a.smoke)
    if a.smoke:
        days = df.index.normalize().unique()
        tr, va = (str(days[1].date()), str(days[40].date())), (str(days[42].date()), str(days[55].date()))
    else:
        tr, va = ("2021-03-04", "2021-07-28"), ("2021-07-30", "2021-08-29")
    task = Task("mit-1min-15m", "1min", horizon=H, stride=1, train=tr, val=va, test=va, target="power_kw")

    tp = pd.read_parquet(ROOT / "reports/week4/test_predictions.parquet", columns=["model", "seed", "h", "minute_epoch"],
                         filters=[("model", "==", "persistence")])
    org_local = np.unique(tp.minute_epoch.to_numpy())          # minute_epoch in test_predictions = forecast ORIGIN
    local2utc = {v: k for k, v in utc2local.items()}
    pos = pd.Index(df.index.as_unit("s").asi8)
    te_utc = np.array([local2utc[t] for t in org_local if t in local2utc])
    te = pos.get_indexer(te_utc)
    te = te[(te >= 0) & (te + H < len(df))]
    if a.smoke:
        te = te[:2000] if len(te) else origins(df, task, "val")[:2000]
    i_tr, i_va = origins(df, task, "train"), origins(df, task, "val")
    if a.smoke:                                                  # tests only: keep the local smoke run short
        i_va, te = i_va[::40], te[:300]
    summary = {"created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "dcgridbench_commit": "6df034f",
               "task": dataclasses.asdict(task), "n_train": int(len(i_tr)), "n_val": int(len(i_va)), "n_test": int(len(te)),
               "tcn_stride": a.tcn_stride, "device": a.device or "auto", "target": "our P_kW (metered GPU power, valid minutes)",
               "models": {}}
    print({k: summary[k] for k in ("n_train", "n_val", "n_test")}, flush=True)
    md = list(task.taus).index(0.5)
    for m in a.models:
        t0 = time.time()
        print("START", m, time.strftime("%H:%M:%S"), flush=True)
        if m == "qtcn":
            from dcgridbench.models import tcn as tcn_mod
            import torch
            dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
            print("TCN device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
            st = add_progress(tcn_mod, len(i_tr[::a.tcn_stride]), 512, a.tcn_epochs, len(te))
            mod = tcn_mod.QuantileTCN(seed=0, epochs=a.tcn_epochs, batch=512, lr=1e-3, patience=6, lookback_hours=24,
                                      device=dev).fit(df, i_tr[::a.tcn_stride], task, i_va)
            st["close"]()
            print(f"TCN training finished after {st['ep']} epochs, best validation loss {mod.best_val:.4f}", flush=True)
            summary["tcn_epochs_run"], summary["tcn_best_val"] = st["ep"], float(mod.best_val)
            st["phase"] = "predict"
        elif m == "qlgbm_rel":
            mod = MODELS[m](n_jobs=8).fit(df, i_tr, task)
        else:
            mod = MODELS[m]().fit(df, i_tr, task)
        q = mod.predict(df, te, task)
        rows = []
        for h in HS:
            org_utc = df.index[te].as_unit("s").asi8
            rows.append(pd.DataFrame({"model": m, "h": h, "minute_epoch": [utc2local.get(int(u), -1) for u in org_utc],
                                      "yhat": q[:, h - 1, md]}))
        p = pd.concat(rows)
        p = p[p.minute_epoch >= 0]
        p.to_parquet(pdir / f"{m}.parquet", index=False)
        summary["models"][m] = {"seconds": time.time() - t0, "rows": int(len(p))}
        print("DONE", m, round(time.time() - t0), "s", flush=True)
        (out / ("sept_summary_smoke.json" if a.smoke else "sept_summary.json")).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
