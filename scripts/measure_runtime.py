"""measure_runtime.py: training and prediction time of the two LightGBM models in the paper, on this Mac.

    python scripts/measure_runtime.py [--h 5] [--threads 2] [--single 300]

1. Minute forecaster `lightgbm_cov` (LightGBM + scheduler features, feature kind gbm_cov, notebook 08 / frozen.py):
   frozen tuned parameters and boosting rounds of reports/classical/classical_summary.json, refit on the train
   origins of data/processed/model_dataset.parquet (local, git-ignored), one seed (0), one horizon (--h, default 5).
   Prediction is timed on the validation origins (batch) and as single-row calls (one origin at a time, the
   on-line case).
2. Early-detection LightGBM (notebook 44, cell 5 of project-archive/06-notebook-generators/make_nb44.py): the same
   parameters (300 trees, 15 leaves, L1 regression; continuation classifier with the same settings) on a SYNTHETIC
   trigger table of the real size (n_fit = 41,889 train + validation triggers, n_test = 2,636 test triggers) built
   with the real feature function src/analysis/early_ramps.features (12 features, k = 5 s). Only timing is
   measured; the synthetic values carry no result.

Threads are limited to --threads (default 2) because other jobs may run at the same time; times are wall-clock
medians and depend on the machine load (the load average is recorded). Writes reports/runtime/runtime.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "runtime"


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def hardware():
    mem = sh(["sysctl", "-n", "hw.memsize"])
    return {"machine": sh(["sysctl", "-n", "hw.model"]) or platform.machine(),
            "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
            "cores": os.cpu_count(), "ram_GB": round(int(mem) / 2**30, 1) if mem.isdigit() else None,
            "os": platform.platform(), "python": platform.python_version(),
            "load_avg_1_5_15_at_start": [round(x, 2) for x in os.getloadavg()]}


def timed(fn, reps=1):
    ts, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def single_row_ms(predict, X, n):
    rows = X[np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)]
    predict(rows[:1])                                         # warm-up
    ts = []
    for r in rows:
        t0 = time.perf_counter()
        predict(r[None, :])
        ts.append(time.perf_counter() - t0)
    return {"median_ms": float(np.median(ts) * 1e3), "p95_ms": float(np.quantile(ts, 0.95) * 1e3), "calls": len(rows)}


def minute_model(h, threads, n_single):
    import lightgbm as lgb
    import polars as pl
    from models import tabular_features as TF
    from src.evaluation.frozen import _lgb_params

    t0 = time.perf_counter()
    md = pl.read_parquet(ROOT / "data" / "processed" / "model_dataset.parquet")
    A = TF.arrays(md)
    ok = md[f"ok_h{h}"].to_numpy()
    sp = np.array(md[f"split_h{h}"].to_list(), dtype=object)
    tr, va = np.flatnonzero(ok & (sp == "train")), np.flatnonzero(ok & (sp == "val"))
    del md, sp
    tune = json.loads((ROOT / "reports" / "classical" / "classical_summary.json").read_text())["lightgbm"][f"{h}|gbm_cov"]
    Xtr, names = TF.features(A, tr, "gbm_cov")
    Xva, _ = TF.features(A, va, "gbm_cov")
    P = A["P"]
    load_s = time.perf_counter() - t0
    params = _lgb_params(tune["params"], 0)
    params["num_threads"] = threads
    rounds = max(int(tune["rounds"]), 1)

    def fit():
        d = lgb.Dataset(Xtr, P[tr + h] - P[tr], feature_name=names, params={"feature_pre_filter": False})
        return lgb.train(params, d, num_boost_round=rounds)

    fit_s, b = timed(fit)
    pred_s, _ = timed(lambda: b.predict(Xva, num_threads=threads), reps=3)
    one = single_row_ms(lambda x: b.predict(x, num_threads=1), Xva, n_single)
    return {"model": "lightgbm_cov (minute forecaster, scheduler features)", "horizon_min": h, "seed": 0,
            "n_train": int(len(tr)), "n_features": len(names), "rounds": rounds,
            "num_leaves": tune["params"].get("num_leaves"), "threads": threads,
            "data_load_and_features_s": round(load_s, 2), "train_s": round(fit_s, 2),
            "predict_batch_n": int(len(va)), "predict_batch_s": round(pred_s, 3),
            "predict_per_sample_us_batch": round(pred_s / len(va) * 1e6, 2),
            "predict_single_call_ms": {k: round(v, 3) if isinstance(v, float) else v for k, v in one.items()}}


def early_model(threads, n_single, n_fit=41889, n_test=2636, k=5, H=60, seed=0):
    import lightgbm as lgb
    from analysis import early_ramps as er

    rng = np.random.default_rng(seed)
    n = 2_000_000                                              # seconds of a synthetic 1-s site power series (W)
    P = 30_000 + np.cumsum(rng.normal(0, 150, n)) * 0.05 + rng.normal(0, 300, n)
    jumps = rng.choice(n, 20_000, replace=False)
    P += np.cumsum(np.bincount(jumps, weights=rng.normal(0, 3000, len(jumps)), minlength=n))
    S30 = rng.normal(0, 200, n)
    t = np.sort(rng.choice(np.arange(200, n - 400), n_fit + n_test, replace=False))
    perm = rng.permutation(len(t))
    TRV, TRT = np.sort(t[perm[:n_fit]]), np.sort(t[perm[n_fit:]])
    Xa, names = er.features(P, S30, TRV, k)
    Xt, _ = er.features(P, S30, TRT, k)
    Ra, Da, ca = er.targets(P, TRV, k, H)
    ya = Ra * np.sign(Da)
    LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=threads, random_state=0)
    fit_r, reg = timed(lambda: lgb.LGBMRegressor(objective="l1", **LGB).fit(Xa, ya), reps=3)
    fit_c, clf = timed(lambda: lgb.LGBMClassifier(objective="binary", **LGB).fit(Xa, ca), reps=3)
    pred_r, _ = timed(lambda: reg.predict(Xt), reps=5)
    pred_c, _ = timed(lambda: clf.predict_proba(Xt), reps=5)
    reg.set_params(n_jobs=1)
    one = single_row_ms(reg.predict, Xt, n_single)
    feat_s, _ = timed(lambda: er.features(P, S30, TRT[:1], k), reps=200)
    return {"model": "early-detection LightGBM (nb 44 cell 5 settings), synthetic triggers of the real size",
            "n_fit": n_fit, "n_test": n_test, "n_features": len(names), "features": names, "trees": 300,
            "num_leaves": 15, "threads": threads,
            "train_regressor_s": round(fit_r, 3), "train_classifier_s": round(fit_c, 3),
            "predict_batch_regressor_s": round(pred_r, 4), "predict_batch_classifier_s": round(pred_c, 4),
            "predict_per_sample_us_batch": round(pred_r / n_test * 1e6, 2),
            "predict_single_call_ms": {k_: round(v, 3) if isinstance(v, float) else v for k_, v in one.items()},
            "features_one_trigger_ms": round(feat_s * 1e3, 4)}


def md_report(res):
    m, e, hw = res["minute"], res["early"], res["hardware"]
    L = ["# Runtime of the two LightGBM models (measured on the student's Mac)", "",
         f"Hardware: {hw['machine']}, {hw['cpu']}, {hw['cores']} cores, {hw['ram_GB']} GB RAM; {hw['os']}; "
         f"Python {hw['python']}, LightGBM {res['lightgbm']}. Threads limited to {m['threads']} (other jobs ran at the "
         f"same time; load average at start {hw['load_avg_1_5_15_at_start']}). Wall-clock times; median of repeats "
         "where repeated. Created by `scripts/measure_runtime.py` on " + res["created"] + ".", "",
         "| model | rows fitted | features | trees | train (s) | predict, batch (µs / sample) | predict, one call (ms, median / p95) |",
         "|---|---|---|---|---|---|---|",
         f"| minute forecaster `lightgbm_cov`, h = {m['horizon_min']} min, seed 0 | {m['n_train']:,} | {m['n_features']} | "
         f"{m['rounds']} | {m['train_s']:.1f} | {m['predict_per_sample_us_batch']:.1f} | "
         f"{m['predict_single_call_ms']['median_ms']:.2f} / {m['predict_single_call_ms']['p95_ms']:.2f} |",
         f"| early detection, regressor (nb 44 settings) | {e['n_fit']:,} | {e['n_features']} | {e['trees']} | "
         f"{e['train_regressor_s']:.2f} | {e['predict_per_sample_us_batch']:.1f} | "
         f"{e['predict_single_call_ms']['median_ms']:.2f} / {e['predict_single_call_ms']['p95_ms']:.2f} |",
         f"| early detection, continuation classifier | {e['n_fit']:,} | {e['n_features']} | {e['trees']} | "
         f"{e['train_classifier_s']:.2f} | {e['predict_batch_classifier_s'] / e['n_test'] * 1e6:.1f} | – |", "",
         "Notes",
         f"- Minute forecaster: frozen tuned parameters (`reports/classical/classical_summary.json`, key `{m['horizon_min']}|gbm_cov`), "
         f"refit on the real train origins; batch prediction on {m['predict_batch_n']:,} validation origins. Loading the "
         f"dataset and building the features took {m['data_load_and_features_s']:.1f} s (not included in train). The paper's "
         "model uses 3 seeds and 3 horizons: total training is about 9 times the single fit above (all threads would be faster).",
         f"- Early detection: the trigger table is synthetic (real size, real feature function, {e['n_features']} features); "
         "only the time is meaningful. Building the features of one trigger takes "
         f"{e['features_one_trigger_ms']:.3f} ms. One prediction is far below the 5-s trigger window, so the model is not "
         "the bottleneck of an on-line warning; data collection at 1 s is.",
         "- Times on a loaded 8 GB M1 with 2 threads are upper bounds for a dedicated machine."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h", type=int, default=5, choices=(1, 5, 15))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--single", type=int, default=300, help="single-row prediction calls to time")
    a = ap.parse_args()
    import lightgbm as lgb
    res = {"created": time.strftime("%Y-%m-%d %H:%M", time.localtime()), "lightgbm": lgb.__version__,
           "hardware": hardware()}
    print("early-detection model ...", flush=True)
    res["early"] = early_model(a.threads, a.single)
    print(json.dumps(res["early"], indent=1), flush=True)
    print("minute model ...", flush=True)
    res["minute"] = minute_model(a.h, a.threads, a.single)
    print(json.dumps(res["minute"], indent=1), flush=True)
    res["hardware"]["load_avg_1_5_15_at_end"] = [round(x, 2) for x in os.getloadavg()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runtime.json").write_text(json.dumps(res, indent=1))
    (OUT / "runtime.md").write_text(md_report(res))
    print("wrote", OUT / "runtime.json", OUT / "runtime.md")


if __name__ == "__main__":
    main()
