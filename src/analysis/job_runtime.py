"""job_runtime.py: can predicted job ends make down-ramps foreseeable? (notebook 31, PM100)

On PM100, 80 % of the down-ramp power at h = 15 min comes from jobs that end (atlas, notebook 30). A job that is running
at origin t and ends within (t, t + h] contributes exactly -p_j(t) to dP_h(t), so the end part of the change is

    E_h(t) = - sum_{j running at t} y_j(t) p_j(t),     y_j(t) = 1[job's last minute < t + h]

(it equals the sum of the atlas end_* categories; checked in the notebook). If pi_j(t) = P(y_j(t) = 1 | information at
the end of minute t) can be estimated, the expected end drop is

    D_h(t) = - sum_j pi_j(t) p_j(t).

Information at the end of minute t (now = t + 60 s): the job's elapsed time, its time limit and the time left to it,
nodes, GPUs, its own power now and 5 minutes ago, and the history of its user: statistics of the user's jobs that had
ended strictly before now (count, mean log runtime, mean runtime / limit, share ending at the limit, last runtime).
Never used: the job's own end time, state or runtime.

Only numpy and polars here; the notebook adds LightGBM and scikit-learn.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

HORIZONS = (1, 5, 15)
FEATURES_JOB = ["elapsed_min", "limit_min", "remain_min", "frac_elapsed", "log_elapsed", "log_remain",
                "n_nodes", "n_gpu", "p_kW", "dp5_kW", "p_rel5"]
FEATURES_USER = ["u_n_prev", "u_mean_log_rt", "u_mean_ratio", "u_frac_deadline", "u_last_log_rt",
                 "elapsed_vs_user", "remain_vs_user"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def job_spans(part_dir) -> pl.DataFrame:
    """First and last minute of every job in the per-job minute tables (jobmin_*.parquet)."""
    files = [str(f) for f in sorted(Path(part_dir).glob("jobmin_*.parquet"))]
    return (pl.scan_parquet(files).group_by("id_job")
              .agg(pl.col("minute_epoch").min().alias("m0"), pl.col("minute_epoch").max().alias("m1")).collect())


def user_history(jobs: pl.DataFrame, deadline_tol_s: int = 120) -> pl.DataFrame:
    """Per user, cumulative statistics after each of the user's job ends (sorted by end time)."""
    d = (jobs.filter(pl.col("end_fc") > pl.col("start_fc"))
             .with_columns(((pl.col("end_fc") - pl.col("start_fc")) / 60.0).alias("rt_min"))
             .with_columns(pl.col("rt_min").log1p().alias("log_rt"),
                           (pl.col("rt_min") * 60 / pl.col("limit_s")).alias("ratio"),
                           pl.col("at_deadline").cast(pl.Float64).alias("dl"))
             .sort("id_user", "end_fc"))
    return (d.with_columns(pl.int_range(1, pl.len() + 1).over("id_user").alias("u_n_prev"),
                           (pl.col("log_rt").cum_sum().over("id_user")).alias("_s_lrt"),
                           (pl.col("ratio").fill_null(0).cum_sum().over("id_user")).alias("_s_ratio"),
                           (pl.col("dl").cum_sum().over("id_user")).alias("_s_dl"))
             .with_columns((pl.col("_s_lrt") / pl.col("u_n_prev")).alias("u_mean_log_rt"),
                           (pl.col("_s_ratio") / pl.col("u_n_prev")).alias("u_mean_ratio"),
                           (pl.col("_s_dl") / pl.col("u_n_prev")).alias("u_frac_deadline"),
                           pl.col("log_rt").alias("u_last_log_rt"))
             .select("id_user", pl.col("end_fc").alias("u_end"), "u_n_prev", "u_mean_log_rt", "u_mean_ratio",
                     "u_frac_deadline", "u_last_log_rt")
             .sort("u_end"))


def origin_rows(part_dir, jobs: pl.DataFrame, spans: pl.DataFrame, hist: pl.DataFrame, origins: np.ndarray,
                horizons=HORIZONS) -> pl.DataFrame:
    """One row per (origin t, job running at t): features known at the end of minute t and labels y_h.

    origins: minute epochs (start of minute t). A job is running at t if it has a minute row at t.
    """
    org = pl.DataFrame({"minute_epoch": np.asarray(origins, dtype=np.int64)})
    org5 = org.select(pl.col("minute_epoch") - 300)
    lo, hi = int(org5["minute_epoch"].min()), int(org["minute_epoch"].max())
    files = sorted(Path(part_dir).glob("jobmin_*.parquet"))
    nows, pasts = [], []
    for f in files:   # read only the minutes of this origin range
        jm = (pl.scan_parquet(f).select("id_job", "minute_epoch", "P_W")
                .filter(pl.col("minute_epoch").is_between(lo, hi)).collect())
        nows.append(jm.join(org, on="minute_epoch", how="semi"))
        pasts.append(jm.join(org5, on="minute_epoch", how="semi"))
        del jm
    # a job whose streams fall into two files (MIT batches) is summed over the files
    now = pl.concat(nows).group_by("id_job", "minute_epoch").agg(pl.col("P_W").sum())
    past = (pl.concat(pasts).group_by("id_job", "minute_epoch").agg(pl.col("P_W").sum().alias("P5_W"))
              .with_columns(pl.col("minute_epoch") + 300))
    r = now.join(past, on=["id_job", "minute_epoch"], how="left").rename({"minute_epoch": "t"})
    r = (r.join(spans, on="id_job", how="left")
          .join(jobs.select("id_job", "id_user", "start_fc", "limit_s", "n_nodes", "n_gpu"), on="id_job", how="left")
          .with_columns((pl.col("t") + 60).alias("now")))
    r = (r.with_columns(((pl.col("now") - pl.col("start_fc")) / 60.0).alias("elapsed_min"),
                        (pl.col("limit_s") / 60.0).alias("limit_min"),
                        ((pl.col("start_fc") + pl.col("limit_s") - pl.col("now")) / 60.0).alias("remain_min"),
                        (pl.col("P_W") / 1000).alias("p_kW"),
                        ((pl.col("P_W") - pl.col("P5_W").fill_null(pl.col("P_W"))) / 1000).alias("dp5_kW"),
                        (pl.col("P_W") / pl.col("P5_W").fill_null(pl.col("P_W")).clip(lower_bound=1.0)).alias("p_rel5"))
          .with_columns((pl.col("elapsed_min") / pl.col("limit_min")).alias("frac_elapsed"),
                        pl.col("elapsed_min").clip(lower_bound=0).log1p().alias("log_elapsed"),
                        pl.col("remain_min").clip(lower_bound=0).log1p().alias("log_remain"))
          .sort("now"))
    import warnings
    with warnings.catch_warnings():   # both sides are sorted by time (checked: r by now, hist by u_end)
        warnings.simplefilter("ignore", UserWarning)
        r = r.join_asof(hist, left_on="now", right_on="u_end", by="id_user", strategy="backward",
                        allow_exact_matches=False)
    r = r.with_columns(pl.col("u_n_prev").fill_null(0),
                       (pl.col("log_elapsed") - pl.col("u_mean_log_rt")).alias("elapsed_vs_user"),
                       (pl.col("log_remain") - pl.col("u_mean_log_rt")).alias("remain_vs_user"))
    for h in horizons:
        r = r.with_columns((pl.col("m1") < pl.col("t") + 60 * h).cast(pl.Int8).alias(f"y{h}"))
    return r.drop("u_end").sort("t", "id_job")


def origin_rows_lowmem(part_dir, jobs: pl.DataFrame, spans: pl.DataFrame, hist: pl.DataFrame, origins: np.ndarray,
                       horizons=HORIZONS, chunk: int = 5000, features=None) -> tuple[pl.DataFrame, int]:
    """origin_rows in chunks of origins, keeping only what the models need (low RAM, for MIT on free Colab).

    Rows without a log entry are dropped (their count is returned). Kept: t, id_job, p_kW (Float64, for exact end
    sums), the features as Float32 and the labels. Returns (rows, n_dropped_without_log).
    """
    feats = [f for f in (features or FEATURES_JOB + FEATURES_USER) if f != "p_kW"]
    keep = ["t", "id_job", "p_kW"] + feats + [f"y{h}" for h in horizons]
    origins = np.sort(np.asarray(origins, dtype=np.int64))
    out, no_log = [], 0
    n_chunks = max(1, int(np.ceil(len(origins) / chunk)))
    for i in range(n_chunks):
        r = origin_rows(part_dir, jobs, spans, hist, origins[i * chunk:(i + 1) * chunk], horizons)
        no_log += int(r["start_fc"].null_count())
        out.append(r.filter(pl.col("start_fc").is_not_null()).select(keep)
                    .with_columns([pl.col(f).cast(pl.Float32) for f in feats]))
        del r
        if n_chunks > 3 and (i + 1) % max(1, n_chunks // 5) == 0:
            log(f"origin chunks {i + 1}/{n_chunks}, rows so far {sum(o.height for o in out):,}")
    return pl.concat(out), no_log


def site_sums(rows: pl.DataFrame, score: np.ndarray | None, h: int, label: bool = False) -> pl.DataFrame:
    """Per origin: -sum_j w_j p_j(t) in kW with w = score (expected end drop D) or w = y_h (actual end part E)."""
    w = rows[f"y{h}"].to_numpy().astype(float) if label else np.asarray(score, dtype=float)
    return (rows.select("t", "p_kW").with_columns(pl.Series("w", w))
                .group_by("t").agg((-(pl.col("w") * pl.col("p_kW")).sum()).alias("v")).sort("t"))


def self_test(verbose: bool = True) -> None:
    import os
    import tempfile
    g0 = 1_600_000_020 // 60 * 60
    jobs = pl.DataFrame({"id_job": ["a", "b", "c"], "id_user": ["u", "u", "v"],
                         "submit_fc": [g0 - 600, g0, g0], "start_fc": [g0, g0 + 600, g0 + 60],
                         "end_fc": [g0 + 300, g0 + 1800, g0 + 1200], "limit_s": [600, 1800, 3600],
                         "n_nodes": [1, 2, 1], "n_gpu": [4, 8, 4], "at_deadline": [False, True, False]})
    rows = []
    for j, (s, e, p) in {"a": (0, 4, 1000.0), "b": (10, 29, 2000.0), "c": (1, 19, 500.0)}.items():
        for k in range(s, e + 1):
            rows.append({"id_job": j, "minute_epoch": g0 + 60 * k, "P_W": p + (100.0 * k if j == "c" else 0.0),
                         "n_streams": 1})
    with tempfile.TemporaryDirectory() as tmp:
        # job b's power is split over two files (as when a job's streams fall into two MIT batches)
        full = pl.DataFrame(rows)
        rest = full.filter(pl.col("id_job") != "b")
        b_half = full.filter(pl.col("id_job") == "b").with_columns(pl.col("P_W") / 2)
        pl.concat([rest, b_half]).write_parquet(Path(tmp) / "jobmin_0000.parquet")
        b_half.write_parquet(Path(tmp) / "jobmin_0001.parquet")
        spans = job_spans(tmp)
        assert spans.filter(pl.col("id_job") == "b")["m1"][0] == g0 + 60 * 29
        hist = user_history(jobs)
        org = g0 + 60 * np.arange(0, 30)
        r = origin_rows(tmp, jobs, spans, hist, org)
        # job b at t = minute 12: user u's job a ended at g0 + 300 < now -> one previous job, log runtime log1p(5)
        b = r.filter((pl.col("id_job") == "b") & (pl.col("t") == g0 + 60 * 12))
        assert b["u_n_prev"][0] == 1 and abs(b["u_mean_log_rt"][0] - np.log1p(5.0)) < 1e-12
        assert abs(b["elapsed_min"][0] - 3.0) < 1e-12 and abs(b["remain_min"][0] - 27.0) < 1e-12
        assert abs(b["p_kW"][0] - 2.0) < 1e-12 and abs(b["dp5_kW"][0]) < 1e-12   # summed over both files
        assert r.group_by("t", "id_job").len()["len"].max() == 1
        # job a at t = minute 2: no previous job of user u yet
        a = r.filter((pl.col("id_job") == "a") & (pl.col("t") == g0 + 120))
        assert a["u_n_prev"][0] == 0 and a["u_mean_log_rt"].null_count() == 1
        # labels: job a's last minute is 4 -> y1 at t = 3 is 0 (minute 4 still running), at t = 4 is 1
        y = {int((t - g0) // 60): v for t, v in zip(r.filter(pl.col("id_job") == "a")["t"], r.filter(pl.col("id_job") == "a")["y1"])}
        assert y[3] == 0 and y[4] == 1 and y[0] == 0
        y5 = dict(zip(((r.filter(pl.col("id_job") == "a")["t"] - g0) // 60).to_list(), r.filter(pl.col("id_job") == "a")["y5"].to_list()))
        assert y5[0] == 1 and y5[4] == 1
        # dp5: job c at minute 10 vs minute 5: +500 W
        c = r.filter((pl.col("id_job") == "c") & (pl.col("t") == g0 + 600))
        assert abs(c["dp5_kW"][0] - 0.5) < 1e-12
        # E_h equals the drop of the series from ends: at t = 4, h = 1, job a ends -> E = -1 kW
        E = site_sums(r, None, 1, label=True)
        assert abs(E.filter(pl.col("t") == g0 + 240)["v"][0] + 1.0) < 1e-12
        # chunked low-memory version gives the same rows (chunk of 7 origins splits jobs across chunks)
        lm, n_no = origin_rows_lowmem(tmp, jobs, spans, hist, org, chunk=7)
        ref = r.filter(pl.col("start_fc").is_not_null()).select(lm.columns)
        assert n_no == r["start_fc"].null_count() and lm.height == ref.height
        assert lm["t"].to_list() == ref["t"].to_list() and lm["id_job"].to_list() == ref["id_job"].to_list()
        for c in lm.columns[2:]:
            a, b = lm[c].cast(pl.Float64).to_numpy(), ref[c].cast(pl.Float64).to_numpy()
            assert np.allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True), c
        assert lm["p_kW"].dtype == pl.Float64 and lm["elapsed_min"].dtype == pl.Float32
        del os
    if verbose:
        print("job_runtime self_test passed: spans, user history strictly before now, elapsed/remaining, labels, "
              "5-minute power change, end sums")
