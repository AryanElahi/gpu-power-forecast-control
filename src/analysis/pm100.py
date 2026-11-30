"""pm100.py: adapter for the PM100 dataset (CINECA Marconi100, 2020) to the ramp atlas / job-level analysis.

PM100 (Antici et al. 2023; Zenodo 10.5281/zenodo.8129257) has one row per job with the job's node power as a list
sampled every 20 s (summed over the job's nodes, W). A job therefore plays the role that one GPU stream plays in the MIT
Supercloud analysis, and ramp_atlas.decompose / job_ramps.job_pass are reused unchanged:

    p_j(m) = (sum of the job's samples whose time falls in minute m) * 20 s / 60 s      (W, energy-average power)
    P(m)   = sum_j p_j(m)                                                                 (power of exclusive jobs)

Assumption (timestamps are not stored): sample k of a job is at start_time + 20 k seconds. A full minute holds exactly
3 samples; the first and last minute of a job hold fewer and are weighted by their share of the minute, like the v3
edge weights of the MIT series. Jobs with clearly fewer samples than run_time / 20 ("gappy") are kept with this
assumption, and minutes where gappy jobs carry more than `gappy_max` of the power are marked invalid. Minutes without
any running job are data holes (invalid).

Decision 2026-11-26 (provisional, assistant): on the real data 7.8 % of jobs have more than 3 samples fewer than
run_time / 20, always fewer, often far fewer (median 10 % missing); jobs missing more than 2 % of their samples hold
~14 % of the node-hours. Placing their samples contiguously would create artificial drops, so the notebook EXCLUDES
these jobs ("gappy") from the series: the analysed series is the power of exclusive jobs with complete telemetry.

Time base: UTC epoch seconds everywhere (PM100 times are timezone-aware UTC). Local time (Europe/Rome) is used only for
the hour-of-day features of the telemetry probe.

The ramp label follows the MIT definition: |P(t + h) - P(t)| / L24(t) above the train p95 (p99 for the severe tier),
with L24 the trailing 24-hour mean of valid minutes. Splits are by time: the last 15 % of the period is test, the 15 %
before it validation. The test split is never used here (diagnosis on train + val only).

Only numpy and polars are needed (Colab or Mac).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

try:
    from . import ramp_atlas as ra
except ImportError:
    import ramp_atlas as ra

SAMPLE_S = 20
HORIZONS = (1, 5, 15)
STATE_CODE = {"COMPLETED": 3, "CANCELLED": 4, "FAILED": 5, "TIMEOUT": 6, "NODE_FAIL": 7, "OUT_OF_MEMORY": 11}
META_COLS = ["job_id", "user_id", "submit_time", "start_time", "end_time", "run_time", "time_limit",
             "num_nodes_alloc", "num_gpus_alloc", "job_state"]


def log(msg: str) -> None:
    ra.log(msg)


# ----------------------------------------------------------------------------- jobs
def load_jobs(path, deadline_tol_s: int = 120, gappy_tol: int = 3, gappy_rel: float = 0.02) -> pl.DataFrame:
    """Job table in the conventions of ramp_atlas.load_jobs plus description columns.

    Columns: id_job, id_user (str), submit_fc / start_fc / end_fc (UTC epoch s), limit_s, n_nodes, n_gpu, state (code),
    state_name, at_deadline, endcat (index into ra.CATS), n_samples, gappy, duration_h, unlimited (always False here).
    """
    d = pl.read_parquet(path, columns=META_COLS + ["node_power_consumption"])
    d = (d.with_columns(pl.col("node_power_consumption").list.len().alias("n_samples"))
          .drop("node_power_consumption")
          .with_columns(pl.col("job_id").cast(pl.Utf8).alias("id_job"), pl.col("user_id").cast(pl.Utf8).alias("id_user"),
                        pl.col("submit_time").dt.epoch("s").alias("submit_fc"),
                        pl.col("start_time").dt.epoch("s").alias("start_fc"),
                        pl.col("end_time").dt.epoch("s").alias("end_fc"),
                        pl.when(pl.col("time_limit") > 0).then(pl.col("time_limit") * 60).otherwise(None).alias("limit_s"),
                        pl.col("num_nodes_alloc").alias("n_nodes"), pl.col("num_gpus_alloc").alias("n_gpu"),
                        pl.col("job_state").replace_strict(STATE_CODE, default=0, return_dtype=pl.Int64).alias("state"),
                        pl.col("job_state").alias("state_name")))
    expected = pl.col("run_time") / SAMPLE_S
    at_deadline = ((pl.col("end_fc") - (pl.col("start_fc") + pl.col("limit_s"))).abs() <= deadline_tol_s).fill_null(False)
    st = pl.col("state")
    endcat = (pl.when(at_deadline).then(ra.CI["end_deadline"])
              .when(st == 3).then(ra.CI["end_completed"])
              .when(st == 4).then(ra.CI["end_cancelled"])
              .when(st.is_in([5, 7, 11])).then(ra.CI["end_failed"])
              .otherwise(ra.CI["end_other"]))
    return (d.with_columns(at_deadline.alias("at_deadline"), endcat.cast(pl.Int8).alias("endcat"),
                           (((pl.col("n_samples") - expected).abs() > gappy_tol)
                            & ((pl.col("n_samples") - expected).abs() > gappy_rel * expected)).alias("gappy"),
                           (pl.col("run_time") / 3600.0).alias("duration_h"), pl.lit(False).alias("unlimited"))
             .select("id_job", "id_user", "submit_fc", "start_fc", "end_fc", "limit_s", "n_nodes", "n_gpu", "state",
                     "state_name", "at_deadline", "endcat", "n_samples", "gappy", "duration_h", "unlimited")
             .sort("start_fc"))


# ----------------------------------------------------------------------------- per-job minutes
def job_minutes(power: pl.DataFrame) -> pl.DataFrame:
    """power: id_job, start_fc, pw (list of 20-s samples, W). Returns id_job, minute_epoch, P_W, n_streams.

    P_W is the energy-average power of the job over the minute: sum of samples in the minute * 20 / 60.
    """
    x = (power.with_columns(pl.int_ranges(0, pl.col("pw").list.len()).alias("k"))
              .explode("pw", "k")
              .filter(pl.col("k").is_not_null())
              .with_columns(((pl.col("start_fc") + SAMPLE_S * pl.col("k")) // 60 * 60).alias("minute_epoch")))
    return (x.group_by("id_job", "minute_epoch")
             .agg((pl.col("pw").cast(pl.Float64).fill_null(0.0).sum() * SAMPLE_S / 60.0).alias("P_W"))
             .with_columns(pl.lit(1, dtype=pl.Int32).alias("n_streams"))
             .sort("id_job", "minute_epoch"))


def as_streams(jobmin: pl.DataFrame) -> pl.DataFrame:
    """Job minutes in the stream format of ramp_atlas.decompose / job_ramps.job_pass (one stream per job)."""
    return (jobmin.with_columns(pl.col("P_W").alias("p"), pl.col("id_job").alias("file"),
                                pl.lit(0, dtype=pl.Int64).alias("gpu_index"),
                                pl.col("minute_epoch").min().over("id_job").alias("m0"),
                                pl.col("minute_epoch").max().over("id_job").alias("m1"))
                  .select("id_job", "file", "gpu_index", "minute_epoch", "p", "m0", "m1"))


def build_parts(path, jobs: pl.DataFrame, g0: int, n: int, part_dir, chunk: int = 20000) -> dict:
    """Pass 1 (resumable): per-job minute power in chunks of jobs -> jobmin_KKKK.parquet, and per-minute site arrays.

    Returns {"P_W", "n_jobs", "gappy_W"} arrays of length n on the grid g0 + 60 i.
    """
    part_dir = Path(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    ids = jobs["id_job"].to_list()
    gappy = jobs.filter("gappy").select("id_job")
    nb = (len(ids) + chunk - 1) // chunk
    raw = None
    for k in range(nb):
        out = part_dir / f"jobmin_{k:04d}.parquet"
        if out.exists():
            continue
        if raw is None:
            raw = (pl.read_parquet(path, columns=["job_id", "start_time", "node_power_consumption"])
                     .select(pl.col("job_id").cast(pl.Utf8).alias("id_job"),
                             pl.col("start_time").dt.epoch("s").alias("start_fc"),
                             pl.col("node_power_consumption").alias("pw")))
        t0 = time.time()
        sel = pl.DataFrame({"id_job": ids[k * chunk:(k + 1) * chunk]})
        jm = job_minutes(raw.join(sel, on="id_job", how="semi"))
        jm.write_parquet(str(out) + ".tmp")
        os.replace(str(out) + ".tmp", out)
        log(f"part {k + 1}/{nb}: {sel.height:,} jobs -> {jm.height:,} job-minutes, {time.time() - t0:.0f} s")
    P = np.zeros(n)
    nj = np.zeros(n)
    gW = np.zeros(n)
    for f in sorted(part_dir.glob("jobmin_*.parquet")):
        jm = pl.read_parquet(f).with_columns(((pl.col("minute_epoch") - g0) // 60).alias("i"))
        jm = jm.filter((pl.col("i") >= 0) & (pl.col("i") < n))
        i = jm["i"].to_numpy()
        p = jm["P_W"].to_numpy()
        P += np.bincount(i, weights=p, minlength=n)
        nj += np.bincount(i, minlength=n)
        g = jm.join(gappy, on="id_job", how="semi")
        gW += np.bincount(g["i"].to_numpy(), weights=g["P_W"].to_numpy(), minlength=n)
    return {"P_W": P, "n_jobs": nj, "gappy_W": gW}


# ----------------------------------------------------------------------------- series, splits, labels
def trailing_mean(x: np.ndarray, ok: np.ndarray, w: int, min_count: int) -> np.ndarray:
    """Mean of x over the last w minutes (including the current one) where ok; NaN if fewer than min_count."""
    xs = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    cs = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    k = np.arange(len(x))
    lo = np.maximum(k - w + 1, 0)
    s, c = xs[k + 1] - xs[lo], cs[k + 1] - cs[lo]
    return np.where(c >= min_count, s / np.maximum(c, 1), np.nan)


def build_series(site: dict, g0: int, n_real: int, gappy_max: float = 0.02, val_frac: float = 0.15,
                 test_frac: float = 0.15, horizons=HORIZONS, valid=None, val_start=None, test_start=None,
                 tz: str = "Europe/Rome"):
    """Modelling-style table on the minute grid (first n_real minutes) and the metadata.

    Returns (md, meta). md columns: minute_epoch, minute_local, P_kW, valid, valid60, n_jobs, gappy_share, L24_kW,
    hour_sin, hour_cos and per h: split_h{h}, ramp_h{h}, ramp99_h{h} (null where the origin is not usable).
    Optional (other sites, e.g. Summit): `valid` replaces the job-count / gappy validity, `val_start` / `test_start`
    (epoch s) replace the fractions, `tz` is the zone of the hour features.
    """
    P = site["P_W"][:n_real] / 1000.0
    nj = site["n_jobs"][:n_real]
    gs = np.where(site["P_W"][:n_real] > 0, site["gappy_W"][:n_real] / np.maximum(site["P_W"][:n_real], 1e-9), 0.0)
    valid = (nj > 0) & (gs <= gappy_max) if valid is None else np.asarray(valid[:n_real], dtype=bool)
    valid60 = trailing_mean(valid.astype(float), np.ones(n_real, bool), 60, 60) == 1.0
    L24 = trailing_mean(P, valid, 1440, 720)
    m = g0 + 60 * np.arange(n_real, dtype=np.int64)
    test_start = int(g0 + 60 * int(n_real * (1 - test_frac))) if test_start is None else int(test_start)
    val_start = int(g0 + 60 * int(n_real * (1 - test_frac - val_frac))) if val_start is None else int(val_start)
    cols = {"minute_epoch": m, "P_kW": np.where(valid, P, np.nan), "valid": valid, "valid60": valid60,
            "n_jobs": nj.astype(np.int64), "gappy_share": gs, "L24_kW": L24}
    meta = {"g0": int(g0), "n_minutes": int(n_real), "val_start_epoch": val_start, "test_start_epoch": test_start,
            "gappy_max": gappy_max, "thresholds": {}, "valid_minutes": int(valid.sum())}
    for h in horizons:
        fut_ok = np.zeros(n_real, bool)
        fut_ok[:-h] = valid[h:]
        Pf = np.full(n_real, np.nan)
        Pf[:-h] = P[h:]
        usable = valid & valid60 & fut_ok & np.isfinite(L24)
        rel = np.abs(Pf - P) / L24
        split = np.where(m + 60 * h < val_start, "train",
                         np.where((m >= val_start) & (m + 60 * h < test_start), "val",
                                  np.where(m >= test_start, "test", None)))
        split = np.where(usable, split, None)
        tr = rel[(split == "train")]
        t95, t99 = float(np.quantile(tr, 0.95)), float(np.quantile(tr, 0.99))
        lab = np.where(split != None, (rel > t95).astype(float), np.nan)  # noqa: E711
        lab99 = np.where(split != None, (rel > t99).astype(float), np.nan)  # noqa: E711
        cols[f"split_h{h}"] = split
        cols[f"ramp_h{h}"] = lab
        cols[f"ramp99_h{h}"] = lab99
        meta["thresholds"][str(h)] = {"rel_p95": t95, "rel_p99": t99, "n_train": int((split == "train").sum()),
                                      "n_val": int((split == "val").sum()), "n_test": int((split == "test").sum())}
    md = pl.DataFrame({k: (pl.Series(k, list(v), dtype=pl.Utf8) if k.startswith("split_") else pl.Series(k, v))
                       for k, v in cols.items()})
    md = md.with_columns(*[pl.col(f"ramp_h{h}").fill_nan(None).cast(pl.Int64) for h in horizons],
                         *[pl.col(f"ramp99_h{h}").fill_nan(None).cast(pl.Int64) for h in horizons],
                         pl.from_epoch("minute_epoch", time_unit="s").dt.replace_time_zone("UTC")
                           .dt.convert_time_zone(tz).alias("minute_local"))
    hour = md["minute_local"].dt.hour().to_numpy() + md["minute_local"].dt.minute().to_numpy() / 60.0
    md = md.with_columns(pl.Series("hour_sin", np.sin(2 * np.pi * hour / 24)),
                         pl.Series("hour_cos", np.cos(2 * np.pi * hour / 24)))
    meta["val_start"] = str(pl.from_epoch(pl.Series([val_start]), time_unit="s")[0])
    meta["test_start"] = str(pl.from_epoch(pl.Series([test_start]), time_unit="s")[0])
    return md, meta


def ramp_masks(md: pl.DataFrame, n: int, horizons=HORIZONS, up_only: bool = False) -> dict:
    """{h: bool [n]} of train + val ramp origins (optionally up-ramps only) on the padded grid."""
    P = md["P_kW"].to_numpy()
    out = {}
    for h in horizons:
        m = np.zeros(n, dtype=bool)
        sel = (md[f"ramp_h{h}"].to_numpy() == 1) & np.isin(md[f"split_h{h}"].to_numpy(), ["train", "val"])
        if up_only:
            fut = np.full(len(P), np.nan)
            fut[:-h] = P[h:]
            sel &= np.nan_to_num(fut - P) > 0
        m[:md.height] = sel
        out[h] = m
    return out


# ----------------------------------------------------------------------------- pass 2
def run_pass2(part_dir, jobs: pl.DataFrame, g0: int, n: int, masks: dict, notice_masks: dict | None = None,
              horizons=HORIZONS, young_s: int = 600):
    """Atlas decomposition (all origins) and per-job contributions (ramp origins) for every part (resumable).

    Returns (C {h: [len(CATS), n]}, TOT [n], NOTICE {h}, missing-job rows). Per-job contributions are written to
    contrib_KKKK.parquet next to the job minutes (read them with job_ramps.combine_contrib).
    """
    import job_ramps as jr
    part_dir = Path(part_dir)
    files = sorted(part_dir.glob("jobmin_*.parquet"))
    for f in files:
        k = f.stem.split("_")[1]
        out_c, out_a = part_dir / f"contrib_{k}.parquet", part_dir / f"atlas_{k}.npz"
        if out_c.exists() and out_a.exists():
            continue
        t0 = time.time()
        st = as_streams(pl.read_parquet(f))
        C, tot, notice, miss = ra.decompose(st, jobs, g0, n, horizons, young_s, notice_masks)
        _, contrib = jr.job_pass(st, jobs, g0, n, horizons, masks, young_s)
        contrib.write_parquet(str(out_c) + ".tmp")
        os.replace(str(out_c) + ".tmp", out_c)
        np.savez_compressed(str(out_a) + ".tmp.npz", total=tot, miss=np.array([miss]),
                            **{f"c{h}": C[h] for h in horizons}, **{f"n{h}": notice[h] for h in horizons})
        os.replace(str(out_a) + ".tmp.npz", out_a)
        log(f"pass 2 {f.stem}: {st.height:,} job-minutes, {contrib.height:,} contribution rows, {time.time() - t0:.0f} s")
    TOT = np.zeros(n)
    C = {h: np.zeros((len(ra.CATS), n)) for h in horizons}
    N = {h: np.zeros(len(ra.NOTICE_BINS_MIN) - 1) for h in horizons}
    miss = 0
    for f in files:
        z = np.load(part_dir / f"atlas_{f.stem.split('_')[1]}.npz")
        TOT += z["total"]
        miss += int(z["miss"][0])
        for h in horizons:
            C[h] += z[f"c{h}"]
            N[h] += z[f"n{h}"]
    return C, TOT, N, miss


# ----------------------------------------------------------------------------- self test
def make_fake(path, n_jobs: int = 300, days: float = 4.0, seed: int = 0) -> None:
    """Small synthetic job table in the PM100 layout (for tests only)."""
    rng = np.random.default_rng(seed)
    g0 = 1_590_000_000
    rows = []
    for j in range(n_jobs):
        st = g0 + int(rng.integers(0, int(days * 86400)))
        dur = int(rng.integers(30, 6 * 3600))
        nodes = int(rng.integers(1, 5))
        ns = dur // SAMPLE_S + (1 if rng.random() < 0.5 else 0)
        if j % 50 == 7:
            ns = max(1, ns - 40)                     # gappy job
        lvl = rng.uniform(500, 1500) * nodes
        pw = (lvl + rng.normal(0, 40, ns) + (300 * nodes) * ((np.arange(ns) // 30) % 2 if j % 11 == 0 else 0))
        limit = int(rng.choice([60, 240, 1440, max(1, int(np.ceil(dur / 60)))]))
        rows.append({"job_id": 10_000 + j, "user_id": 500 + j % 17, "submit_time": st - int(rng.integers(0, 7200)),
                     "start_time": st, "end_time": st + dur, "run_time": dur, "time_limit": limit,
                     "num_nodes_alloc": nodes, "num_gpus_alloc": 4 * nodes,
                     "job_state": str(rng.choice(["COMPLETED", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"])),
                     "node_power_consumption": pw.astype(np.int32).tolist()})
    d = pl.DataFrame(rows).with_columns(
        *[pl.from_epoch(c, time_unit="s").dt.replace_time_zone("UTC").cast(pl.Datetime("ns", "UTC"))
          for c in ("submit_time", "start_time", "end_time")],
        pl.col("node_power_consumption").cast(pl.List(pl.Int32)))
    d.write_parquet(path)


def self_test(verbose: bool = True) -> None:
    import tempfile
    # energy conservation and alignment of job_minutes
    pw = pl.DataFrame({"id_job": ["a", "b"], "start_fc": [1_000_000_010, 1_000_000_020],
                       "pw": [[600, 600, 600, 600, 600], [300, 300, 300, 300, 300, 300]]},
                      schema_overrides={"pw": pl.List(pl.Int32)})
    jm = job_minutes(pw)
    a = jm.filter(pl.col("id_job") == "a").sort("minute_epoch")
    # energy is conserved: sum over minutes of P_W * 60 s = sum of samples * 20 s
    assert abs(a["P_W"].sum() * 60 - 5 * 600 * SAMPLE_S) < 1e-9
    b = jm.filter(pl.col("id_job") == "b").sort("minute_epoch")
    assert b.height == 2 and np.allclose(b["P_W"].to_numpy(), [300.0, 300.0])   # 1_000_000_020 is a minute boundary: 3 + 3 samples
    assert abs(jm["P_W"].sum() * 60 - (5 * 600 + 6 * 300) * SAMPLE_S) < 1e-9
    m0 = 1_000_000_010 // 60 * 60
    first = a["minute_epoch"][0]
    assert first == m0, (first, m0)
    nfirst = len([k for k in range(5) if (1_000_000_010 + 20 * k) // 60 * 60 == m0])
    assert abs(a["P_W"][0] - 600 * nfirst * 20 / 60) < 1e-9
    # trailing mean
    x = np.arange(10, dtype=float)
    ok = np.ones(10, bool)
    ok[3] = False
    tm = trailing_mean(x, ok, 3, 2)
    assert np.isnan(tm[0]) and tm[1] == 0.5 and tm[4] == 3.0 and tm[5] == 4.5 and tm[6] == 5.0
    # full pipeline on a fake table: decomposition identity and per-job sums
    import job_ramps as jr
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "fake.parquet"
        make_fake(f, n_jobs=120, days=2.0)
        jobs = load_jobs(f)
        g0 = int(jobs["start_fc"].min()) // 60 * 60
        n = int((jobs["end_fc"].max() - g0) // 60) + 20
        site = build_parts(f, jobs, g0, n, Path(tmp) / "parts", chunk=37)
        md, meta = build_series(site, g0, n - 15, val_frac=0.2, test_frac=0.2)
        masks = ramp_masks(md, n)
        C, TOT, N, miss = run_pass2(Path(tmp) / "parts", jobs, g0, n, masks)
        assert miss == 0
        assert np.abs(TOT - site["P_W"]).max() < 1e-6
        for h in HORIZONS:
            assert np.abs(C[h].sum(axis=0)[:n - h] - (TOT[h:] - TOT[:-h])).max() < 1e-6
        co = jr.combine_contrib(Path(tmp) / "parts")
        for h in HORIZONS:
            s = co.filter(pl.col("h") == h).group_by("i", "cat").agg(pl.col("W").sum())
            M = np.zeros((len(ra.CATS), n))
            M[s["cat"].to_numpy(), s["i"].to_numpy()] = s["W"].to_numpy()
            assert np.abs(M[:, masks[h]] - C[h][:, masks[h]]).max() < 1e-6
        assert jobs["gappy"].sum() >= 1 and set(jobs["endcat"].unique().to_list()) <= set(range(len(ra.CATS)))
        assert md.filter(pl.col("ramp_h5") == 1).height > 0 and meta["thresholds"]["5"]["rel_p95"] > 0
        assert md.schema["split_h5"] == pl.Utf8
        md.write_parquet(Path(tmp) / "md.parquet")
    if verbose:
        print("pm100 self_test passed: minute energy conservation and alignment, trailing mean, chunked pipeline "
              "(site total, atlas identity h = 1, 5, 15, per-job sums at ramp origins), gappy flags, labels")
