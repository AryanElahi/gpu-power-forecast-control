"""summit.py: adapter for ClusterWise (OLCF Summit, 10-s node telemetry; Hugging Face MachaParfait/ClusterWise).

Notebook 39 reduces each daily raw file (~1.6 GB, ~40 M rows: one row per node per 10 s) once, row group by row
group, into small per-day tables; notebook 40 turns them into the same per-job minute streams as PM100
(`pm100.as_streams` / `pm100.run_pass2`), so `ramp_atlas.decompose` and `job_ramps` are reused unchanged.

Definitions (node AC input = ps0_input_power + ps1_input_power, what the grid sees; GPU = sum of the six GPUs):
    site10:  per 10-s timestamp: node rows, busy rows, AC / GPU / CPU sums (W), idle AC, null counts
    jobmin:  per job (allocation_id > 0) and minute: P_W = sum of the job's 10-s node AC samples * 10 / 60 (energy
             average, W), G_W likewise for GPU, rows (node samples)
    idlemin: the same for idle nodes (allocation_id = 0) as one stream "idle"
    jobinfo: per job and day: begin / end (epoch s), first / last seen, max nodes (rows in a full minute / 6)
A minute is valid if all six of its 10-s timestamps exist with at least `min_node_frac` of the month segment's median node count
(days when only part of the machine reports, e.g. 2021-08-24..31 with 1,170-2,034 of 4,626 nodes, become invalid).
ClusterWise has no submit time, time limit, end state or user: in the atlas all starts are `start_new` and all ends
`end_other`; the notebook reports them as "start" / "end". Timestamps are naive (time zone not stated) and are used as
given, as epoch seconds.

Only numpy, polars and pyarrow are needed (Colab or Mac).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

try:
    from . import ramp_atlas as ra
except ImportError:
    import ramp_atlas as ra

STEP_S = 10
GPU_COLS = [f"p{p}_gpu{g}_power" for p in (0, 1) for g in (0, 1, 2)]
CPU_COLS = ["p0_power", "p1_power"]
AC_COLS = ["ps0_input_power", "ps1_input_power"]
READ_COLS = ["timestamp", "hostname", "allocation_id", "job_begin_time", "job_end_time"] + GPU_COLS + CPU_COLS + AC_COLS
SEGMENTS = {"202001": "train", "202008": "train", "202102": "train", "202108": "val", "202201": "test"}
IDLE = "idle"


def log(msg: str) -> None:
    ra.log(msg)


# ----------------------------------------------------------------------------- reduction of one raw file
def _epoch_s(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Datetime("ms")).dt.epoch("ms") // 1000


def _batch(tb: pl.DataFrame) -> dict:
    """Partial (additive) aggregates of one batch of raw rows."""
    tb = tb.with_columns(pl.col(GPU_COLS + CPU_COLS + AC_COLS).cast(pl.Float64))
    d = tb.select(_epoch_s("timestamp").alias("ts"), pl.col("allocation_id").fill_null(0).alias("alloc"),
                  _epoch_s("job_begin_time").alias("begin"), _epoch_s("job_end_time").alias("end"),
                  pl.sum_horizontal(AC_COLS).alias("ac"), pl.sum_horizontal(GPU_COLS).alias("gpu"),
                  pl.sum_horizontal(CPU_COLS).alias("cpu"),
                  pl.any_horizontal(pl.col(GPU_COLS).is_null()).alias("gnull"),
                  pl.any_horizontal(pl.col(AC_COLS).is_null()).alias("anull"))
    d = d.with_columns((pl.col("ts") // 60 * 60).alias("minute_epoch"), (pl.col("alloc") > 0).alias("busy"))
    site = d.group_by("ts").agg(pl.len().alias("n_rows"), pl.col("busy").sum().alias("n_busy"),
                                pl.col("ac").sum().alias("ac_W"), pl.col("gpu").sum().alias("gpu_W"),
                                pl.col("cpu").sum().alias("cpu_W"),
                                pl.col("ac").filter(~pl.col("busy")).sum().alias("ac_idle_W"),
                                pl.col("gnull").sum().alias("n_gpu_null"), pl.col("anull").sum().alias("n_ac_null"))
    b = d.filter(pl.col("busy"))
    jm = b.group_by("alloc", "minute_epoch").agg(pl.col("ac").sum().alias("ac"), pl.col("gpu").sum().alias("gpu"),
                                                 pl.len().alias("rows"))
    im = d.filter(~pl.col("busy")).group_by("minute_epoch").agg(pl.col("ac").sum().alias("ac"),
                                                                 pl.col("gpu").sum().alias("gpu"), pl.len().alias("rows"))
    ji = b.group_by("alloc").agg(pl.col("begin").min(), pl.col("end").max(), pl.col("ts").min().alias("first_ts"),
                                 pl.col("ts").max().alias("last_ts"))
    return {"site": site, "jm": jm, "im": im, "ji": ji}


def reduce_file(path, batch_rows: int = 1_048_576) -> dict | None:
    """Reduce one daily raw parquet file. Returns {"site10", "jobmin", "idlemin", "jobinfo"} (polars frames), or None
    for an empty file (ClusterWise 202008/20200817.parquet has 0 rows and no job columns)."""
    pf = pq.ParquetFile(str(path))
    if pf.metadata.num_rows == 0:
        return None
    have = set(pf.schema_arrow.names)
    missing = [c for c in READ_COLS if c not in have]
    assert not missing, f"columns missing in {path}: {missing}"
    parts = {"site": [], "jm": [], "im": [], "ji": []}
    for rb in pf.iter_batches(batch_size=batch_rows, columns=READ_COLS):
        p = _batch(pl.from_arrow(rb))
        for k in parts:
            parts[k].append(p[k])
    site = (pl.concat(parts["site"]).group_by("ts").agg(pl.all().sum()).sort("ts"))
    jm = (pl.concat(parts["jm"]).group_by("alloc", "minute_epoch").agg(pl.all().sum())
            .select(pl.col("alloc").cast(pl.Utf8).alias("id_job"), "minute_epoch",
                    (pl.col("ac") * STEP_S / 60.0).alias("P_W"), (pl.col("gpu") * STEP_S / 60.0).alias("G_W"),
                    pl.col("rows").cast(pl.Int32))
            .sort("id_job", "minute_epoch"))
    im = (pl.concat(parts["im"]).group_by("minute_epoch").agg(pl.all().sum())
            .select(pl.lit(IDLE).alias("id_job"), "minute_epoch", (pl.col("ac") * STEP_S / 60.0).alias("P_W"),
                    (pl.col("gpu") * STEP_S / 60.0).alias("G_W"), pl.col("rows").cast(pl.Int32))
            .sort("minute_epoch"))
    nodes = jm.group_by("id_job").agg((pl.col("rows").max() / (60 // STEP_S)).ceil().cast(pl.Int32).alias("n_nodes"))
    ji = (pl.concat(parts["ji"]).group_by("alloc").agg(pl.col("begin").min(), pl.col("end").max(),
                                                       pl.col("first_ts").min(), pl.col("last_ts").max())
            .select(pl.col("alloc").cast(pl.Utf8).alias("id_job"), "begin", "end", "first_ts", "last_ts")
            .join(nodes, on="id_job", how="left").sort("id_job"))
    return {"site10": site, "jobmin": jm, "idlemin": im, "jobinfo": ji}


def host_bucket(hosts, n_buckets: int) -> dict:
    """Stable bucket of each hostname (crc32 mod n; the same in every Python / polars version)."""
    import zlib
    return {h: zlib.crc32(str(h).encode()) % n_buckets for h in hosts}


def reduce_buckets(path, n_buckets: int = 64, batch_rows: int = 1_048_576) -> pl.DataFrame | None:
    """10-s node AC / GPU sums per host bucket (sub-sites of any size = unions of buckets). None for an empty file.
    Columns: ts, bucket, n_rows, ac_W, gpu_W."""
    pf = pq.ParquetFile(str(path))
    if pf.metadata.num_rows == 0:
        return None
    cols = ["timestamp", "hostname"] + GPU_COLS + AC_COLS
    missing = [c for c in cols if c not in set(pf.schema_arrow.names)]
    assert not missing, f"columns missing in {path}: {missing}"
    cache, parts = {}, []
    for rb in pf.iter_batches(batch_size=batch_rows, columns=cols):
        tb = pl.from_arrow(rb)
        new = [h for h in tb["hostname"].unique().to_list() if h not in cache]
        cache.update(host_bucket(new, n_buckets))
        hb = pl.DataFrame({"hostname": list(cache), "bucket": list(cache.values())},
                          schema={"hostname": tb.schema["hostname"], "bucket": pl.Int16})
        d = (tb.with_columns(pl.col(GPU_COLS + AC_COLS).cast(pl.Float64)).join(hb, on="hostname", how="left")
               .select(_epoch_s("timestamp").alias("ts"), "bucket", pl.sum_horizontal(AC_COLS).alias("ac_W"),
                       pl.sum_horizontal(GPU_COLS).alias("gpu_W")))
        parts.append(d.group_by("ts", "bucket").agg(pl.len().alias("n_rows"), pl.col("ac_W").sum(), pl.col("gpu_W").sum()))
    return (pl.concat(parts).group_by("ts", "bucket").agg(pl.all().sum())
              .with_columns(pl.col("n_rows").cast(pl.Int32)).sort("ts", "bucket"))


def write_buckets(df: pl.DataFrame | None, out_dir, day: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if df is not None:
        tmp = out_dir / f"buckets_{day}.parquet.tmp"
        df.write_parquet(tmp)
        os.replace(tmp, out_dir / f"buckets_{day}.parquet")
    (out_dir / f"done_{day}.txt").write_text(("empty " if df is None else "") + time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))


def subsite_series(bucket_dir, groups: dict, days, min_node_frac: float = 0.98):
    """Regular 10-s grid over the given days and one series per sub-site (a sub-site = a list of buckets).
    Returns T0 (epoch s), n_steps, {name: (P_W, G_W, valid)}. Valid: the step exists and the sub-site's node rows are
    >= min_node_frac of their month segment's median (as site_minutes)."""
    fs = [Path(bucket_dir) / f"buckets_{d}.parquet" for d in days]
    B = pl.concat([pl.read_parquet(f) for f in fs if f.exists()])
    T0 = int(B["ts"].min())
    n = int((B["ts"].max() - T0) // STEP_S) + 1
    out = {}
    for name, bl in groups.items():
        g = (B.filter(pl.col("bucket").is_in(list(bl))).group_by("ts")
              .agg(pl.col("n_rows").sum(), pl.col("ac_W").sum(), pl.col("gpu_W").sum())
              .with_columns(pl.from_epoch("ts").dt.strftime("%Y%m").alias("seg")))
        med = g.group_by("seg").agg(pl.col("n_rows").median().alias("med"))
        g = g.join(med, on="seg").with_columns((pl.col("n_rows") >= min_node_frac * pl.col("med")).alias("ok"))
        i = ((g["ts"] - T0) // STEP_S).to_numpy()
        P, G, V = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        P[i], G[i], V[i] = g["ac_W"].to_numpy(), g["gpu_W"].to_numpy(), g["ok"].to_numpy()
        out[name] = (P, G, V)
    return T0, n, out


def write_day(red: dict | None, out_dir, day: str) -> None:
    """Write the reduced tables of one day atomically (the marker file goes last). red = None (empty raw file): only
    the marker, with the word "empty", so the day counts as done and has no tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if red is None:
        (out_dir / f"done_{day}.txt").write_text("empty " + time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
        return
    for k, d in red.items():
        tmp = out_dir / f"{k}_{day}.parquet.tmp"
        d.write_parquet(tmp)
        os.replace(tmp, out_dir / f"{k}_{day}.parquet")
    (out_dir / f"done_{day}.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))


def days_done(out_dir) -> list[str]:
    return sorted(p.stem.split("_")[1] for p in Path(out_dir).glob("done_*.txt"))


def days_empty(out_dir) -> list[str]:
    return sorted(p.stem.split("_")[1] for p in Path(out_dir).glob("done_*.txt") if p.read_text().startswith("empty"))


# ----------------------------------------------------------------------------- jobs, parts, site arrays
def load_jobs(day_dir, days=None) -> pl.DataFrame:
    """Job table in the conventions of pm100.load_jobs / ramp_atlas (fields ClusterWise lacks are filled neutrally)."""
    ji = pl.concat([pl.read_parquet(f) for f in sorted(Path(day_dir).glob("jobinfo_*.parquet"))
                    if days is None or f.stem.split("_")[1] in set(days)])
    j = ji.group_by("id_job").agg(pl.col("begin").min(), pl.col("end").max(), pl.col("first_ts").min(),
                                  pl.col("last_ts").max(), pl.col("n_nodes").max())
    start = pl.coalesce("begin", "first_ts")
    end = pl.coalesce("end", pl.col("last_ts") + STEP_S)
    return (j.with_columns(start.alias("start_fc"), end.alias("end_fc"))
              .with_columns(pl.lit("na").alias("id_user"), pl.col("start_fc").alias("submit_fc"),
                            pl.lit(None, dtype=pl.Int64).alias("limit_s"), (6 * pl.col("n_nodes")).alias("n_gpu"),
                            pl.lit(0, dtype=pl.Int64).alias("state"), pl.lit("unknown").alias("state_name"),
                            pl.lit(False).alias("at_deadline"), pl.lit(ra.CI["end_other"], dtype=pl.Int8).alias("endcat"),
                            pl.lit(0).alias("n_samples"), pl.lit(False).alias("gappy"),
                            ((pl.col("end_fc") - pl.col("start_fc")) / 3600.0).alias("duration_h"),
                            pl.lit(False).alias("unlimited"))
              .select("id_job", "id_user", "submit_fc", "start_fc", "end_fc", "limit_s", "n_nodes", "n_gpu", "state",
                      "state_name", "at_deadline", "endcat", "n_samples", "gappy", "duration_h", "unlimited",
                      "first_ts", "last_ts")
              .sort("start_fc"))


def build_parts(day_dir, part_dir, idle_dir, n_parts: int = 16, days=None) -> None:
    """Regroup the daily job minutes into parts holding complete jobs (jobmin_KKKK.parquet, pm100 format: id_job,
    minute_epoch, P_W, n_streams), and the idle stream into idle_dir (resumable)."""
    part_dir, idle_dir = Path(part_dir), Path(idle_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    idle_dir.mkdir(parents=True, exist_ok=True)
    keep = (lambda f: True) if days is None else (lambda f: f.stem.split("_")[1] in set(days))
    files = [f for f in sorted(Path(day_dir).glob("jobmin_*.parquet")) if keep(f)]
    for k in range(n_parts):
        out = part_dir / f"jobmin_{k:04d}.parquet"
        if out.exists():
            continue
        jm = (pl.scan_parquet(files).filter(pl.col("id_job").hash(seed=0) % n_parts == k)
                .select("id_job", "minute_epoch", "P_W", pl.lit(1, dtype=pl.Int32).alias("n_streams"))
                .collect().sort("id_job", "minute_epoch"))
        jm.write_parquet(str(out) + ".tmp")
        os.replace(str(out) + ".tmp", out)
    out = idle_dir / "jobmin_idle.parquet"
    if not out.exists():
        im = (pl.scan_parquet([f for f in sorted(Path(day_dir).glob("idlemin_*.parquet")) if keep(f)])
                .select("id_job", "minute_epoch", "P_W", pl.lit(1, dtype=pl.Int32).alias("n_streams"))
                .collect().sort("minute_epoch"))
        im.write_parquet(str(out) + ".tmp")
        os.replace(str(out) + ".tmp", out)


def idle_job(g0: int) -> pl.DataFrame:
    """One-row job table for the idle-node stream (old, never ending inside the grid)."""
    return pl.DataFrame({"id_job": [IDLE], "submit_fc": [g0 - 86400], "start_fc": [g0 - 86400],
                         "endcat": [ra.CI["end_other"]]}, schema_overrides={"endcat": pl.Int8})


def site10(day_dir, days=None) -> pl.DataFrame:
    fs = [f for f in sorted(Path(day_dir).glob("site10_*.parquet")) if days is None or f.stem.split("_")[1] in set(days)]
    return pl.concat([pl.read_parquet(f).with_columns(pl.lit(f.stem.split("_")[1]).alias("day")) for f in fs]).sort("ts")


def site_minutes(s10: pl.DataFrame, g0: int, n: int, min_node_frac: float = 0.98) -> dict:
    """Minute arrays on the grid g0 + 60 i: P_W (AC, energy average incl. idle), G_W (GPU), valid, n_busy (mean)."""
    s10 = s10.with_columns(pl.col("day").str.slice(0, 6).alias("seg"))
    med = s10.group_by("seg").agg(pl.col("n_rows").median().alias("med"))
    s = s10.join(med, on="seg").with_columns((pl.col("n_rows") >= min_node_frac * pl.col("med")).alias("ok"),
                                             ((pl.col("ts") // 60 * 60 - g0) // 60).alias("i"))
    m = s.group_by("i").agg(pl.len().alias("k"), pl.col("ok").all().alias("ok"), pl.col("ac_W").sum(),
                            pl.col("gpu_W").sum(), pl.col("n_busy").mean())
    m = m.filter((pl.col("i") >= 0) & (pl.col("i") < n))
    i = m["i"].to_numpy()
    P, G, V, B = np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n)
    P[i] = m["ac_W"].to_numpy() * STEP_S / 60.0
    G[i] = m["gpu_W"].to_numpy() * STEP_S / 60.0
    V[i] = (m["k"].to_numpy() == 60 // STEP_S) & m["ok"].to_numpy()
    B[i] = m["n_busy"].to_numpy()
    return {"P_W": P, "G_W": G, "valid": V, "n_busy": B}


def swing_ratio(s10: pl.DataFrame, col: str = "ac_W", q: float = 0.99, min_node_frac: float = 0.98) -> dict:
    """10-s analogue of notebook 37's S1: p99 of the within-minute range of the 10-s series vs p99 of |minute change|
    (both over complete, valid minutes)."""
    s10 = s10.with_columns(pl.col("day").str.slice(0, 6).alias("seg"))
    med = s10.group_by("seg").agg(pl.col("n_rows").median().alias("med"))
    s = s10.join(med, on="seg").with_columns((pl.col("n_rows") >= min_node_frac * pl.col("med")).alias("ok"),
                                             (pl.col("ts") // 60 * 60).alias("m"))
    m = (s.group_by("m").agg(pl.len().alias("k"), pl.col("ok").all().alias("ok"),
                             (pl.col(col).max() - pl.col(col).min()).alias("rng"), pl.col(col).mean().alias("mean"))
           .filter((pl.col("k") == 60 // STEP_S) & pl.col("ok")).sort("m"))
    mm, mean = m["m"].to_numpy(), m["mean"].to_numpy()
    nxt = np.flatnonzero(np.diff(mm) == 60)
    dmin = np.abs(mean[nxt + 1] - mean[nxt])
    rng = m["rng"].to_numpy()
    out = {"minutes": int(len(m)), "p_within_W": float(np.quantile(rng, q)) if len(rng) else np.nan,
           "p_minute_change_W": float(np.quantile(dmin, q)) if len(dmin) else np.nan}
    out["ratio"] = out["p_within_W"] / max(out["p_minute_change_W"], 1e-9)
    return out


# ----------------------------------------------------------------------------- synthetic raw file (tests only)
def make_fake_day(path, day: str, n_nodes: int = 60, seed: int = 0, drop_ts: int = 0) -> None:
    """One synthetic day in the ClusterWise raw layout (all READ_COLS plus a few others). Jobs on groups of nodes with
    plateaus; some jobs cross midnight (same allocation id on the next day if seeds align)."""
    rng = np.random.default_rng(seed)
    t0 = int(np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}T00:00:00", "s").astype(np.int64))
    ts = t0 + STEP_S * np.arange(8640)
    if drop_ts:
        ts = np.delete(ts, rng.choice(len(ts), drop_ts, replace=False))
    alloc = np.zeros((len(ts), n_nodes), np.int64)
    begin = np.full((len(ts), n_nodes), np.nan)
    end = np.full((len(ts), n_nodes), np.nan)
    lvl = np.zeros((len(ts), n_nodes))
    jid = (int(day) - 20_000_000) * 1000
    for g in range(0, n_nodes, 4):
        t = 0
        while t < len(ts):
            dur = int(rng.integers(30, 2000))
            if rng.random() < 0.3:
                t += dur
                continue
            jid += 1
            a, b = t, min(t + dur, len(ts))
            alloc[a:b, g:g + 4] = jid
            begin[a:b, g:g + 4] = ts[a] - 3
            end[a:b, g:g + 4] = ts[min(b, len(ts) - 1)] + 3
            lvl[a:b, g:g + 4] = rng.uniform(150, 300) + (rng.uniform(0, 150) if rng.random() < 0.5 else 0) * ((np.arange(b - a) // 30) % 2)[:, None]
            t = b
    gpu = lvl / 6
    T = np.repeat(ts, n_nodes)
    host = np.tile(np.array([f"a{(k // 18) + 1:02d}n{k % 18 + 1:02d}" for k in range(n_nodes)]), len(ts))
    cols = {"timestamp": (T * 1000).astype("datetime64[ms]"), "hostname": host, "node_state": np.full(T.shape, "Powered On"),
            "allocation_id": alloc.ravel()}
    bt, et = begin.ravel(), end.ravel()
    cols["job_begin_time"] = pl.Series(bt * 1000).fill_nan(None).cast(pl.Int64).cast(pl.Datetime("ms"))
    cols["job_end_time"] = pl.Series(et * 1000).fill_nan(None).cast(pl.Int64).cast(pl.Datetime("ms")).cast(pl.Datetime("ns"))
    for c in GPU_COLS:
        cols[c] = (gpu.ravel() + 30 + rng.normal(0, 2, T.shape)).astype(np.float32)
    for c in CPU_COLS:
        cols[c] = (40 + lvl.ravel() / 8 + rng.normal(0, 1, T.shape)).astype(np.float32)
    for c in AC_COLS:
        cols[c] = (250 + lvl.ravel() * 0.6 + rng.normal(0, 3, T.shape)).astype(np.float32)
    cols["gpu0_core_temp"] = np.full(T.shape, 40.0, np.float32)
    cols["yymmdd"] = np.full(T.shape, day)
    d = pl.DataFrame(cols)
    d = d.with_columns(pl.when(pl.int_range(pl.len()) == 7).then(None).otherwise(pl.col(GPU_COLS[0])).alias(GPU_COLS[0]))
    d.write_parquet(path, row_group_size=200_000)


def self_test(verbose: bool = True) -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "20200101.parquet"
        make_fake_day(raw, "20200101", n_nodes=40, seed=1, drop_ts=3)
        d = pl.read_parquet(raw)
        red = reduce_file(raw, batch_rows=150_000)          # batches cut timestamps and minutes
        s, jm, im, ji = red["site10"], red["jobmin"], red["idlemin"], red["jobinfo"]
        ac = pl.sum_horizontal(pl.col(AC_COLS).cast(pl.Float64))
        # energy conservation: job + idle minutes reproduce the raw AC sum
        tot_raw = float(d.select(ac.sum()).item()) * STEP_S / 60.0
        assert abs(jm["P_W"].sum() + im["P_W"].sum() - tot_raw) < 1e-6 * tot_raw
        assert abs(s["ac_W"].sum() * STEP_S / 60.0 - tot_raw) < 1e-6 * tot_raw
        assert s.height == d["timestamp"].n_unique() and int(s["n_rows"].sum()) == d.height
        assert int(s["n_gpu_null"].sum()) == 1
        # per job: same totals as a direct group-by on the raw rows
        direct = (d.filter(pl.col("allocation_id") > 0).group_by("allocation_id").agg((ac.sum() * STEP_S / 60).alias("E"))
                    .select(pl.col("allocation_id").cast(pl.Utf8).alias("id_job"), "E"))
        cmp = jm.group_by("id_job").agg(pl.col("P_W").sum()).join(direct, on="id_job")
        assert cmp.height == direct.height and float((cmp["P_W"] - cmp["E"]).abs().max()) < 1e-6
        assert ji.height == direct.height and ji["n_nodes"].max() == 4 and ji["begin"].null_count() == 0
        # write two days, jobs table, parts, site arrays
        days = tmp / "days"
        write_day(red, days, "20200101")
        make_fake_day(tmp / "20200102.parquet", "20200102", n_nodes=40, seed=2)
        write_day(reduce_file(tmp / "20200102.parquet"), days, "20200102")
        assert days_done(days) == ["20200101", "20200102"]
        empty = tmp / "20200103.parquet"
        pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Datetime("ms")), "hostname": pl.Series([], dtype=pl.Utf8)}).write_parquet(empty)
        assert reduce_file(empty) is None
        write_day(None, days, "20200103")
        assert days_done(days) == ["20200101", "20200102", "20200103"] and days_empty(days) == ["20200103"]
        jobs = load_jobs(days)
        assert jobs["id_job"].n_unique() == jobs.height and (jobs["end_fc"] >= jobs["start_fc"]).all()
        build_parts(days, tmp / "parts", tmp / "idle", n_parts=3)
        parts = pl.concat([pl.read_parquet(f) for f in sorted((tmp / "parts").glob("jobmin_*.parquet"))])
        assert parts.group_by("id_job").agg(pl.col("minute_epoch").n_unique()).height == jobs.height  # each job in one part
        per_part = [set(pl.read_parquet(f)["id_job"].unique()) for f in sorted((tmp / "parts").glob("jobmin_*.parquet"))]
        assert sum(len(p) for p in per_part) == len(set().union(*per_part))
        s10 = site10(days)
        g0 = int(s10["ts"].min()) // 60 * 60
        n = int((s10["ts"].max() - g0) // 60) + 1
        sm = site_minutes(s10, g0, n)
        idle = pl.read_parquet(tmp / "idle" / "jobmin_idle.parquet")
        i = ((parts["minute_epoch"].to_numpy() - g0) // 60)
        P_parts = np.bincount(i, weights=parts["P_W"].to_numpy(), minlength=n)
        P_parts += np.bincount((idle["minute_epoch"].to_numpy() - g0) // 60, weights=idle["P_W"].to_numpy(), minlength=n)
        assert np.allclose(P_parts, sm["P_W"], rtol=1e-9, atol=1e-6)
        assert (~sm["valid"]).sum() == 3                         # the three minutes with a dropped timestamp
        sr = swing_ratio(s10)
        assert sr["minutes"] > 2000 and sr["ratio"] > 0
        # a day when only part of the machine reports is invalid (segment median, not day median)
        cut = int(s10.filter(pl.col("day") == "20200102")["ts"].min()) + 12 * 3600   # second half of day 2
        part = s10.with_columns(pl.when(pl.col("ts") >= cut).then(pl.col("n_rows") // 4)
                                  .otherwise(pl.col("n_rows")).alias("n_rows"))
        vp = site_minutes(part, g0, n)["valid"]
        d2 = (s10.filter(pl.col("ts") >= cut)["ts"].to_numpy() - g0) // 60
        assert not vp[np.unique(d2)].any() and vp.sum() == sm["valid"].sum() - sm["valid"][np.unique(d2)].sum()
        # host buckets: sums over all buckets = site sums; stable mapping; sub-site series
        bk = reduce_buckets(raw, n_buckets=8, batch_rows=150_000)
        tot = bk.group_by("ts").agg(pl.col("n_rows").sum(), pl.col("ac_W").sum()).sort("ts")
        assert np.array_equal(tot["n_rows"].to_numpy(), s["n_rows"].to_numpy())
        assert np.allclose(tot["ac_W"].to_numpy(), s["ac_W"].to_numpy(), rtol=1e-12)
        assert host_bucket(["node-a"], 8) == host_bucket(["node-a"], 8) and bk["bucket"].n_unique() <= 8
        assert reduce_buckets(empty) is None
        bdir = tmp / "buckets"
        write_buckets(bk, bdir, "20200101"); write_buckets(None, bdir, "20200103")
        assert days_done(bdir) == ["20200101", "20200103"] and days_empty(bdir) == ["20200103"]
        T0b, nb, ser = subsite_series(bdir, {"all": list(range(8)), "half": [0, 1, 2, 3]}, ["20200101"])
        Pa, _, Va = ser["all"]
        ii = ((s["ts"] - T0b) // STEP_S).to_numpy()
        assert np.allclose(Pa[ii], s["ac_W"].to_numpy()) and Va[ii].mean() > 0.99
        assert (ser["half"][0] <= Pa + 1e-9).all() and ser["half"][0].sum() > 0
    if verbose:
        print("summit self_test passed: reduction, energy conservation, jobs, parts, site minutes, validity, swings, host buckets")
