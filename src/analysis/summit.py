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


# ----------------------------------------------------------------------------- per-job 10-s steps (job-mix test)
OLCF_CLASSES = {"C5": (1, 45), "C4": (46, 91), "C3": (92, 921), "C12": (922, 10**6)}


def reduce_jobsteps(path, carry_in: pl.DataFrame | None = None, batch_rows: int = 1_048_576) -> dict | None:
    """Per day: "jobsteps" (ts, alloc, n, ac_W, gpu_W) for busy nodes per 10-s step and job, "steps" (ts, n_rows,
    n_idle, ac_W, ac_idle_W, gpu_idle_W, carried_in) and "carry" (hostname, alloc at the day's last step).

    ClusterWise cuts jobs at midnight: a job still running at 23:59:50 gets job_end_time 23:59:50 and its nodes show
    allocation_id 0 on the next day (checked on 2021-08-01/02: 4,611 of 4,626 nodes). With carry_in (the previous
    day's "carry"), a node keeps its previous job until its first own allocation of the day. A node whose carried job
    really ended earlier then counts with idle-level power, i.e. ~0 above the idle mean. None for an empty file."""
    pf = pq.ParquetFile(str(path))
    if pf.metadata.num_rows == 0:
        return None
    cols = ["timestamp", "hostname", "allocation_id"] + GPU_COLS + AC_COLS
    missing = [c for c in cols if c not in set(pf.schema_arrow.names)]
    assert not missing, f"columns missing in {path}: {missing}"
    # pass 1: first own allocation of each host in the day, and its last state
    fb, lst = [], []
    for rb in pf.iter_batches(batch_size=batch_rows, columns=["timestamp", "hostname", "allocation_id"]):
        d = pl.from_arrow(rb).select(_epoch_s("timestamp").alias("ts"), pl.col("hostname").cast(pl.Utf8),
                                     pl.col("allocation_id").fill_null(0).cast(pl.Int64).alias("alloc"))
        fb.append(d.filter(pl.col("alloc") > 0).group_by("hostname").agg(pl.col("ts").min().alias("first_busy")))
        lst.append(d.sort("ts").group_by("hostname").agg(pl.col("ts").last(), pl.col("alloc").last()))
    first = pl.concat(fb).group_by("hostname").agg(pl.col("first_busy").min()) if fb else pl.DataFrame(
        schema={"hostname": pl.Utf8, "first_busy": pl.Int64})
    last = pl.concat(lst).sort("ts").group_by("hostname").agg(pl.col("alloc").last())
    car = (carry_in.select(pl.col("hostname").cast(pl.Utf8), pl.col("alloc").alias("carried"))
           if carry_in is not None else pl.DataFrame(schema={"hostname": pl.Utf8, "carried": pl.Int64}))
    hostinfo = car.join(first, on="hostname", how="full", coalesce=True)
    js, st = [], []
    for rb in pf.iter_batches(batch_size=batch_rows, columns=cols):
        tb = pl.from_arrow(rb).with_columns(pl.col(GPU_COLS + AC_COLS).cast(pl.Float64), pl.col("hostname").cast(pl.Utf8))
        d = (tb.join(hostinfo, on="hostname", how="left")
               .select(_epoch_s("timestamp").alias("ts"), "carried", "first_busy",
                       pl.col("allocation_id").fill_null(0).cast(pl.Int64).alias("own"),
                       pl.sum_horizontal(AC_COLS).alias("ac"), pl.sum_horizontal(GPU_COLS).alias("gpu")))
        before = pl.col("first_busy").is_null() | (pl.col("ts") < pl.col("first_busy"))
        d = d.with_columns(pl.when((pl.col("own") == 0) & before & pl.col("carried").fill_null(0).gt(0))
                             .then(pl.col("carried")).otherwise(pl.col("own")).alias("alloc"))
        js.append(d.filter(pl.col("alloc") > 0).group_by("ts", "alloc")
                   .agg(pl.len().alias("n"), pl.col("ac").sum().alias("ac_W"), pl.col("gpu").sum().alias("gpu_W")))
        idle = pl.col("alloc") == 0
        st.append(d.group_by("ts").agg(pl.len().alias("n_rows"), idle.sum().alias("n_idle"), pl.col("ac").sum().alias("ac_W"),
                                       pl.col("ac").filter(idle).sum().alias("ac_idle_W"),
                                       pl.col("gpu").filter(idle).sum().alias("gpu_idle_W")))
    jobsteps = (pl.concat(js).group_by("ts", "alloc").agg(pl.all().sum())
                  .with_columns(pl.col("n").cast(pl.Int32)).sort("ts", "alloc"))
    steps = (pl.concat(st).group_by("ts").agg(pl.all().sum())
               .with_columns(pl.col("n_rows").cast(pl.Int32), pl.col("n_idle").cast(pl.Int32),
                             pl.lit(carry_in is not None).alias("carried_in")).sort("ts"))
    # state at the day's end: own allocation, or the carried one if the host never had its own
    carry = (last.join(hostinfo, on="hostname", how="left")
                 .select("hostname", pl.when((pl.col("alloc") == 0) & pl.col("first_busy").is_null())
                                       .then(pl.col("carried").fill_null(0)).otherwise(pl.col("alloc")).alias("alloc"))
                 .sort("hostname"))
    return {"jobsteps": jobsteps, "steps": steps, "carry": carry}


def read_carry(js_dir, day: str) -> pl.DataFrame | None:
    """The previous calendar day's carry table, or None (first day of a segment, or previous day missing / empty)."""
    prev = (np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}") - np.timedelta64(1, "D")).astype(str).replace("-", "")
    f = Path(js_dir) / f"carry_{prev}.parquet"
    return pl.read_parquet(f) if f.exists() else None


def job_sizes(js_dir, days) -> pl.DataFrame:
    """Size of each job = the most nodes it holds in one 10-s step (its allocation), over the given days."""
    fs = [Path(js_dir) / f"jobsteps_{d}.parquet" for d in days]
    return (pl.scan_parquet([f for f in fs if f.exists()]).group_by("alloc").agg(pl.col("n").max().alias("size"))
              .collect().sort("alloc"))


def job_sets(sizes: pl.DataFrame, classes: dict = None, n_random: int | None = None, reps: int = 8) -> dict:
    """{name: array of job ids}: one set per size class, plus random job sets ("R<M>_r", crc32(job id) mod M = r)."""
    import zlib
    classes = OLCF_CLASSES if classes is None else classes
    a, s = sizes["alloc"].to_numpy(), sizes["size"].to_numpy()
    out = {k: a[(s >= lo) & (s <= hi)] for k, (lo, hi) in classes.items()}
    if n_random:
        h = np.array([zlib.crc32(str(int(x)).encode()) % n_random for x in a])
        for r in range(min(n_random, reps)):
            out[f"R{n_random}_{r}"] = a[h == r]
    return out


def jobset_series(js_dir, sets: dict, days, min_node_frac: float = 0.98, min_idle: int = 200):
    """Regular 10-s grid and, per job set, the AC (and GPU) power above the idle level:
    P_S(t) = sum of the set's node AC - n_S(t) * idle_seg. idle_seg is one constant per month segment (median over
    steps with >= min_idle idle nodes of the mean idle-node AC): a per-step mean over few idle nodes would put its
    noise, times thousands of busy nodes, into every series. Returns T0, n, {name: (P_W, G_W, valid, nodes)}, the
    valid mask (node rows >= min_node_frac of the segment median, previous day carried in) and {seg: idle W}."""
    fs = [(Path(js_dir) / f"jobsteps_{d}.parquet", Path(js_dir) / f"steps_{d}.parquet") for d in days]
    fs = [f for f in fs if f[0].exists()]
    S = pl.concat([pl.read_parquet(f[1]) for f in fs]).sort("ts")
    S = S.with_columns(pl.from_epoch("ts").dt.strftime("%Y%m").alias("seg"))
    many = pl.col("n_idle") >= min_idle
    lev = (S.filter(many).group_by("seg").agg((pl.col("ac_idle_W") / pl.col("n_idle")).median().alias("ia"),
                                              (pl.col("gpu_idle_W") / pl.col("n_idle")).median().alias("ig")))
    S = S.join(lev, on="seg", how="left")
    med = S.group_by("seg").agg(pl.col("n_rows").median().alias("med"))
    # valid: whole machine reports, and jobs running at the day's start are known (previous day carried in)
    S = S.join(med, on="seg").with_columns(((pl.col("n_rows") >= min_node_frac * pl.col("med")) & pl.col("carried_in"))
                                           .alias("ok")).sort("ts")
    T0 = int(S["ts"].min())
    n = int((S["ts"].max() - T0) // STEP_S) + 1
    si = ((S["ts"] - T0) // STEP_S).to_numpy()
    ia, ig = np.zeros(n), np.zeros(n)
    ia[si], ig[si] = S["ia"].fill_null(0).to_numpy(), S["ig"].fill_null(0).to_numpy()
    V = np.zeros(n, bool)
    V[si] = S["ok"].to_numpy() & S["ia"].is_not_null().to_numpy()
    J = pl.concat([pl.read_parquet(f[0]) for f in fs])
    out = {}
    for name, ids in sets.items():
        g = J.filter(pl.col("alloc").is_in(pl.Series(ids, dtype=pl.Int64))).group_by("ts").agg(
            pl.col("n").sum(), pl.col("ac_W").sum(), pl.col("gpu_W").sum())
        i = ((g["ts"] - T0) // STEP_S).to_numpy()
        P, G, N = np.zeros(n), np.zeros(n), np.zeros(n)
        P[i], G[i], N[i] = g["ac_W"].to_numpy(), g["gpu_W"].to_numpy(), g["n"].to_numpy()
        out[name] = (P - N * ia, G - N * ig, V.copy(), N)
    return T0, n, out, V, dict(zip(lev["seg"].to_list(), lev["ia"].to_list()))


# ----------------------------------------------------------------------------- carried jobs: end rule (plan summit-carried-rerun)
MAX_WALLTIME_S = 24 * 3600          # Summit's longest walltime (bins 1-2); a carried job cannot run longer


def _day_start(day: str) -> int:
    return int(np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}T00:00:00", "s").astype(np.int64))


def segment_idle(js_dir, days, min_idle: int = 200) -> dict:
    """{segment: idle W per node}: median over steps with >= min_idle idle nodes of the mean idle-node AC (as nb 48)."""
    fs = [Path(js_dir) / f"steps_{d}.parquet" for d in days]
    S = pl.concat([pl.read_parquet(f) for f in fs if f.exists()])
    lev = (S.filter(pl.col("n_idle") >= min_idle)
             .with_columns(pl.from_epoch("ts").dt.strftime("%Y%m").alias("seg"))
             .group_by("seg").agg((pl.col("ac_idle_W") / pl.col("n_idle")).median().alias("ia")))
    return dict(zip(lev["seg"].to_list(), lev["ia"].to_list()))


def carried_ids(js_dir, day: str) -> set:
    """Jobs running at the previous day's end, carried into this day (empty without a carry table)."""
    c = read_carry(js_dir, day)
    return set() if c is None else set(c.filter(pl.col("alloc") > 0)["alloc"].unique().to_list())


def _low_runs(J: pl.DataFrame, thr: float) -> pl.DataFrame:
    """Per job (rows sorted by alloc, ts): runs of consecutive steps with AC per node <= thr.
    Columns: alloc, run, low, len, first_ts, is_last (the job's final run)."""
    J = J.sort("alloc", "ts").with_columns(((pl.col("ac_W") / pl.col("n")) <= thr).alias("low"))
    J = J.with_columns((pl.col("low") != pl.col("low").shift(1).over("alloc")).fill_null(True).alias("brk"))   # no nested windows
    J = J.with_columns(pl.col("brk").cast(pl.Int64).cum_sum().over("alloc").alias("run")).drop("brk")
    R = J.group_by("alloc", "run").agg(pl.col("low").first(), pl.len().alias("len"), pl.col("ts").min().alias("first_ts"))
    last = R.group_by("alloc").agg(pl.col("run").max().alias("lastrun"))
    return R.join(last, on="alloc").with_columns((pl.col("run") == pl.col("lastrun")).alias("is_last")).drop("lastrun")


def calibrate_end_rule(js_dir, days, idle: dict, deltas=(50, 100, 150, 200), ks=(3, 6, 12),
                       min_dur_s: int = 3600, skip_s: int = 300) -> pl.DataFrame:
    """Calibration of the end rule on UNCUT jobs (begin and end inside one day, true last step known): jobs not carried
    in, not running at the day's last step, running >= min_dur_s; their first skip_s (start-up) is ignored.
    C0a false early end: a run of >= k steps at <= idle + delta followed by a step above it (the job resumes).
    C0b visible end: mean AC per node over the job's last 6 steps > idle + delta. One row per (delta, k)."""
    acc = {}
    for d in days:
        f = Path(js_dir) / f"jobsteps_{d}.parquet"
        if not f.exists() or read_carry(js_dir, d) is None:
            continue
        J = pl.read_parquet(f)
        car = carried_ids(js_dir, d)
        span = J.group_by("alloc").agg(pl.col("ts").min().alias("t0"), pl.col("ts").max().alias("t1"))
        tend = int(pl.read_parquet(Path(js_dir) / f"steps_{d}.parquet")["ts"].max())   # the day's last step
        keep = span.filter(~pl.col("alloc").is_in(list(car)) & (pl.col("t1") < tend)
                           & (pl.col("t1") - pl.col("t0") >= min_dur_s))
        J = J.join(keep, on="alloc").filter(pl.col("ts") >= pl.col("t0") + skip_s).drop("t0", "t1")
        if J.height == 0:
            continue
        I = idle.get(d[:6])
        if I is None:
            continue
        tail = (J.sort("alloc", "ts").group_by("alloc").tail(6).group_by("alloc")
                  .agg((pl.col("ac_W").sum() / pl.col("n").sum()).alias("a_end")))
        for dl in deltas:
            R = _low_runs(J, I + dl)
            vis = int((tail["a_end"] > I + dl).sum())
            for k in ks:
                bad = R.filter(pl.col("low") & (pl.col("len") >= k) & ~pl.col("is_last"))["alloc"].n_unique()
                a = acc.setdefault((dl, k), [0, 0, 0])
                a[0] += tail.height; a[1] += bad; a[2] += vis
    rows = [{"delta_W": dl, "k_steps": k, "jobs": n, "C0a_false_early": b / max(n, 1), "C0b_visible_end": v / max(n, 1)}
            for (dl, k), (n, b, v) in sorted(acc.items())]
    return pl.DataFrame(rows)


def choose_end_rule(cal: pl.DataFrame, max_false: float = 0.02, min_visible: float = 0.90) -> dict | None:
    """The (delta, k) with the smallest C0a among those with C0a <= max_false and C0b >= min_visible; ties -> smaller k
    (then smaller delta). None if no pair qualifies (then only the two bounds are reported)."""
    if cal.height == 0:
        return None
    ok = cal.filter((pl.col("C0a_false_early") <= max_false) & (pl.col("C0b_visible_end") >= min_visible))
    if ok.height == 0:
        return None
    r = ok.sort("C0a_false_early", "k_steps", "delta_W").row(0, named=True)
    return {"delta_W": float(r["delta_W"]), "k_steps": int(r["k_steps"])}


def carried_ends(J: pl.DataFrame, ids: set, thr: float | None, k: int | None, deadline: dict) -> dict:
    """{alloc: last active ts} for carried jobs of one day. E-rule (thr, k): the step before the first run of >= k steps
    at AC per node <= thr; reuse bound (thr None): the last step the job holds a node. Both capped at deadline[alloc]
    (begin + 24 h). A job low from its first step of the day gets day start - STEP_S (ended at midnight)."""
    C = J.filter(pl.col("alloc").is_in(list(ids)))
    out = {}
    if C.height == 0:
        return out
    if thr is None:
        last = C.group_by("alloc").agg(pl.col("ts").max())
        out = dict(zip(last["alloc"].to_list(), last["ts"].to_list()))
    else:
        R = _low_runs(C, thr)
        first_end = (R.filter(pl.col("low") & (pl.col("len") >= k)).group_by("alloc").agg(pl.col("first_ts").min().alias("lowstart")))
        C2 = C.join(first_end, on="alloc", how="left").filter(pl.col("lowstart").is_null() | (pl.col("ts") < pl.col("lowstart")))
        last = C2.group_by("alloc").agg(pl.col("ts").max())
        out = dict(zip(last["alloc"].to_list(), last["ts"].to_list()))
        t0 = int(C["ts"].min())
        for a in set(C["alloc"].unique().to_list()) - set(out):
            out[a] = t0 - STEP_S
    for a in list(out):
        dl = deadline.get(a)
        if dl is not None and out[a] >= dl:
            out[a] = int(dl - STEP_S)
    return out


def carried_day(js_dir, info39_dir, day: str, rule: dict | None, ended: set, begins: dict) -> dict:
    """nb 39-format tables of one day rebuilt from nb 47 job steps, with carried jobs ended by the rule (None = reuse
    bound). ended: ids already ended on an earlier day (stay idle). begins: {id: begin epoch} from nb 39 jobinfo of
    earlier days (for the 24 h cap). Returns {"site10", "jobmin", "idlemin", "jobinfo", "ends"}."""
    js_dir, info39_dir = Path(js_dir), Path(info39_dir)
    J = pl.read_parquet(js_dir / f"jobsteps_{day}.parquet")
    S = pl.read_parquet(js_dir / f"steps_{day}.parquet")
    s10 = pl.read_parquet(info39_dir / f"site10_{day}.parquet")
    ji39 = pl.read_parquet(info39_dir / f"jobinfo_{day}.parquet")
    car = carried_ids(js_dir, day)
    thr = None if rule is None else rule["idle_W"] + rule["delta_W"]
    k = None if rule is None else rule["k_steps"]
    deadline = {a: begins[a] + MAX_WALLTIME_S for a in car if begins.get(a) is not None}
    ends = carried_ends(J, car - ended, thr, k, deadline)
    endtab = pl.DataFrame({"alloc": list(ends), "end_ts": list(ends.values())}, schema={"alloc": pl.Int64, "end_ts": pl.Int64})
    # carried rows after their end (or of jobs ended earlier) move to idle
    J = J.join(endtab, on="alloc", how="left")
    gone = pl.col("alloc").is_in(list(car)) & (pl.col("end_ts").is_null() | (pl.col("ts") > pl.col("end_ts")))
    A, M = J.filter(~gone), J.filter(gone)
    mv = M.group_by("ts").agg(pl.col("n").sum().alias("mv_n"), pl.col("ac_W").sum().alias("mv_ac"), pl.col("gpu_W").sum().alias("mv_gpu"))
    S = S.join(mv, on="ts", how="left").with_columns(pl.col("mv_n", "mv_ac", "mv_gpu").fill_null(0))
    S = S.with_columns((pl.col("n_idle") + pl.col("mv_n")).alias("n_idle2"), (pl.col("ac_idle_W") + pl.col("mv_ac")).alias("ac_idle2"),
                       (pl.col("gpu_idle_W") + pl.col("mv_gpu")).alias("gpu_idle2"))
    s10n = (s10.join(S.select("ts", "n_idle2", "ac_idle2"), on="ts", how="left")
               .with_columns((pl.col("n_rows") - pl.col("n_idle2")).cast(s10["n_busy"].dtype).alias("n_busy"),
                             pl.col("ac_idle2").alias("ac_idle_W")).drop("n_idle2", "ac_idle2"))
    A = A.with_columns((pl.col("ts") // 60 * 60).alias("minute_epoch"))
    jm = (A.group_by("alloc", "minute_epoch").agg((pl.col("ac_W").sum() * STEP_S / 60.0).alias("P_W"),
                                                  (pl.col("gpu_W").sum() * STEP_S / 60.0).alias("G_W"), pl.col("n").sum().cast(pl.Int32).alias("rows"))
            .select(pl.col("alloc").cast(pl.Utf8).alias("id_job"), "minute_epoch", "P_W", "G_W", "rows").sort("id_job", "minute_epoch"))
    im = (S.with_columns((pl.col("ts") // 60 * 60).alias("minute_epoch")).group_by("minute_epoch")
            .agg((pl.col("ac_idle2").sum() * STEP_S / 60.0).alias("P_W"), (pl.col("gpu_idle2").sum() * STEP_S / 60.0).alias("G_W"),
                 pl.col("n_idle2").sum().cast(pl.Int32).alias("rows"))
            .select(pl.lit(IDLE).alias("id_job"), "minute_epoch", "P_W", "G_W", "rows").sort("minute_epoch"))
    own = ji39.filter(~pl.col("id_job").is_in([str(a) for a in car]))
    ca = (A.filter(pl.col("alloc").is_in(list(car))).group_by("alloc")
            .agg(pl.col("ts").min().alias("first_ts"), pl.col("ts").max().alias("last_ts"), pl.col("n").max().cast(own["n_nodes"].dtype).alias("n_nodes"))
            .select(pl.col("alloc").cast(pl.Utf8).alias("id_job"), pl.lit(None, dtype=own["begin"].dtype).alias("begin"),
                    (pl.col("last_ts") + STEP_S).cast(own["end"].dtype).alias("end"), pl.col("first_ts").cast(own["first_ts"].dtype),
                    pl.col("last_ts").cast(own["last_ts"].dtype), "n_nodes"))
    ji = pl.concat([own.select(ca.columns), ca]).with_columns(pl.col("id_job").is_in([str(a) for a in car]).alias("carried")).sort("id_job")
    # ended today: the rule ended it before its last row, or all its nodes were reused before the day's end
    lastrow = J.filter(pl.col("alloc").is_in(list(car))).group_by("alloc").agg(pl.col("ts").max().alias("lr"))
    tend = int(S["ts"].max())
    e = endtab.join(lastrow, on="alloc", how="left").with_columns(
        ((pl.col("end_ts") < pl.col("lr")) | (pl.col("lr") < tend) | pl.col("lr").is_null()).alias("ended"))
    return {"site10": s10n, "jobmin": jm, "idlemin": im, "jobinfo": ji, "ends": e.select("alloc", "end_ts", "ended")}


def check_carried_day(red: dict) -> dict:
    """Per minute: job + idle power = site AC (from site10), and job node samples = busy rows of site10."""
    s = (red["site10"].with_columns((pl.col("ts") // 60 * 60).alias("minute_epoch")).group_by("minute_epoch")
           .agg((pl.col("ac_W").sum() * STEP_S / 60.0).alias("site"), pl.col("n_busy").sum().cast(pl.Int64).alias("busy")))
    j = red["jobmin"].group_by("minute_epoch").agg(pl.col("P_W").sum().alias("jobs"), pl.col("rows").sum().cast(pl.Int64).alias("jr"))
    m = (s.join(j, on="minute_epoch", how="left").join(red["idlemin"].select("minute_epoch", pl.col("P_W").alias("idle")), on="minute_epoch", how="left")
           .with_columns(pl.col("jobs", "idle", "jr").fill_null(0)))
    rel = ((m["jobs"] + m["idle"] - m["site"]).abs() / m["site"].abs().clip(lower_bound=1.0)).max()
    return {"max_rel_diff": float(rel), "busy_rows_diff": int((m["jr"] - m["busy"]).abs().max())}


def build_carried(js_dir, info39_dir, out_dir, days, rule: dict | None, idle: dict) -> pl.DataFrame:
    """Rebuild nb 39-format day tables for all days in date order (resumable: done days are read back for state).
    rule = {"delta_W", "k_steps"} (E-rule; idle level per segment added here) or None (reuse bound).
    Returns per day: carried jobs, ended today, median minutes a carried job ran past midnight."""
    js_dir, info39_dir, out_dir = Path(js_dir), Path(info39_dir), Path(out_dir)
    ended, begins, rows = set(), {}, []
    done = set(days_done(out_dir)) if out_dir.exists() else set()
    for d in sorted(days):
        if not (js_dir / f"jobsteps_{d}.parquet").exists():
            write_day(None, out_dir, d)
            continue
        if d in done:
            e = pl.read_parquet(out_dir / f"ends_{d}.parquet")
        else:
            r = None if rule is None else {**rule, "idle_W": idle[d[:6]]}
            red = carried_day(js_dir, info39_dir, d, r, ended, begins)
            write_day(red, out_dir, d)
            e = red["ends"]
        ended |= set(e.filter(pl.col("ended"))["alloc"].to_list())
        ji = pl.read_parquet(info39_dir / f"jobinfo_{d}.parquet").filter(pl.col("begin").is_not_null())
        for a, b in zip(ji["id_job"].to_list(), ji["begin"].to_list()):
            a = int(a)
            begins[a] = min(begins.get(a, b), b)
        past = ((e["end_ts"] - _day_start(d) + STEP_S) / 60.0).clip(lower_bound=0) if e.height else pl.Series([], dtype=pl.Float64)
        rows.append({"day": d, "carried": e.height, "ended_today": int(e["ended"].sum()) if e.height else 0,
                     "median_min_past_midnight": float(past.median()) if e.height else None})
    return pl.DataFrame(rows)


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
        # per-job 10-s steps: jobs + idle = site; sets by size; power above idle
        rj = reduce_jobsteps(raw, carry_in=pl.DataFrame({"hostname": ["none"], "alloc": [0]}), batch_rows=150_000)
        J, St = rj["jobsteps"], rj["steps"]
        jt = J.group_by("ts").agg(pl.col("ac_W").sum(), pl.col("n").sum()).join(St, on="ts", how="right").sort("ts")
        assert np.allclose(jt["ac_W"].fill_null(0).to_numpy() + jt["ac_idle_W"].to_numpy(), s["ac_W"].to_numpy(), rtol=1e-12)
        assert np.array_equal(jt["n"].fill_null(0).to_numpy() + jt["n_idle"].to_numpy(), s["n_rows"].to_numpy())
        assert reduce_jobsteps(empty) is None
        jdir = tmp / "jobsteps"
        write_day(rj, jdir, "20200101")
        sz = job_sizes(jdir, ["20200101"])
        assert sz["size"].max() == 4 and sz.height == J["alloc"].n_unique()
        sets = job_sets(sz, {"small": (1, 2), "big": (3, 4)}, n_random=2, reps=2)
        assert len(sets["small"]) + len(sets["big"]) == sz.height
        assert len(sets["R2_0"]) + len(sets["R2_1"]) == sz.height
        T0j, nj, sj, Vj, lev = jobset_series(jdir, {"all": sz["alloc"].to_numpy(), "R0": sets["R2_0"], "R1": sets["R2_1"]},
                                             ["20200101"], min_idle=5)
        Pall, _, _, Nall = sj["all"]
        ii = ((St["ts"] - T0j) // STEP_S).to_numpy()
        many = St["n_idle"].to_numpy() >= 5
        ia = float(np.median((St["ac_idle_W"] / St["n_idle"]).to_numpy()[many]))
        assert abs(lev["202001"] - ia) < 1e-9
        expect = (s["ac_W"] - St["ac_idle_W"]).to_numpy() - (s["n_rows"] - St["n_idle"]).to_numpy() * ia  # busy AC above idle
        assert np.allclose(Pall[ii], expect, rtol=1e-9, atol=1e-6)
        assert np.allclose(sj["R0"][0] + sj["R1"][0], Pall) and Vj[ii].mean() > 0.99
        # midnight cut: day 2 sees day 1's running jobs as idle until a node's first own job; carry restores them
        assert read_carry(jdir, "20200102") is not None and read_carry(jdir, "20200101") is None
        raw2 = tmp / "cut_20200102.parquet"
        d1 = pl.read_parquet(raw).sort("timestamp")
        lastj = d1.group_by("hostname").agg(pl.col("allocation_id").last())
        d2 = pl.read_parquet(tmp / "20200102.parquet")
        fbs = (d2.filter(pl.col("allocation_id") > 0).group_by("hostname").agg(pl.col("timestamp").dt.epoch("s").min().alias("fb")))
        t2 = int(d2["timestamp"].dt.epoch("s").min())
        cand = (lastj.filter(pl.col("allocation_id") > 0).join(fbs, on="hostname").filter(pl.col("fb") > t2 + 60)
                     .sort("hostname"))                                   # a node busy at day 1's end, free at day 2's start
        h0, fb = cand["hostname"][0], int(cand["fb"][0])
        d2 = d2.with_columns(pl.when((pl.col("hostname") == h0) & (pl.col("timestamp").dt.epoch("s") < fb))
                               .then(0).otherwise(pl.col("allocation_id")).alias("allocation_id"))
        d2.write_parquet(raw2)
        c1 = rj["carry"]
        assert set(c1["hostname"]) == set(d1["hostname"]) and int(c1.filter(pl.col("hostname") == h0)["alloc"][0]) > 0
        r2 = reduce_jobsteps(raw2, carry_in=c1)
        j0 = int(c1.filter(pl.col("hostname") == h0)["alloc"][0])
        got = r2["jobsteps"].filter(pl.col("alloc") == j0)
        assert got.height > 0 and int(got["ts"].max()) < fb                      # carried until its first own job
        r2n = reduce_jobsteps(raw2)                                              # without carry: idle, not carried in
        assert r2n["jobsteps"].filter(pl.col("alloc") == j0).height == 0 and not r2n["steps"]["carried_in"].any()
        tot2 = r2["jobsteps"]["ac_W"].sum() + r2["steps"]["ac_idle_W"].sum()
        assert abs(tot2 - r2["steps"]["ac_W"].sum()) < 1e-6 * tot2
        _test_carried(tmp)
    if verbose:
        print("summit self_test passed: reduction, energy conservation, jobs, parts, site minutes, validity, swings, host buckets, "
              "job steps, carried-job end rule")


def _test_carried(tmp: Path) -> None:
    """A job carried across midnight runs at 1500 W/node until 02:00, then sits at idle level until its nodes are reused
    at 05:00. E-rule must end it at 02:00, the reuse bound at 05:00, the 24 h cap at begin + 24 h; energy is conserved."""
    jd, i39 = tmp / "cj", tmp / "c39"
    jd.mkdir(); i39.mkdir()
    A, B = "20200101", "20200102"
    t0 = _day_start(B)
    ts = t0 + STEP_S * np.arange(8640)
    hr = lambda h: t0 + int(h * 3600)
    pl.DataFrame({"hostname": ["h0", "h1", "h2", "h3", "h4"], "alloc": [7, 7, 7, 7, 0]}).write_parquet(jd / f"carry_{A}.parquet")
    rows = []
    for t in ts:
        if t < hr(5):
            rows.append((t, 7, 4, 4 * (1500.0 if t < hr(2) else 705.0)))
        if hr(1) <= t < hr(3):
            rows.append((t, 9, 2, 2 * 1200.0))
        if hr(6) <= t < hr(7.5):                                   # uncut job with a 2-min dip to idle level
            rows.append((t, 11, 1, 700.0 if hr(6.5) <= t < hr(6.5) + 120 else 1400.0))
    J = pl.DataFrame(rows, schema={"ts": pl.Int64, "alloc": pl.Int64, "n": pl.Int32, "ac_W": pl.Float64}, orient="row")
    J = J.with_columns((pl.col("ac_W") / 10).alias("gpu_W"))
    busy = J.group_by("ts").agg(pl.col("n").sum().alias("b"), pl.col("ac_W").sum().alias("bac"))
    S = (pl.DataFrame({"ts": ts}).join(busy, on="ts", how="left").with_columns(pl.col("b", "bac").fill_null(0))
           .with_columns(pl.lit(10, dtype=pl.Int32).alias("n_rows"), (10 - pl.col("b")).cast(pl.Int32).alias("n_idle"))
           .with_columns((pl.col("n_idle") * 700.0).alias("ac_idle_W"), (pl.col("n_idle") * 70.0).alias("gpu_idle_W"))
           .with_columns((pl.col("bac") + pl.col("ac_idle_W")).alias("ac_W"), pl.lit(True).alias("carried_in")))
    own = J.filter(pl.col("alloc") != 7).group_by("ts").agg(pl.col("n").sum().alias("o"))
    s10 = (S.join(own, on="ts", how="left").with_columns(pl.col("o").fill_null(0))
             .select("ts", "n_rows", (pl.col("n_rows") - pl.col("o")).cast(pl.UInt32).alias("n_busy"), "ac_W",
                     pl.lit(0.0).alias("gpu_W"), pl.lit(0.0).alias("cpu_W"),
                     (pl.col("ac_W") - pl.col("bac") + J.filter(pl.col("alloc") == 7).group_by("ts").agg(pl.col("ac_W").sum())
                      .join(S.select("ts"), on="ts", how="right")["ac_W"].fill_null(0)).alias("ac_idle_W")))
    J.write_parquet(jd / f"jobsteps_{B}.parquet")
    S.drop("b", "bac").write_parquet(jd / f"steps_{B}.parquet")
    s10.write_parquet(i39 / f"site10_{B}.parquet")
    pl.DataFrame({"id_job": ["9", "11"], "begin": [hr(1), hr(6)], "end": [hr(3), hr(7.5)], "first_ts": [hr(1), hr(6)],
                  "last_ts": [hr(3) - 10, hr(7.5) - 10], "n_nodes": [2, 1]}).write_parquet(i39 / f"jobinfo_{B}.parquet")
    begins = {7: hr(-1)}
    rule = {"delta_W": 100.0, "k_steps": 6, "idle_W": 700.0}
    e = carried_day(jd, i39, B, rule, set(), begins)
    assert e["ends"].row(0, named=True) == {"alloc": 7, "end_ts": hr(2) - STEP_S, "ended": True}
    r = carried_day(jd, i39, B, None, set(), begins)
    assert int(r["ends"]["end_ts"][0]) == hr(5) - STEP_S
    c = carried_day(jd, i39, B, rule, set(), {7: hr(-23)})                # 24 h cap: began 01:00 the day before
    assert int(c["ends"]["end_ts"][0]) == hr(1) - STEP_S
    z = carried_day(jd, i39, B, rule, {7}, begins)                        # ended on an earlier day: stays idle
    assert z["ends"].height == 0 and "7" not in z["jobinfo"]["id_job"].to_list()
    for red in (e, r, c, z):                                              # energy: jobs + idle = site, busy + idle = rows
        tot = red["jobmin"]["P_W"].sum() + red["idlemin"]["P_W"].sum()
        assert abs(tot - S["ac_W"].sum() * STEP_S / 60.0) < 1e-6 * tot
        chk = check_carried_day(red)
        assert chk["max_rel_diff"] < 1e-9 and chk["busy_rows_diff"] == 0
    j7 = e["jobinfo"].filter(pl.col("id_job") == "7").row(0, named=True)
    assert j7["end"] == hr(2) and j7["carried"] and j7["n_nodes"] == 4
    busy_after = e["site10"].filter(pl.col("ts") == hr(3))["n_busy"][0]
    assert busy_after == 0 and e["site10"].filter(pl.col("ts") == hr(1.5))["n_busy"][0] == 6
    cal = calibrate_end_rule(jd, [B], {"202001": 700.0}, deltas=(100,), ks=(6, 24))
    r6 = cal.filter(pl.col("k_steps") == 6).row(0, named=True)
    r24 = cal.filter(pl.col("k_steps") == 24).row(0, named=True)
    assert r6["jobs"] == 2 and r6["C0a_false_early"] == 0.5 and r24["C0a_false_early"] == 0.0 and r6["C0b_visible_end"] == 1.0
    assert choose_end_rule(cal) == {"delta_W": 100.0, "k_steps": 24} and choose_end_rule(cal, max_false=0.0, min_visible=1.1) is None
    out = tmp / "carried_days"
    tab = build_carried(jd, i39, out, [B], {"delta_W": 100.0, "k_steps": 6}, {"202001": 700.0})
    assert tab["carried"][0] == 1 and tab["ended_today"][0] == 1 and days_done(out) == [B]
    assert build_carried(jd, i39, out, [B], {"delta_W": 100.0, "k_steps": 6}, {"202001": 700.0}).equals(tab)   # resume
    assert load_jobs(out).filter(pl.col("id_job") == "7")["end_fc"][0] == hr(2)
