"""job_ramps.py: job-level diagnosis of ramps (notebook 29), built on the ramp atlas (ramp_atlas.py).

The atlas showed that most ramp power comes from changes inside jobs that were already running
(`cont_old`). This module asks which jobs those are:

1. Per-job contributions. For every ramp origin t (train + val) and horizon h, the atlas identity
   dP_h(t) = sum_s [p_s(t+h) - p_s(t)] is split per (job, category) instead of per category only.
   Summed over jobs it reproduces the atlas minute tables exactly (checked in the notebook).
2. Concentration: how many jobs carry a ramp (top-1 / top-5 share of |dP|, jobs needed for 50 %),
   and how concentrated ramp power is over all jobs and users (Lorenz).
3. Repetition: a job (or user) is a "carrier" of a ramp when its aligned `cont_old` contribution is at
   least `carrier_frac` of |dP|. Was the same job / user already a carrier of an earlier, fully observed
   ramp (origin s with s <= t - gap)? That part is knowable at t.
4. Telemetry features knowable at t (end of minute t), computed from per-job minute power of the jobs
   running at t: gross intra-job churn, per-job recent volatility, jobs with recent big swings, power of
   jobs that were carriers before. The notebook tests whether they add ramp information beyond the
   site-level series (which the forecasting models already see).

Job states and end times are used only to describe jobs (diagnosis), never as features.
Only numpy and polars are needed, so the file runs on Google Colab next to ramp_atlas.py.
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
except ImportError:  # Colab: both files in one uploaded folder on sys.path
    import ramp_atlas as ra

CI = ra.CI
CATS = ra.CATS
STATE_NAMES = {3: "COMPLETED", 4: "CANCELLED", 5: "FAILED", 6: "TIMEOUT", 7: "NODE_FAIL",
               11: "OUT_OF_MEMORY"}


def log(msg: str) -> None:
    ra.log(msg)


# ----------------------------------------------------------------------------- job information
def load_job_info(log_path) -> pl.DataFrame:
    """Descriptive job table (diagnosis only): user, GPUs, start/end (file clock), duration, state."""
    d = (pl.read_csv(log_path, infer_schema_length=0,
                     columns=["id_job", "id_user", "tres_alloc", "time_submit", "time_start",
                              "time_end", "timelimit", "state"])
         .with_columns(pl.col("tres_alloc").str.extract(ra.GPU_RE, 1).cast(pl.Int64).alias("n_gpu"),
                       *[pl.col(c).cast(pl.Int64) for c in ("time_submit", "time_start", "time_end",
                                                             "timelimit", "state")])
         .with_columns(ra.log_to_file_clock(pl.col("time_start")).alias("start_fc"),
                       ra.log_to_file_clock(pl.col("time_end")).alias("end_fc"))
         .with_columns(((pl.col("end_fc") - pl.col("start_fc")) / 3600.0).alias("duration_h"),
                       pl.col("state").replace_strict(STATE_NAMES, default="OTHER",
                                                      return_dtype=pl.Utf8).alias("state_name"),
                       (pl.col("timelimit") >= ra.UNLIMITED).alias("unlimited")))
    return (d.select("id_job", "id_user", "n_gpu", "start_fc", "end_fc", "duration_h", "state",
                     "state_name", "unlimited")
             .unique("id_job", keep="first"))


# ----------------------------------------------------------------------------- one batch
def job_pass(df: pl.DataFrame, jobs: pl.DataFrame, g0: int, n: int, horizons=(1, 5, 15),
             masks: dict | None = None, young_s: int = 600):
    """Per-job minute power and per-(job, origin, category) contributions for one weighted batch.

    df: output of ra.add_weights (whole streams). masks: {h: bool array [n]} of origins to keep.
    Returns (jobmin, contrib):
      jobmin  id_job, minute_epoch, P_W (sum of weighted stream power), n_streams
      contrib h, i (origin index on the grid g0 + 60 i), id_job, cat (index into CATS), W
    The category rules are those of ra.decompose (same code path, grouped by job as well).
    """
    d = (df.join(jobs.select("id_job", "submit_fc", "start_fc", "endcat"), on="id_job", how="left")
           .with_columns((pl.col("id_job").rank("dense") - 1).cast(pl.Int64).alias("jc")))
    lookup = d.select("jc", "id_job").unique("jc").sort("jc")
    jobmin = (d.group_by("id_job", "minute_epoch")
               .agg(pl.col("p").sum().alias("P_W"), pl.len().cast(pl.Int32).alias("n_streams")))

    m = d["minute_epoch"].to_numpy()
    p = d["p"].to_numpy().astype(np.float64)
    m0, m1 = d["m0"].to_numpy(), d["m1"].to_numpy()
    sub = d["submit_fc"].fill_null(np.iinfo(np.int64).max).to_numpy()
    sta = np.asarray(d["start_fc"].cast(pl.Float64).fill_null(np.nan).to_numpy())
    endc = d["endcat"].fill_null(CI["end_other"]).to_numpy().astype(np.int64)
    jc = d["jc"].to_numpy()
    sid = d.select(pl.struct("file", "gpu_index").rank("dense").alias("s"))["s"].to_numpy().astype(np.int64)
    kbase = int(m.min()) if len(m) else 0
    key = sid * 10_000_000 + (m - kbase) // 60
    skey = np.sort(key)

    def _has(k):
        j = np.searchsorted(skey, k)
        return (j < len(skey)) & (skey[np.minimum(j, len(skey) - 1)] == k)

    parts = []
    for h in horizons:
        hs = 60 * h
        mask = np.ones(n, dtype=bool) if masks is None else masks[h]
        tA = m
        young = np.nan_to_num((tA + 60) - sta, nan=np.inf) < young_s
        cont = np.where(young, CI["cont_young"], CI["cont_old"])
        cat = np.where(m + hs > m1, endc, np.where(_has(key + h), cont, CI["cont_gap"]))
        tB = m - hs
        youngB = np.nan_to_num((tB + 60) - sta, nan=np.inf) < young_s
        queued = sub < tB + 60
        contB = np.where(youngB, CI["cont_young"], CI["cont_old"])
        catB = np.where(tB < m0, np.where(queued, CI["start_queued"], CI["start_new"]),
                        np.where(_has(key - h), contB, CI["cont_gap"]))
        iA, iB = (tA - g0) // 60, (tB - g0) // 60
        okA = (iA >= 0) & (iA < n)
        okB = (iB >= 0) & (iB < n)
        okA[okA] = mask[iA[okA]]
        okB[okB] = mask[iB[okB]]
        part = pl.DataFrame({"jc": np.concatenate([jc[okA], jc[okB]]),
                             "i": np.concatenate([iA[okA], iB[okB]]).astype(np.int32),
                             "cat": np.concatenate([cat[okA], catB[okB]]).astype(np.int8),
                             "W": np.concatenate([-p[okA], p[okB]])})
        parts.append(part.group_by("jc", "i", "cat").agg(pl.col("W").sum())
                         .with_columns(pl.lit(h, dtype=pl.Int8).alias("h")))
    contrib = (pl.concat(parts).join(lookup, on="jc", how="left")
                 .select("h", "i", "id_job", "cat", "W"))
    return jobmin, contrib


def run_pass(batch_dir, jobs: pl.DataFrame, g0: int, n: int, global_full: float, part_dir,
             horizons=(1, 5, 15), masks: dict | None = None, young_s: int = 600) -> list[Path]:
    """One pass over the atlas batch files (resumable): jobmin_KKKK / contrib_KKKK Parquets per batch."""
    batch_dir, part_dir = Path(batch_dir), Path(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(batch_dir.glob("batch_*.parquet"))
    for k, pq in enumerate(paths):
        jm_p = part_dir / f"jobmin_{pq.stem[6:]}.parquet"
        co_p = part_dir / f"contrib_{pq.stem[6:]}.parquet"
        if jm_p.exists() and co_p.exists():
            continue
        t0 = time.time()
        df = ra.add_weights(pl.read_parquet(pq), global_full)
        jobmin, contrib = job_pass(df, jobs, g0, n, horizons, masks, young_s)
        for out, frame in ((jm_p, jobmin), (co_p, contrib)):
            frame.write_parquet(str(out) + ".tmp")
            os.replace(str(out) + ".tmp", out)
        log(f"batch {k + 1}/{len(paths)}: {df.height:,} rows -> {jobmin.height:,} job-minutes, "
            f"{contrib.height:,} contribution rows, {time.time() - t0:.0f} s")
    return paths


def combine_contrib(part_dir) -> pl.DataFrame:
    """All batches; a job whose streams fall into two batches is summed."""
    files = sorted(Path(part_dir).glob("contrib_*.parquet"))
    return (pl.concat([pl.read_parquet(f) for f in files])
              .group_by("h", "i", "id_job", "cat").agg(pl.col("W").sum()))


def check_vs_atlas(contrib: pl.DataFrame, table: pl.DataFrame, g0: int, h: int, keep: np.ndarray) -> float:
    """Max |sum over jobs - atlas category column| (kW) over the kept origins of one horizon."""
    s = (contrib.filter(pl.col("h") == h).group_by("i", "cat").agg(pl.col("W").sum())
                .with_columns((g0 + 60 * pl.col("i").cast(pl.Int64)).alias("minute_epoch")))
    t = table.filter(pl.Series(keep[((table["minute_epoch"].to_numpy() - g0) // 60)]))
    worst = 0.0
    for c in CATS:
        a = (t.select("minute_epoch", pl.col(c).alias("atlas"))
              .join(s.filter(pl.col("cat") == CI[c]).select("minute_epoch", (pl.col("W") / 1000).alias("jobs")),
                    on="minute_epoch", how="left").with_columns(pl.col("jobs").fill_null(0.0)))
        if a.height:
            worst = max(worst, float((a["atlas"] - a["jobs"]).abs().max()))
    return worst


# ----------------------------------------------------------------------------- ramp events
def ramp_events(table: pl.DataFrame, g0: int) -> pl.DataFrame:
    """Train + val ramp origins of one horizon from an atlas minute table."""
    return (table.filter((pl.col("ramp") == 1) & pl.col("split").is_in(["train", "val"]))
                 .select(((pl.col("minute_epoch") - g0) // 60).cast(pl.Int32).alias("i"),
                         "minute_epoch", "split", "P_kW", "dP_md_kW", "ramp99")
                 .with_columns(pl.when(pl.col("dP_md_kW") >= 0).then(pl.lit("up")).otherwise(pl.lit("down"))
                               .alias("direction"),
                               pl.col("dP_md_kW").abs().alias("abs_dP_kW")))


def job_events(contrib: pl.DataFrame, events: pl.DataFrame, h: int, cats=("cont_old",)) -> pl.DataFrame:
    """Aligned contribution (kW, positive = drives the ramp) of each job at each ramp origin."""
    idx = [CI[c] for c in cats]
    je = (contrib.filter((pl.col("h") == h) & pl.col("cat").is_in(idx))
                 .group_by("i", "id_job").agg((pl.col("W").sum() / 1000).alias("c_kW")))
    return (je.join(events, on="i", how="inner")
              .with_columns((pl.col("c_kW") * pl.col("dP_md_kW").sign()).alias("a_kW"))
              .with_columns((pl.col("a_kW") / pl.col("abs_dP_kW")).alias("frac")))


def concentration(je: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Per ramp: share of |dP| from the top-1 / top-5 driving jobs, the net cont_old share,
    and the number of jobs needed to reach 50 % of |dP| (null if their positive parts never do)."""
    r = (je.sort(["i", "a_kW"], descending=[False, True])
           .with_columns(pl.col("a_kW").clip(lower_bound=0).alias("pos"))
           .with_columns(pl.col("pos").cum_sum().over("i").alias("cum"),
                         pl.int_range(1, pl.len() + 1).over("i").alias("rank")))
    per = (r.group_by("i").agg(
              (pl.col("pos").first() / pl.col("abs_dP_kW").first()).alias("top1"),
              (pl.col("pos").filter(pl.col("rank") <= 5).sum() / pl.col("abs_dP_kW").first()).alias("top5"),
              (pl.col("a_kW").sum() / pl.col("abs_dP_kW").first()).alias("net_share"),
              pl.col("rank").filter(pl.col("cum") >= 0.5 * pl.col("abs_dP_kW")).min().alias("n50")))
    return (events.join(per, on="i", how="left")
                  .with_columns(pl.col("top1").fill_null(0.0), pl.col("top5").fill_null(0.0),
                                pl.col("net_share").fill_null(0.0)))


def concentration_summary(conc: pl.DataFrame, h: int) -> pl.DataFrame:
    rows = []
    for direction in ["up", "down", "both"]:
        for group in ["all_ramps", "ramp_p99"]:
            g = conc if direction == "both" else conc.filter(pl.col("direction") == direction)
            if group == "ramp_p99":
                g = g.filter(pl.col("ramp99") == 1)
            if g.height == 0:
                continue
            w = g["abs_dP_kW"].to_numpy()
            row = {"h": h, "direction": direction, "group": group, "n": g.height}
            for c in ["top1", "top5", "net_share"]:
                v = g[c].to_numpy()
                row[f"{c}_wmean"] = float((v * w).sum() / w.sum())
                row[f"{c}_median"] = float(np.median(v))
            n50 = g["n50"].fill_null(10 ** 9).to_numpy()
            row["share_n50_le1"] = float((n50 <= 1).mean())
            row["share_n50_le5"] = float((n50 <= 5).mean())
            row["share_n50_never"] = float((n50 >= 10 ** 9).mean())
            rows.append(row)
    return pl.DataFrame(rows)


def lorenz(je: pl.DataFrame, info: pl.DataFrame, key: str = "id_job") -> tuple[pl.DataFrame, dict]:
    """How concentrated is the positive aligned cont_old ramp power over jobs (or users)?"""
    d = je.join(info.select("id_job", "id_user"), on="id_job", how="left") if key == "id_user" else je
    tot = (d.group_by(key).agg(pl.col("a_kW").clip(lower_bound=0).sum().alias("A_kW"))
             .filter(pl.col("A_kW") > 0).sort("A_kW", descending=True)
             .with_columns((pl.col("A_kW").cum_sum() / pl.col("A_kW").sum()).alias("cum_share"),
                           pl.int_range(1, pl.len() + 1).alias("rank")))
    cs = tot["cum_share"].to_numpy()
    nn = len(cs)

    def need(q):
        return int(np.searchsorted(cs, q) + 1) if nn else 0

    def top(k):
        return float(cs[min(k, nn) - 1]) if nn else float("nan")

    stats = {"key": key, "n_with_power": nn, "n_for_50pct": need(0.5), "n_for_80pct": need(0.8),
             "share_top1": top(1), "share_top10": top(10), "share_top100": top(100),
             "share_top1pct": top(max(1, int(np.ceil(0.01 * nn))))}
    return tot, stats


def top_jobs(je: pl.DataFrame, info: pl.DataFrame, g0: int, carrier_frac: float = 0.25, k: int = 25):
    t = (je.group_by("id_job").agg(
            pl.col("a_kW").clip(lower_bound=0).sum().alias("A_kW"),
            (pl.col("frac") >= carrier_frac).sum().alias("n_carrier"),
            pl.col("i").filter(pl.col("frac") >= carrier_frac).min().alias("first_i"),
            pl.col("i").filter(pl.col("frac") >= carrier_frac).max().alias("last_i"),
            pl.col("split").filter(pl.col("frac") >= carrier_frac).unique().sort().str.join("+").alias("splits"))
           .sort("A_kW", descending=True).head(k)
           .with_columns((pl.col("A_kW") / je["a_kW"].clip(lower_bound=0).sum()).alias("share"))
           .join(info, on="id_job", how="left"))
    return t.with_columns(*[pl.from_epoch(g0 + 60 * pl.col(c).cast(pl.Int64), time_unit="s").alias(c + "_local")
                            for c in ("first_i", "last_i")]).drop("first_i", "last_i", "start_fc", "end_fc")


def repetition(je: pl.DataFrame, info: pl.DataFrame, h: int, carrier_frac: float = 0.25,
               gaps=(None, 60)) -> pl.DataFrame:
    """Share of carrier power (and count) whose job / user was already a carrier of an earlier ramp.

    'Earlier' = origin s <= t - gap minutes; gap None means s + h <= t (the earlier ramp is fully observed
    at t). gap 60 separates episodes (the same physical ramp spans several neighbouring origins).
    """
    car = (je.filter(pl.col("frac") >= carrier_frac)
             .join(info.select("id_job", "id_user"), on="id_job", how="left"))
    if car.height == 0:
        return pl.DataFrame()
    car = car.with_columns(pl.col("i").min().over("id_job").alias("first_job"),
                           pl.col("i").min().over("id_user").alias("first_user"))
    rows = []
    for gap in gaps:
        g = h if gap is None else max(gap, h)
        x = car.with_columns((pl.col("first_job") <= pl.col("i") - g).alias("prior_job"),
                             (pl.col("first_user") <= pl.col("i") - g).fill_null(False).alias("prior_user"))
        for split in ["train", "val", "train+val"]:
            s = x if split == "train+val" else x.filter(pl.col("split") == split)
            A = float(s["a_kW"].sum())
            rows.append({"h": h, "gap_min": g, "split": split, "n_carrier_events": s.height,
                         "n_carrier_jobs": s["id_job"].n_unique(),
                         "power_share_prior_job": float(s.filter("prior_job")["a_kW"].sum()) / A if A else float("nan"),
                         "power_share_prior_user": float(s.filter("prior_user")["a_kW"].sum()) / A if A else float("nan"),
                         "count_share_prior_job": float(s["prior_job"].mean()) if s.height else float("nan"),
                         "count_share_prior_user": float(s["prior_user"].mean()) if s.height else float("nan")})
    return pl.DataFrame(rows)


def carrier_cover(je: pl.DataFrame, events: pl.DataFrame, carrier_frac: float = 0.25) -> dict:
    """Share of ramps (and of |dP|) that have at least one carrier job."""
    has = je.filter(pl.col("frac") >= carrier_frac).select("i").unique().with_columns(pl.lit(True).alias("has"))
    e = events.join(has, on="i", how="left").with_columns(pl.col("has").fill_null(False))
    w = e["abs_dP_kW"].to_numpy()
    return {"ramps": e.height, "share_with_carrier": float(e["has"].mean()) if e.height else float("nan"),
            "dP_share_with_carrier": float((w * e["has"].to_numpy()).sum() / w.sum()) if e.height else float("nan")}


# ----------------------------------------------------------------------------- features knowable at t
def rolling_sum_grouped(x: np.ndarray, group_start: np.ndarray, w: int) -> np.ndarray:
    """Sum of the last w rows (including the current one) within each group; rows sorted by group.

    group_start[k] is the row index where row k's group begins."""
    cs = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    k = np.arange(len(x))
    lo = np.maximum(k - w + 1, group_start)
    return cs[k + 1] - cs[lo]


def job_features(part_dir, g0: int, n: int, test_start: int, first_carrier: dict, horizons=(1, 5, 15),
                 nparts: int = 8, vol_w: int = 30, swing_w: int = 60, swing_kw: float = 0.5) -> dict:
    """Per-minute features from the jobs running at minute i (all knowable at the end of minute i).

    first_carrier: {h: DataFrame(id_job, first_i)} - first ramp origin where the job was a carrier.
    Returns arrays [n]: churn1_kW (sum over jobs of |P_j(i) - P_j(i-1)|), vol30_sum_kW / vol30_max_kW
    (per-job mean |1-min change| over its last vol_w minutes), n_swing / P_swing_kW (jobs with a change
    >= swing_kw within their last swing_w minutes, and their power), n_jobs, and per h: K{h}_kW / NK{h}
    (power / count of running jobs that were carriers of a ramp fully observed by i).
    Jobs are processed in nparts hash partitions so that memory stays small.
    """
    files = [str(f) for f in sorted(Path(part_dir).glob("jobmin_*.parquet"))]
    out = {k: np.zeros(n) for k in ("churn1_kW", "vol30_sum_kW", "vol30_max_kW", "n_swing", "P_swing_kW",
                                    "n_jobs")}
    for h in horizons:
        out[f"K{h}_kW"] = np.zeros(n)
        out[f"NK{h}"] = np.zeros(n)
    for part in range(nparts):
        t0 = time.time()
        jm = (pl.scan_parquet(files)
                .filter((pl.col("id_job").hash(seed=0) % nparts) == part)
                .filter(pl.col("minute_epoch") < test_start)
                .group_by("id_job", "minute_epoch").agg(pl.col("P_W").sum())
                .with_columns(((pl.col("minute_epoch") - g0) // 60).cast(pl.Int64).alias("i"))
                .filter((pl.col("i") >= 0) & (pl.col("i") < n))
                .sort("id_job", "i").collect())
        if jm.height == 0:
            continue
        i = jm["i"].to_numpy()
        P = jm["P_W"].to_numpy().astype(np.float64)
        jid = jm["id_job"].to_numpy()
        new = np.ones(len(i), dtype=bool)
        new[1:] = jid[1:] != jid[:-1]
        gs = np.maximum.accumulate(np.where(new, np.arange(len(i)), 0))
        cons = np.zeros(len(i), dtype=bool)
        cons[1:] = (~new[1:]) & (i[1:] - i[:-1] == 1)
        d1 = np.zeros(len(i))
        d1[1:] = np.abs(P[1:] - P[:-1])
        d1[~cons] = 0.0
        cnt = rolling_sum_grouped(cons.astype(float), gs, vol_w)
        vol = rolling_sum_grouped(d1, gs, vol_w) / np.maximum(cnt, 1.0)
        swing = rolling_sum_grouped((d1 >= 1000 * swing_kw).astype(float), gs, swing_w) > 0
        out["churn1_kW"] += np.bincount(i, weights=d1, minlength=n) / 1000
        out["vol30_sum_kW"] += np.bincount(i, weights=vol, minlength=n) / 1000
        np.maximum.at(out["vol30_max_kW"], i, vol / 1000)
        out["n_swing"] += np.bincount(i, weights=swing.astype(float), minlength=n)
        out["P_swing_kW"] += np.bincount(i, weights=P * swing, minlength=n) / 1000
        out["n_jobs"] += np.bincount(i, minlength=n)
        for h in horizons:
            fc = jm.select("id_job").join(first_carrier[h], on="id_job", how="left")["first_i"]
            fc = fc.fill_null(np.iinfo(np.int64).max // 2).to_numpy().astype(np.int64)
            known = i >= fc + h
            out[f"K{h}_kW"] += np.bincount(i, weights=P * known, minlength=n) / 1000
            out[f"NK{h}"] += np.bincount(i, weights=known.astype(float), minlength=n)
        log(f"features part {part + 1}/{nparts}: {jm.height:,} job-minutes, {time.time() - t0:.0f} s")
    return out


def site_features(P_kW: np.ndarray) -> dict:
    """Site-level features from the total series only (what the forecasting models see as lags)."""
    P = np.nan_to_num(P_kW)
    d1 = np.zeros(len(P))
    d1[1:] = np.abs(P[1:] - P[:-1])
    gs = np.zeros(len(P), dtype=np.int64)
    return {"site_d1_kW": d1,
            "site_vol5_kW": rolling_sum_grouped(d1, gs, 5) / 5,
            "site_vol30_kW": rolling_sum_grouped(d1, gs, 30) / 30}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank AUC (ties averaged), numpy only."""
    y = np.asarray(y).astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = np.asarray(s)[order]
    ranks = np.empty(len(s))
    # average ranks over ties
    _, start, counts = np.unique(ss, return_index=True, return_counts=True)
    avg = start + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# ----------------------------------------------------------------------------- self test
def self_test(verbose: bool = True) -> None:
    """Synthetic checks: per-job contributions sum to the atlas decomposition; concentration,
    repetition, features and AUC on hand-made cases."""
    rng = np.random.default_rng(1)
    g0 = 1_600_000_020 // 60 * 60
    rows, jobs = [], []
    for j in range(30):
        st = g0 + 60 * int(rng.integers(-20, 250))
        dur = int(rng.integers(2, 120))
        jobs.append({"id_job": str(500 + j), "submit_fc": st - 60 * int(rng.integers(0, 20)), "start_fc": st,
                     "endcat": int(rng.choice([CI["end_completed"], CI["end_cancelled"]]))})
        for gpu in range(int(rng.integers(1, 4))):
            for q in range(dur):
                if q == dur // 2 and gpu == 1:
                    continue  # a telemetry gap
                rows.append({"gpu_index": gpu, "minute_epoch": st + 60 * q, "power_W": float(rng.uniform(30, 250)),
                             "n_samples": 560, "file": f"{500 + j}-r1-n{gpu % 2}.csv"})
    df = ra.add_weights(pl.DataFrame(rows), 560.0)
    jb = pl.DataFrame(jobs).with_columns(pl.col("endcat").cast(pl.Int8))
    n = 400
    C, tot, _, _ = ra.decompose(df, jb, g0, n, (1, 5, 15))
    mask = {h: rng.random(n) < 0.5 for h in (1, 5, 15)}
    jobmin, contrib = job_pass(df, jb, g0, n, (1, 5, 15), mask)
    for h in (1, 5, 15):
        s = contrib.filter(pl.col("h") == h).group_by("i", "cat").agg(pl.col("W").sum())
        M = np.zeros((len(CATS), n))
        M[s["cat"].to_numpy(), s["i"].to_numpy()] = s["W"].to_numpy()
        assert np.abs(M[:, mask[h]] - C[h][:, mask[h]]).max() < 1e-9, h
        assert np.abs(M[:, ~mask[h]]).max() == 0.0
    jt = jobmin.with_columns(((pl.col("minute_epoch") - g0) // 60).alias("i")).filter(
        (pl.col("i") >= 0) & (pl.col("i") < n)).group_by("i").agg(pl.col("P_W").sum())
    T = np.zeros(n)
    T[jt["i"].to_numpy()] = jt["P_W"].to_numpy()
    assert np.abs(T - tot).max() < 1e-9

    # concentration / repetition on a hand-made case: ramp at i=10 (+10 kW) driven by job A (8) and B (3, -1 C)
    ev = pl.DataFrame({"i": [10, 100, 300], "minute_epoch": [0, 0, 0], "split": ["train", "train", "val"],
                       "P_kW": [30.0] * 3, "dP_md_kW": [10.0, -5.0, 4.0], "ramp99": [1, 0, 0]}).with_columns(
        pl.col("i").cast(pl.Int32), pl.when(pl.col("dP_md_kW") >= 0).then(pl.lit("up")).otherwise(pl.lit("down"))
        .alias("direction"), pl.col("dP_md_kW").abs().alias("abs_dP_kW"))
    co = pl.DataFrame({"h": [5] * 6, "i": [10, 10, 10, 100, 300, 300],
                       "id_job": ["A", "B", "C", "A", "A", "D"], "cat": [CI["cont_old"]] * 6,
                       "W": [8000.0, 3000.0, -1000.0, -4000.0, 1000.0, 2000.0]}).with_columns(
        pl.col("h").cast(pl.Int8), pl.col("i").cast(pl.Int32), pl.col("cat").cast(pl.Int8))
    je = job_events(co, ev, 5)
    cc = concentration(je, ev).sort("i")
    assert abs(cc["top1"][0] - 0.8) < 1e-12 and abs(cc["top5"][0] - 1.1) < 1e-12
    assert abs(cc["net_share"][0] - 1.0) < 1e-12 and cc["n50"][0] == 1
    assert abs(cc["top1"][1] - 0.8) < 1e-12 and cc["n50"][2] == 1
    info = pl.DataFrame({"id_job": ["A", "B", "C", "D"], "id_user": ["u1", "u2", "u3", "u2"]})
    rep = repetition(je, info, 5, 0.25, gaps=(None,)).filter(pl.col("split") == "train+val")
    # carriers: (10,A 8), (10,B 3), (100,A 4), (300,A 1? no: 1/4 = .25 yes), (300,D 2)
    # prior_job: (100,A) and (300,A) -> (4 + 1) / (8 + 3 + 4 + 1 + 2)
    assert abs(rep["power_share_prior_job"][0] - 5 / 18) < 1e-12, rep
    # prior_user adds (300, D) via user u2 (B at 10)
    assert abs(rep["power_share_prior_user"][0] - 7 / 18) < 1e-12, rep
    _, st = lorenz(je, info)
    assert st["n_for_50pct"] == 1 and abs(st["share_top1"] - 13 / 18) < 1e-12
    assert abs(carrier_cover(je, ev)["share_with_carrier"] - 1.0) < 1e-12

    # features: one job steps up 2 kW at i=5, second job flat; first_carrier of job "x" at i=3 with h=1
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"job_ramps_selftest_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    pw = [1000.0] * 5 + [3000.0] * 5
    pl.DataFrame({"id_job": ["x"] * 10 + ["y"] * 10, "minute_epoch": [g0 + 60 * k for k in range(10)] * 2,
                  "P_W": pw + [500.0] * 10, "n_streams": [1] * 20}).write_parquet(tmp / "jobmin_0000.parquet")
    fcar = {1: pl.DataFrame({"id_job": ["x"], "first_i": [3]}).with_columns(pl.col("first_i").cast(pl.Int64))}
    F = job_features(tmp, g0, 12, g0 + 60 * 100, fcar, horizons=(1,), nparts=2, vol_w=3, swing_w=2,
                     swing_kw=1.0)
    assert abs(F["churn1_kW"][5] - 2.0) < 1e-12 and F["churn1_kW"][4] == 0 and F["churn1_kW"][6] == 0
    assert abs(F["vol30_sum_kW"][5] - 2 / 3) < 1e-12 and abs(F["vol30_sum_kW"][7] - 2 / 3) < 1e-12
    assert abs(F["vol30_sum_kW"][8]) < 1e-12 and abs(F["vol30_max_kW"][6] - 2 / 3) < 1e-12
    assert F["n_swing"][5] == 1 and F["n_swing"][6] == 1 and F["n_swing"][7] == 0
    assert F["K1_kW"][3] == 0 and abs(F["K1_kW"][4] - 1.0) < 1e-12 and F["NK1"][9] == 1 and F["n_jobs"][0] == 2
    assert F["n_jobs"][10] == 0
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    assert abs(auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) - 0.75) < 1e-12
    assert abs(auc(np.array([0, 1, 0, 1]), np.array([1, 1, 1, 1])) - 0.5) < 1e-12
    if verbose:
        print("job_ramps self_test passed: per-job contributions = atlas decomposition (h = 1, 5, 15, masked), "
              "job-minute totals, concentration, Lorenz, repetition, carrier cover, features, AUC")
