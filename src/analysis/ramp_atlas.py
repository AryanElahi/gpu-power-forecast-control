"""ramp_atlas.py: exact decomposition of GPU power changes into job-event categories (ramp atlas).

For a forecast origin t (minute start, file clock) and horizon h minutes, the change of the series
    dP_h(t) = P(t + h) - P(t),    P(m) = sum over streams s of p_s(m),   p_s(m) = power_W * w
is split exactly over streams: dP_h(t) = sum_s [p_s(t + h) - p_s(t)], with p_s = 0 outside the stream.
Weights w follow build_series.py v3 (interior minute 1; first/last minute min(n_samples / full, 1),
full = the stream's median interior n_samples, fallback the global median of interior minutes), so the
stream totals reproduce the series used for modelling.

Each stream's term at origin t gets one category (stream = one GPU of one job, minutes m0..m1):
  start_queued   stream begins in (t, t+h]; its job was submitted before the end of minute t (t + 60 s)
  start_new      stream begins in (t, t+h]; job submitted at or after t + 60 s (not knowable at t)
  cont_young     stream runs at t and t + h; job age at t + 60 s below `young_s` (default 10 min)
  cont_old       stream runs at t and t + h; older job (or job missing from the log)
  cont_gap       stream's lifetime covers t and t + h but one of the two minutes has no telemetry row
                 (a gap inside the stream, so the change is a recording artefact or an unobserved minute)
  end_deadline   stream ends in [t, t+h) and the job ended within `deadline_tol_s` of start + time limit
  end_completed  stream ends, job state COMPLETED (3), not at its deadline
  end_cancelled  stream ends, job state CANCELLED (4)
  end_failed     stream ends, job state FAILED (5), NODE_FAIL (7) or OUT_OF_MEMORY (11)
  end_other      stream ends, any other state (e.g. TIMEOUT far from the limit, missing job)
The job state is used only to label the past (diagnosis); it is never a feature.
Null power values in a stream minute count as 0 W, exactly as the series (polars sums skip nulls).

Slurm times are true UTC and are converted to the file clock (America/New_York wall clock as naive
epoch seconds) exactly as in src/data/build_log_features.py.

The module only needs numpy and polars, so it runs on Google Colab as a single uploaded file.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

CATS = ["start_queued", "start_new", "cont_young", "cont_old", "cont_gap",
        "end_deadline", "end_completed", "end_cancelled", "end_failed", "end_other"]
CI = {c: i for i, c in enumerate(CATS)}
BUCKETS = {  # hypothesis buckets for discussion, not results
    "knowable_at_t": ["start_queued", "end_deadline", "cont_young"],
    "partly": ["end_completed"],
    "not_from_log": ["start_new", "end_cancelled", "end_failed", "end_other", "cont_old"],
    "telemetry_gap": ["cont_gap"],
}
GPU_RE = r"(?:^|,)100[12]=(\d+)"
UNLIMITED = 4294967295
STREAM_COLS = ["gpu_index", "minute_epoch", "power_W", "n_samples", "file"]
NOTICE_BINS_MIN = [0, 1, 5, 15, 60, 240, np.inf]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- Slurm log
def log_to_file_clock(col: pl.Expr) -> pl.Expr:
    return (pl.from_epoch(col, time_unit="s").dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York").dt.replace_time_zone(None).dt.epoch("s"))


def load_jobs(log_path, deadline_tol_s: int = 120) -> pl.DataFrame:
    """One row per job: id (string), times in the file clock, time limit, state, end category index."""
    d = (pl.read_csv(log_path, infer_schema_length=0,
                     columns=["id_job", "tres_alloc", "time_submit", "time_start", "time_end",
                              "timelimit", "state"])
         .with_columns(pl.col("tres_alloc").str.extract(GPU_RE, 1).cast(pl.Int64).alias("n_gpu"),
                       *[pl.col(c).cast(pl.Int64) for c in ("time_submit", "time_start", "time_end",
                                                             "timelimit", "state")])
         .with_columns(log_to_file_clock(pl.col("time_submit")).alias("submit_fc"),
                       log_to_file_clock(pl.col("time_start")).alias("start_fc"),
                       log_to_file_clock(pl.col("time_end")).alias("end_fc"),
                       pl.when(pl.col("timelimit") < UNLIMITED).then(pl.col("timelimit") * 60)
                       .otherwise(None).alias("limit_s")))
    at_deadline = ((pl.col("end_fc") - (pl.col("start_fc") + pl.col("limit_s"))).abs()
                   <= deadline_tol_s).fill_null(False)
    st = pl.col("state")
    endcat = (pl.when(at_deadline).then(CI["end_deadline"])
              .when(st == 3).then(CI["end_completed"])
              .when(st == 4).then(CI["end_cancelled"])
              .when(st.is_in([5, 7, 11])).then(CI["end_failed"])
              .otherwise(CI["end_other"]))
    return (d.with_columns(at_deadline.alias("at_deadline"), endcat.cast(pl.Int8).alias("endcat"))
             .select("id_job", "n_gpu", "submit_fc", "start_fc", "end_fc", "limit_s", "state",
                     "at_deadline", "endcat")
             .unique("id_job", keep="first"))


# ----------------------------------------------------------------------------- consolidation
def _read_stream(path: str, retries: int = 3):
    for k in range(retries):
        try:
            return pl.read_parquet(path, columns=STREAM_COLS)
        except Exception as e:  # Drive I/O errors are transient
            err = e
            time.sleep(1 + 2 * k)
    return err


def _interior(df: pl.DataFrame) -> pl.DataFrame:
    key = ["file", "gpu_index"]
    return (df.with_columns(pl.col("minute_epoch").min().over(key).alias("m0"),
                            pl.col("minute_epoch").max().over(key).alias("m1"))
              .with_columns(((pl.col("minute_epoch") > pl.col("m0")) &
                             (pl.col("minute_epoch") < pl.col("m1"))).alias("interior")))


def consolidate(files: list[str], out_dir, batch: int = 4000, workers: int = 32) -> dict:
    """Merge many small stream Parquets into large batch files (resumable).

    files must be a fixed, sorted list; batch k holds files[k*batch:(k+1)*batch] (whole streams).
    Writes batch_KKKK.parquet and batch_KKKK.json (file count, rows, failures, interior n_samples
    histogram for the global median). Existing batches are skipped.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = (len(files) + batch - 1) // batch
    t_all = time.time()
    for k in range(nb):
        pq, js = out_dir / f"batch_{k:04d}.parquet", out_dir / f"batch_{k:04d}.json"
        if pq.exists() and js.exists():
            continue
        t0 = time.time()
        chunk = files[k * batch:(k + 1) * batch]
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(_read_stream, chunk))
        ok = [r for r in res if isinstance(r, pl.DataFrame) and r.height]
        failed = [f for f, r in zip(chunk, res) if not isinstance(r, pl.DataFrame)]
        df = pl.concat([r.with_columns(pl.col("gpu_index").cast(pl.Int64),
                                       pl.col("minute_epoch").cast(pl.Int64),
                                       pl.col("power_W").cast(pl.Float64),
                                       pl.col("n_samples").cast(pl.Int64),
                                       pl.col("file").cast(pl.Utf8)) for r in ok])
        df = _interior(df)
        hist = (df.filter(pl.col("interior")).group_by("n_samples").len()
                  .sort("n_samples"))
        df.select(STREAM_COLS).write_parquet(str(pq) + ".tmp")
        os.replace(str(pq) + ".tmp", pq)
        js.write_text(json.dumps({"batch": k, "files": len(chunk), "read": len(ok),
                                  "failed": failed, "rows": df.height,
                                  "hist_n": hist["n_samples"].to_list(),
                                  "hist_c": hist["len"].to_list()}))
        done = k + 1
        el = time.time() - t_all
        log(f"batch {k + 1}/{nb}: {len(ok):,} files, {df.height:,} rows, {len(failed)} failed, "
            f"{time.time() - t0:.0f} s")
        if failed:
            log(f"  failed files (retry later by deleting nothing; listed in {js.name})")
    return summary_batches(out_dir)


def summary_batches(out_dir) -> dict:
    out_dir = Path(out_dir)
    metas = [json.loads(p.read_text()) for p in sorted(out_dir.glob("batch_*.json"))]
    vals: dict[int, int] = {}
    for m in metas:
        for v, c in zip(m["hist_n"], m["hist_c"]):
            vals[v] = vals.get(v, 0) + c
    return {"batches": len(metas), "files_read": sum(m["read"] for m in metas),
            "files_failed": sum(len(m["failed"]) for m in metas),
            "failed_list": [f for m in metas for f in m["failed"]],
            "rows": sum(m["rows"] for m in metas), "global_full": median_from_hist(vals)}


def median_from_hist(vals: dict) -> float:
    """Exact median of the integer values described by {value: count} (mean of the two middle ones)."""
    if not vals:
        return float("nan")
    v = np.array(sorted(vals))
    c = np.array([vals[x] for x in v], dtype=np.int64)
    n = int(c.sum())
    cum = np.cumsum(c)
    lo = v[np.searchsorted(cum, (n - 1) // 2 + 1)]
    hi = v[np.searchsorted(cum, n // 2 + 1)]
    return float((lo + hi) / 2)


# ----------------------------------------------------------------------------- weights + decomposition
def add_weights(df: pl.DataFrame, global_full: float) -> pl.DataFrame:
    """v3 weights; df holds whole streams. Returns rows with p = power_W * w (W) and m0, m1."""
    key = ["file", "gpu_index"]
    df = _interior(df)
    full = pl.coalesce(pl.when(pl.col("interior")).then(pl.col("n_samples")).median().over(key),
                       pl.lit(float(global_full)))
    return (df.with_columns(full.alias("full"))
              .with_columns(pl.when(pl.col("interior")).then(pl.lit(1.0))
                            .otherwise((pl.col("n_samples") / pl.col("full")).clip(upper_bound=1.0))
                            .alias("w"))
              .with_columns((pl.col("power_W") * pl.col("w")).fill_nan(None).fill_null(0.0).alias("p"),
                            pl.col("file").str.split("-").list.first().alias("id_job")))


def decompose(df: pl.DataFrame, jobs: pl.DataFrame, g0: int, n: int, horizons=(1, 5, 15),
              young_s: int = 600, notice_masks: dict | None = None):
    """Per-minute category contributions (W) for one weighted batch.

    Returns (contrib {h: array [len(CATS), n]}, total array [n] of P, notice {h: array [len(bins)-1]},
    n_missing_job_rows). Grid minute i covers g0 + 60 i.
    """
    d = df.join(jobs.select("id_job", "submit_fc", "start_fc", "endcat"), on="id_job", how="left")
    miss = int(d["endcat"].null_count())
    m = d["minute_epoch"].to_numpy()
    p = d["p"].to_numpy().astype(np.float64)
    m0, m1 = d["m0"].to_numpy(), d["m1"].to_numpy()
    sub = d["submit_fc"].fill_null(np.iinfo(np.int64).max).to_numpy()
    sta = np.asarray(d["start_fc"].cast(pl.Float64).fill_null(np.nan).to_numpy())
    endc = d["endcat"].fill_null(CI["end_other"]).to_numpy().astype(np.int64)

    # stream-minute keys for gap detection (does the same stream have a row h minutes later / earlier?)
    sid = d.select(pl.struct("file", "gpu_index").rank("dense").alias("s"))["s"].to_numpy().astype(np.int64)
    kbase = int(m.min()) if len(m) else 0
    key = sid * 10_000_000 + (m - kbase) // 60
    skey = np.sort(key)

    def _has(k):
        j = np.searchsorted(skey, k)
        return (j < len(skey)) & (skey[np.minimum(j, len(skey) - 1)] == k)

    total = np.zeros(n)
    i = (m - g0) // 60
    ok = (i >= 0) & (i < n)
    total += np.bincount(i[ok], weights=p[ok], minlength=n)

    contrib, notice = {}, {}
    nb = len(NOTICE_BINS_MIN) - 1
    for h in horizons:
        hs = 60 * h
        arr = np.zeros((len(CATS), n))
        # term A: -p_s(t) at t = m
        tA = m
        age = (tA + 60) - sta
        young = np.nan_to_num(age, nan=np.inf) < young_s
        cont = np.where(young, CI["cont_young"], CI["cont_old"])
        cat = np.where(m + hs > m1, endc, np.where(_has(key + h), cont, CI["cont_gap"]))
        # term B: +p_s(t + h) at t = m - h
        tB = m - hs
        ageB = (tB + 60) - sta
        youngB = np.nan_to_num(ageB, nan=np.inf) < young_s
        queued = sub < tB + 60  # submitted strictly before the end of minute t
        contB = np.where(youngB, CI["cont_young"], CI["cont_old"])
        catB = np.where(tB < m0, np.where(queued, CI["start_queued"], CI["start_new"]),
                        np.where(_has(key - h), contB, CI["cont_gap"]))
        iA, iB = (tA - g0) // 60, (tB - g0) // 60
        okA, okB = (iA >= 0) & (iA < n), (iB >= 0) & (iB < n)
        for c in range(len(CATS)):
            sa, sb = okA & (cat == c), okB & (catB == c)
            if sa.any():
                arr[c] -= np.bincount(iA[sa], weights=p[sa], minlength=n)
            if sb.any():
                arr[c] += np.bincount(iB[sb], weights=p[sb], minlength=n)
        contrib[h] = arr
        hist = np.zeros(nb)
        if notice_masks is not None and h in notice_masks:
            sel = okB & (catB == CI["start_queued"])
            sel[sel] = notice_masks[h][iB[sel]]
            if sel.any():
                lead_min = ((tB[sel] + 60) - sub[sel]) / 60.0
                b = np.clip(np.searchsorted(NOTICE_BINS_MIN, lead_min, side="right") - 1, 0, nb - 1)
                hist += np.bincount(b, weights=p[sel], minlength=nb)
        notice[h] = hist
    return contrib, total, notice, miss


def run_decomposition(batch_dir, jobs: pl.DataFrame, g0: int, n: int, global_full: float,
                      part_dir, horizons=(1, 5, 15), notice_masks=None, young_s: int = 600):
    """One pass over all batch files; per-batch partial results saved (resumable); returns the sums."""
    batch_dir, part_dir = Path(batch_dir), Path(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(batch_dir.glob("batch_*.parquet"))
    for k, pq in enumerate(paths):
        out = part_dir / (pq.stem + "_part.npz")
        if out.exists():
            continue
        t0 = time.time()
        df = add_weights(pl.read_parquet(pq), global_full)
        contrib, total, notice, miss = decompose(df, jobs, g0, n, horizons, young_s, notice_masks)
        np.savez_compressed(str(out) + ".tmp.npz", total=total, miss=np.array([miss]),
                            **{f"c{h}": contrib[h] for h in horizons},
                            **{f"n{h}": notice[h] for h in horizons})
        os.replace(str(out) + ".tmp.npz", out)
        log(f"part {k + 1}/{len(paths)}: {df.height:,} rows, {miss:,} rows without job, "
            f"{time.time() - t0:.0f} s")
    tot = np.zeros(n)
    C = {h: np.zeros((len(CATS), n)) for h in horizons}
    N = {h: np.zeros(len(NOTICE_BINS_MIN) - 1) for h in horizons}
    miss = 0
    for pq in paths:
        z = np.load(part_dir / (pq.stem + "_part.npz"))
        tot += z["total"]
        miss += int(z["miss"][0])
        for h in horizons:
            C[h] += z[f"c{h}"]
            N[h] += z[f"n{h}"]
    return C, tot, N, miss


# ----------------------------------------------------------------------------- statistics
def minute_table(C: dict, tot: np.ndarray, g0: int, n: int, h: int) -> pl.DataFrame:
    """One row per origin minute: total change from the streams and each category (kW)."""
    hs = h
    d_tot = np.full(n, np.nan)
    d_tot[:n - hs] = (tot[hs:] - tot[:-hs]) / 1000.0
    cols = {"minute_epoch": g0 + 60 * np.arange(n, dtype=np.int64), "dP_streams_kW": d_tot}
    for c in CATS:
        cols[c] = C[h][CI[c]] / 1000.0
    return pl.DataFrame(cols)


def attach_labels(mt: pl.DataFrame, md: pl.DataFrame, h: int) -> pl.DataFrame:
    """Join with model_dataset: true change from P_kW, split, ramp labels (test excluded later)."""
    lab = md.select("minute_epoch", "P_kW", f"split_h{h}", f"ramp_h{h}", f"ramp99_h{h}")
    fut = md.select((pl.col("minute_epoch") - 60 * h).alias("minute_epoch"), pl.col("P_kW").alias("P_fut"))
    return (mt.join(lab, on="minute_epoch", how="left").join(fut, on="minute_epoch", how="left")
              .with_columns((pl.col("P_fut") - pl.col("P_kW")).alias("dP_md_kW"))
              .rename({f"split_h{h}": "split", f"ramp_h{h}": "ramp", f"ramp99_h{h}": "ramp99"}))


def shares(t: pl.DataFrame, h: int, cats=None) -> pl.DataFrame:
    """Aligned shares per (split, direction, tier): sum_c contribution * sign(dP) / sum |dP|.
    `cats`: category columns (default CATS; other sites may add e.g. "idle")."""
    cats = CATS if cats is None else list(cats)
    d = (t.filter(pl.col("ramp").is_not_null() & pl.col("split").is_in(["train", "val"]))
          .with_columns(pl.when(pl.col("dP_md_kW") >= 0).then(pl.lit("up")).otherwise(pl.lit("down"))
                        .alias("direction"),
                        pl.when(pl.col("ramp99") == 1).then(pl.lit("ramp_p99"))
                        .when(pl.col("ramp") == 1).then(pl.lit("ramp_p95_only"))
                        .otherwise(pl.lit("normal")).alias("tier"),
                        pl.col("dP_md_kW").sign().alias("sgn")))
    rows = []
    groups = [("all_ramps", pl.col("ramp") == 1), ("ramp_p99", pl.col("ramp99") == 1),
              ("normal", pl.col("ramp") == 0)]
    for split in ["train", "val", "train+val"]:
        for direction in ["up", "down", "both"]:
            base = d if split == "train+val" else d.filter(pl.col("split") == split)
            if direction != "both":
                base = base.filter(pl.col("direction") == direction)
            for gname, cond in groups:
                g = base.filter(cond)
                denom = float(g["dP_md_kW"].abs().sum())
                row = {"h": h, "split": split, "direction": direction, "group": gname,
                       "n": g.height, "sum_abs_dP_kW": denom}
                for c in cats:
                    row[c] = float((g[c] * g["sgn"]).sum()) / denom if denom > 0 else float("nan")
                for b, cs in BUCKETS.items():
                    row["bucket_" + b] = sum(row[c] for c in cs)
                rows.append(row)
    return pl.DataFrame(rows)


def dominant(t: pl.DataFrame, h: int, cats=None) -> pl.DataFrame:
    """For each ramp (train + val): category with the largest aligned contribution; counts."""
    cats = CATS if cats is None else list(cats)
    d = t.filter((pl.col("ramp") == 1) & pl.col("split").is_in(["train", "val"]))
    if d.height == 0:
        return pl.DataFrame({"h": [], "split": [], "direction": [], "dominant": [], "n": []})
    a = np.column_stack([d[c].to_numpy() for c in cats]) * np.sign(d["dP_md_kW"].to_numpy())[:, None]
    dom = np.array(cats)[np.argmax(a, axis=1)]
    frac = a.max(axis=1) / np.abs(d["dP_md_kW"].to_numpy())
    out = d.select("split").with_columns(
        pl.Series("direction", np.where(d["dP_md_kW"].to_numpy() >= 0, "up", "down")),
        pl.Series("dominant", dom), pl.Series("dom_frac", frac))
    return (out.group_by("split", "direction", "dominant")
               .agg(pl.len().alias("n"), pl.col("dom_frac").median().alias("median_frac_of_dP"))
               .with_columns(pl.lit(h).alias("h"))
               .sort("split", "direction", "n", descending=[False, False, True]))


def top_events(t: pl.DataFrame, h: int, k: int = 15, cats=None) -> pl.DataFrame:
    cats = CATS if cats is None else list(cats)
    d = t.filter((pl.col("ramp") == 1) & pl.col("split").is_in(["train", "val"]))
    return (d.with_columns(pl.col("dP_md_kW").abs().alias("_a")).sort("_a", descending=True).head(k)
             .with_columns(pl.from_epoch("minute_epoch", time_unit="s").alias("minute_local"))
             .select(["minute_local", "split", "P_kW", "dP_md_kW", *cats]))


# ----------------------------------------------------------------------------- self test
def self_test(verbose: bool = True) -> None:
    """Synthetic checks: identity, categories, weights, median, notice bins."""
    rng = np.random.default_rng(0)
    g0 = 1_600_000_020 // 60 * 60
    rows, jobs = [], []
    for j in range(40):
        st = g0 + 60 * int(rng.integers(-30, 300))
        dur = int(rng.integers(1, 120))
        sub = st - 60 * int(rng.integers(0, 30))
        jobs.append({"id_job": str(1000 + j), "submit_fc": sub, "start_fc": st,
                     "endcat": int(rng.choice([CI["end_completed"], CI["end_cancelled"], CI["end_deadline"]]))})
        for gpu in range(int(rng.integers(1, 3))):
            for q in range(dur):
                rows.append({"gpu_index": gpu, "minute_epoch": st + 60 * q,
                             "power_W": float(rng.uniform(30, 250)),
                             "n_samples": int(rng.integers(300, 581)) if q in (0, dur - 1) else 560,
                             "file": f"{1000 + j}-r1-n{gpu}.csv"})
    df = pl.DataFrame(rows)
    jb = pl.DataFrame(jobs).with_columns(pl.col("endcat").cast(pl.Int8))
    n = 400
    w = add_weights(df, 560.0)
    assert w.filter(pl.col("interior"))["w"].min() == 1.0
    assert w["w"].max() <= 1.0 and w["w"].min() > 0
    C, tot, N, miss = decompose(w, jb, g0, n, (1, 5, 15))
    assert miss == 0
    for h in (1, 5, 15):
        lhs = C[h].sum(axis=0)[:n - h]
        rhs = tot[h:] - tot[:-h]
        err = np.abs(lhs - rhs).max()
        assert err < 1e-6, (h, err)
        # no start contributions can be negative, no end contributions positive
        assert (C[h][CI["start_queued"]] >= -1e-9).all() and (C[h][CI["start_new"]] >= -1e-9).all()
        for c in ("end_deadline", "end_completed", "end_cancelled", "end_failed", "end_other"):
            assert (C[h][CI[c]] <= 1e-9).all()
    # a job submitted long before is queued; one submitted at start minute is queued at t = start - 60 only if
    one = pl.DataFrame([{"gpu_index": 0, "minute_epoch": g0 + 600 + 60 * q, "power_W": 100.0,
                         "n_samples": 560, "file": "7-r1-n0.csv"} for q in range(5)])
    for sub, expect in [(g0, "start_queued"), (g0 + 600, "start_new")]:
        jb1 = pl.DataFrame({"id_job": ["7"], "submit_fc": [sub], "start_fc": [g0 + 600],
                            "endcat": [CI["end_completed"]]}).with_columns(pl.col("endcat").cast(pl.Int8))
        C1, _, _, _ = decompose(add_weights(one, 560.0), jb1, g0, 40, (1,))
        # origin t = g0 + 540 (minute before the stream begins): +100 W in the expected category
        assert abs(C1[1][CI[expect], 9] - 100.0) < 1e-9, (sub, C1[1][:, 9])
        # origin t = g0 + 840 (last minute): -100 W, end_completed
        assert abs(C1[1][CI["end_completed"], 14] + 100.0) < 1e-9
        # interior origins: young job
        assert abs(C1[1][CI["cont_young"], 11]) < 1e-9
    # a missing minute inside a stream -> cont_gap; a null power counts as 0 W
    gap = one.filter(pl.col("minute_epoch") != g0 + 720).with_columns(
        pl.when(pl.col("minute_epoch") == g0 + 780).then(None).otherwise(pl.col("power_W")).alias("power_W"))
    jb1 = pl.DataFrame({"id_job": ["7"], "submit_fc": [g0], "start_fc": [g0 + 600],
                        "endcat": [CI["end_completed"]]}).with_columns(pl.col("endcat").cast(pl.Int8))
    Cg, Tg, _, _ = decompose(add_weights(gap, 560.0), jb1, g0, 40, (1,))
    assert np.isfinite(Cg[1]).all() and np.isfinite(Tg).all()
    assert abs(Cg[1][CI["cont_gap"], 11] + 100.0) < 1e-9   # t = 11 (g0+660): row at t+1 missing
    assert abs(Cg[1][CI["cont_gap"], 12]) < 1e-9          # t = 12 missing, t+1 = 13 null power -> 0
    lhs = Cg[1].sum(axis=0)[:39]; rhs = Tg[1:] - Tg[:-1]
    assert np.abs(lhs - rhs).max() < 1e-9
    assert median_from_hist({1: 1, 2: 1, 3: 1, 4: 1}) == 2.5 and median_from_hist({5: 3}) == 5.0
    mask = {1: np.ones(40, dtype=bool)}
    jb1 = pl.DataFrame({"id_job": ["7"], "submit_fc": [g0], "start_fc": [g0 + 600],
                        "endcat": [CI["end_completed"]]}).with_columns(pl.col("endcat").cast(pl.Int8))
    _, _, N1, _ = decompose(add_weights(one, 560.0), jb1, g0, 40, (1,), notice_masks=mask)
    assert abs(N1[1].sum() - 100.0) < 1e-9 and N1[1][2] == 100.0  # notice 10 min -> bin [5, 15)
    if verbose:
        print("self_test passed: identity (h = 1, 5, 15), sign rules, queue / new start, end, "
              "young job, telemetry gap, null power, weights, median, notice bins")
