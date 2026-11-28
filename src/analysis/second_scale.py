"""second_scale.py: second-level pilot on MIT Supercloud (notebook 33).

Question: the minute series hides everything faster than a minute. On a short window inside the validation
month, rebuild GPU power at 1-second resolution from the raw ~100 ms nvidia-smi files and ask:
  Q1 How large are sub-minute swings compared with minute-to-minute ramps? (spectrum, swings, |dP_h| sizes)
  Q2 Are second-scale ramps carried by a few jobs (unlike minute ramps, top-5 jobs = 33 % at h = 5 min)?
  Q3 Are they predictable beyond persistence from the site series, and does a per-node periodic signal
     (training iterations repeat with a period T) add information?
  plus a clock check: do nodes of one job agree in time (cross-correlation lag between nodes)?

Per raw file (one node of one job, all its GPUs; resumable): samples in the window -> mean per (GPU, second)
-> gaps up to GAP_FILL seconds forward-filled inside a GPU stream, longer gaps stay missing -> sum over the
node's GPUs -> periodic features: in blocks of BLOCK seconds, the period T of the previous complete block
(autocorrelation peak >= ACF_MIN at lag LAG_MIN..LAG_MAX) gives seas_h(t) = p(t + h - kT) - p(t) (with
k T >= h with the smallest k, so only past values are used). A node's power outside its span is 0 (job not running).

Times: file clock (New York wall time as epoch seconds), as the rest of the project. Only numpy and polars.
"""
from __future__ import annotations

import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl

BASE_URL = "https://mit-supercloud-dataset.s3.amazonaws.com/datacenter-challenge/202201/gpu"
HEADERS = {"User-Agent": "Mozilla/5.0"}
CHUNK = 4 * 1024 * 1024
H_SEC = (1, 5, 10, 30)
GAP_FILL = 5
BLOCK = 600
LAG_MIN, LAG_MAX = 2, 300
ACF_MIN = 0.5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- files
def select_files(batch_dir, desc: pl.DataFrame, w0: int, w1: int) -> pl.DataFrame:
    """Raw files (sub, name, size) with at least one minute in [w0 - 60, w1), from the atlas batches."""
    files = [str(f) for f in sorted(Path(batch_dir).glob("batch_*.parquet"))]
    used = (pl.scan_parquet(files).filter((pl.col("minute_epoch") >= w0 - 60) & (pl.col("minute_epoch") < w1))
              .select(pl.col("file").alias("name")).unique().collect())
    return used.join(desc, on="name", how="left").sort("name")


def fetch(row: dict, dest: Path, raw_src=None, retries: int = 5) -> None:
    """Get one raw CSV: copy from a local folder (tests) or download in HTTP Range chunks (< 8 MiB)."""
    if raw_src is not None:
        shutil.copy(Path(raw_src) / row["name"], dest)
        return
    url = f"{BASE_URL}/{row['sub']}/{row['name']}"
    size = int(row["size"])
    pos = dest.stat().st_size if dest.exists() else 0
    if pos > size:
        dest.unlink()
        pos = 0
    with open(dest, "ab") as fh:
        while pos < size:
            end = min(pos + CHUNK, size) - 1
            for attempt in range(retries):
                try:
                    req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={pos}-{end}"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        data = r.read()
                    if len(data) != end - pos + 1:
                        raise IOError(f"short read: {len(data)} bytes")
                    break
                except Exception:
                    if attempt == retries - 1:
                        raise
                    time.sleep(2 ** attempt)
            fh.write(data)
            pos = end + 1
    if dest.stat().st_size != size:
        raise IOError(f"size mismatch for {row['name']}")


# ----------------------------------------------------------------------------- one file
def _ffill_limited(a: np.ndarray, limit: int) -> np.ndarray:
    """Forward-fill NaN runs of length <= limit (longer runs stay NaN)."""
    a = a.copy()
    isn = np.isnan(a)
    if not isn.any():
        return a
    idx = np.where(~isn, np.arange(len(a)), -1)
    np.maximum.accumulate(idx, out=idx)
    # length of each NaN run, given to every element of the run
    edges = np.diff(np.r_[0, isn.astype(np.int8), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    runlen = np.zeros(len(a), dtype=np.int64)
    for s, e in zip(starts, ends):
        runlen[s:e] = e - s
    fill = isn & (idx >= 0) & (runlen <= limit)
    a[fill] = a[idx[fill]]
    return a


def period_of(x: np.ndarray, lag_min: int = LAG_MIN, lag_max: int = LAG_MAX, acf_min: float = ACF_MIN) -> int:
    """Dominant period (s) of a complete block: lag of the largest autocorrelation in [lag_min, lag_max]; 0 if weak."""
    x = x - x.mean()
    n = len(x)
    if n < 2 * lag_max or not np.isfinite(x).all() or x.std() == 0:
        return 0
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[: lag_max + 1]
    acf = acf / acf[0]
    k = lag_min + int(np.argmax(acf[lag_min: lag_max + 1]))
    return k if acf[k] >= acf_min else 0


def node_series(d: pl.DataFrame, hs=H_SEC, gap_fill: int = GAP_FILL, block: int = BLOCK) -> pl.DataFrame:
    """d: gpu_index, sec, p (per-second mean). Returns the node's per-second power and periodic features."""
    s0, s1 = int(d["sec"].min()), int(d["sec"].max())
    n = s1 - s0 + 1
    P = np.zeros(n)
    n_ok = np.zeros(n, dtype=np.int16)
    n_gap = np.zeros(n, dtype=np.int16)
    for (g,), part in d.group_by(["gpu_index"]):
        a0, a1 = int(part["sec"].min()), int(part["sec"].max())
        a = np.full(a1 - a0 + 1, np.nan)
        a[part["sec"].to_numpy() - a0] = part["p"].to_numpy()
        a = _ffill_limited(a, gap_fill)
        sl = slice(a0 - s0, a1 - s0 + 1)
        ok = np.isfinite(a)
        P[sl] += np.where(ok, a, 0.0)
        n_ok[sl] += ok
        n_gap[sl] += ~ok
    out = {"sec": np.arange(s0, s1 + 1, dtype=np.int32), "P_W": P.astype(np.float32), "n_ok": n_ok, "n_gap": n_gap}
    Pn = np.where(n_gap > 0, np.nan, P)
    period = np.zeros(n, dtype=np.int16)
    for b in range(block, n, block):                         # period of the previous complete block
        period[b: b + block] = period_of(Pn[b - block: b])
    t = np.arange(n)
    per = period.astype(np.int64)
    for h in hs:
        lag = per * np.ceil(h / np.maximum(per, 1)).astype(np.int64)   # smallest multiple of T that is >= h
        src = t + h - lag
        use = (per > 0) & (src >= 0)
        v = np.zeros(n)
        v[use] = Pn[src[use]] - Pn[use]
        out[f"seas{h}"] = np.nan_to_num(v).astype(np.float32)
    out["period"] = period
    return pl.DataFrame(out)


def reduce_file(raw_csv: Path, w0: int, w1: int, hs=H_SEC) -> pl.DataFrame | None:
    """Raw nvidia-smi CSV -> per-second node series inside [w0, w1) (sec = seconds since w0)."""
    d = (pl.scan_csv(raw_csv, infer_schema_length=10_000)
           .select(pl.col("timestamp").cast(pl.Float64, strict=False), pl.col("gpu_index").cast(pl.Int64, strict=False),
                   pl.col("power_draw_W").cast(pl.Float64, strict=False).alias("p"))
           .filter((pl.col("timestamp") >= w0) & (pl.col("timestamp") < w1) & pl.col("p").is_not_null())
           .with_columns((pl.col("timestamp") - w0).floor().cast(pl.Int32).alias("sec"))
           .group_by("gpu_index", "sec").agg(pl.col("p").mean())
           .collect(engine="streaming"))
    if d.height == 0:
        return None
    return node_series(d, hs)


def run_reduce(files: pl.DataFrame, w0: int, w1: int, red_dir, tmp_dir, raw_src=None, workers: int = 8) -> list[dict]:
    """Fetch and reduce every file (resumable: <name>.parquet or <name>.empty marks a file as done)."""
    red_dir, tmp_dir = Path(red_dir), Path(tmp_dir)
    red_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows = files.to_dicts()

    def one(row):
        stem = Path(row["name"]).stem
        out, empty = red_dir / f"{stem}.parquet", red_dir / f"{stem}.empty"
        if out.exists() or empty.exists():
            return "skipped"
        raw = tmp_dir / row["name"]
        fetch(row, raw, raw_src)
        df = reduce_file(raw, w0, w1)
        if df is None:
            empty.touch()
        else:
            df.write_parquet(str(out) + ".tmp")
            os.replace(str(out) + ".tmp", out)
        raw.unlink()
        return "done"

    failures, t0, n_done = [], time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, r): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                n_done += fut.result() == "done"
            except Exception as e:  # keep going; report at the end
                failures.append({"name": futs[fut]["name"], "error": repr(e)[:300]})
            if i % 50 == 0 or i == len(rows):
                log(f"files {i:,}/{len(rows):,}  reduced now {n_done:,}  failed {len(failures)}  {(time.time() - t0) / 60:.1f} min")
    return failures


# ----------------------------------------------------------------------------- site series
def reduced_files(red_dir) -> list[Path]:
    return sorted(Path(red_dir).glob("*.parquet"))


def job_of(path: Path) -> str:
    return path.stem.split("-")[0]


def site_series(red_dir, n: int, hs=H_SEC, gap_max: float = 0.01, files=None, s_from: int = 0) -> dict:
    """Sum over nodes per second for seconds s_from .. s_from + n - 1 (file seconds). valid: missing GPUs <= gap_max
    of active GPUs. files: reduced files to use (default: all in red_dir)."""
    acc = {k: np.zeros(n) for k in ["P_W", "n_ok", "n_gap", "n_nodes"] + [f"seas{h}" for h in hs]}
    for f in (reduced_files(red_dir) if files is None else files):
        d = pl.read_parquet(f)
        s = d["sec"].to_numpy().astype(np.int64) - s_from
        keep = (s >= 0) & (s < n)
        if not keep.any():
            continue
        s = s[keep]
        for k in ["P_W", "n_ok", "n_gap"] + [f"seas{h}" for h in hs]:
            acc[k] += np.bincount(s, weights=d[k].to_numpy()[keep].astype(np.float64), minlength=n)
        acc["n_nodes"] += np.bincount(s, minlength=n)
    act = acc["n_ok"] + acc["n_gap"]
    acc["valid"] = (acc["n_gap"] <= gap_max * np.maximum(act, 1)) & (act > 0)
    return acc


# ----------------------------------------------------------------------------- Q1
def _q(x, qs=(0.5, 0.95, 0.99)):
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, q)) if len(x) else float("nan") for q in qs]


def subminute_stats(P: np.ndarray, valid: np.ndarray, lags=(1, 5, 10, 30, 60), block: int = 3600) -> dict:
    """Sub-minute swings vs minute-to-minute changes, |dP| sizes per lag, spectral share below 60 s."""
    out = {}
    nm = len(P) // 60
    Pm = P[: nm * 60].reshape(nm, 60)
    vm = valid[: nm * 60].reshape(nm, 60).all(axis=1)
    swing = np.where(vm, Pm.max(axis=1) - Pm.min(axis=1), np.nan)
    mmean = np.where(vm, Pm.mean(axis=1), np.nan)
    dmin = np.abs(np.diff(mmean))
    out["swing_p50_W"], out["swing_p95_W"], out["swing_p99_W"] = _q(swing)
    out["minute_change_p50_W"], out["minute_change_p95_W"], out["minute_change_p99_W"] = _q(dmin)
    out["S1_ratio_p99"] = out["swing_p99_W"] / out["minute_change_p99_W"]
    for k in lags:
        ok = valid[k:] & valid[:-k]
        d = np.where(ok, np.abs(P[k:] - P[:-k]), np.nan)
        out[f"absdP_{k}s_p50_W"], out[f"absdP_{k}s_p95_W"], out[f"absdP_{k}s_p99_W"] = _q(d)
    num = den = 0.0
    for b in range(0, len(P) - block + 1, block):            # complete blocks (hours), linear trend removed
        x, v = P[b: b + block], valid[b: b + block]
        if not v.all():
            continue
        t = np.arange(block)
        x = x - np.polyval(np.polyfit(t, x, 1), t)
        S = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(block, 1.0)
        num += S[f > 1 / 60].sum()
        den += S[f > 0].sum()
    out["spectral_share_below_60s"] = num / den if den > 0 else float("nan")
    out["complete_hours"] = int(sum(valid[b: b + block].all() for b in range(0, len(P) - block + 1, block)))
    return out


# ----------------------------------------------------------------------------- Q2
def ramp_seconds(P: np.ndarray, valid: np.ndarray, h: int, q: float = 0.99) -> np.ndarray:
    """Seconds t (valid at t and t+h) with |P(t+h) - P(t)| above its q-quantile."""
    ok = valid[:-h] & valid[h:]
    d = np.abs(P[h:] - P[:-h])
    thr = np.quantile(d[ok], q)
    return np.flatnonzero(ok & (d > thr)).astype(np.int64)


def event_contribs(red_dir, events: dict) -> pl.DataFrame:
    """Per (h, t, job): p_job(t+h) - p_job(t), summed over the job's nodes (0 outside a node's span)."""
    rows = []
    for f in reduced_files(red_dir):
        d = pl.read_parquet(f, columns=["sec", "P_W", "n_gap"])
        s0 = int(d["sec"].min())
        p = d["P_W"].to_numpy().astype(np.float64)
        n = len(p)
        job = job_of(f)
        for h, t in events.items():
            a, b = t - s0, t + h - s0
            pa = np.where((a >= 0) & (a < n), p[np.clip(a, 0, n - 1)], 0.0)
            pb = np.where((b >= 0) & (b < n), p[np.clip(b, 0, n - 1)], 0.0)
            w = pb - pa
            nz = w != 0
            if nz.any():
                rows.append(pl.DataFrame({"h": np.full(nz.sum(), h, dtype=np.int16), "t": t[nz], "id_job": job, "W": w[nz]}))
    if not rows:
        return pl.DataFrame(schema={"h": pl.Int16, "t": pl.Int64, "id_job": pl.Utf8, "W": pl.Float64})
    return pl.concat(rows).group_by("h", "t", "id_job").agg(pl.col("W").sum())


def concentration(contrib: pl.DataFrame, P: np.ndarray) -> pl.DataFrame:
    """Per event: share of |dP| carried by the top-1 / top-5 jobs (aligned contributions), and jobs moving."""
    d = contrib.with_columns(pl.col("W").sum().over("h", "t").alias("dP"))
    d = d.with_columns((pl.col("W") * pl.col("dP").sign()).alias("a"))
    return (d.sort("a", descending=True)
             .group_by("h", "t").agg(pl.col("dP").first(), pl.col("a").head(1).sum().alias("A1"),
                                     pl.col("a").head(5).sum().alias("A5"), pl.len().alias("n_jobs_moving"))
             .with_columns((pl.col("A1") / pl.col("dP").abs()).alias("top1"), (pl.col("A5") / pl.col("dP").abs()).alias("top5")))


def concentration_summary(conc: pl.DataFrame) -> pl.DataFrame:
    w = pl.col("dP").abs()
    return (conc.group_by("h").agg(pl.len().alias("n_events"),
                                   ((pl.col("top1").clip(upper_bound=1) * w).sum() / w.sum()).alias("top1_wmean"),
                                   ((pl.col("top5").clip(upper_bound=1) * w).sum() / w.sum()).alias("top5_wmean"),
                                   pl.col("n_jobs_moving").median().alias("jobs_moving_median"),
                                   (pl.col("top1") >= 0.5).mean().alias("share_one_job_half"))
                .sort("h"))


# ----------------------------------------------------------------------------- Q2 follow-up: which jobs (notebook 36)
def event_contribs_jobs(red_dir, events: dict, files=None) -> pl.DataFrame:
    """As event_contribs, plus edge: True if a node of the job is outside its span at t or t + h (job start / end).
    files: reduced files to use (default: all in red_dir); event seconds in the same clock as the files."""
    rows = []
    for f in (reduced_files(red_dir) if files is None else files):
        d = pl.read_parquet(f, columns=["sec", "P_W"])
        s0 = int(d["sec"].min())
        p = d["P_W"].to_numpy().astype(np.float64)
        n = len(p)
        for h, t in events.items():
            a, b = t - s0, t + h - s0
            ina, inb = (a >= 0) & (a < n), (b >= 0) & (b < n)
            w = np.where(inb, p[np.clip(b, 0, n - 1)], 0.0) - np.where(ina, p[np.clip(a, 0, n - 1)], 0.0)
            edge = ina != inb
            nz = (w != 0) | edge
            if nz.any():
                rows.append(pl.DataFrame({"h": np.full(nz.sum(), h, dtype=np.int16), "t": t[nz], "id_job": job_of(f),
                                          "W": w[nz], "edge": edge[nz]}))
    if not rows:
        return pl.DataFrame(schema={"h": pl.Int16, "t": pl.Int64, "id_job": pl.Utf8, "W": pl.Float64, "edge": pl.Boolean})
    return pl.concat(rows).group_by("h", "t", "id_job").agg(pl.col("W").sum(), pl.col("edge").any())


def topk_contribs(files, cand: dict, sign: dict, k: int = 5) -> pl.DataFrame:
    """Low-memory version of event_contribs_jobs for many candidate seconds: per (h, t) only the k jobs with the
    largest aligned change W * sign, plus dP = W summed over all jobs (equals the site change). sign[h]: sign of the
    site change at the candidate seconds cand[h] (known from the site series). Memory ~ candidates * k, not
    candidates * jobs. Columns h, t, id_job, W, edge, dP; candidates where no job changed are left out."""
    by_job: dict[str, list[Path]] = {}
    for f in files:
        by_job.setdefault(job_of(Path(f)), []).append(Path(f))
    jobs = sorted(by_job)
    st = {h: {"tot": np.zeros(len(t)), "A": np.full((len(t), k), -np.inf), "J": np.full((len(t), k), -1, dtype=np.int32),
              "E": np.zeros((len(t), k), dtype=bool), "Wk": np.zeros((len(t), k))} for h, t in cand.items()}
    for ji, job in enumerate(jobs):
        acc = {h: [np.zeros(len(t)), np.zeros(len(t), dtype=bool)] for h, t in cand.items()}
        for f in by_job[job]:
            d = pl.read_parquet(f, columns=["sec", "P_W"])
            s0 = int(d["sec"].min())
            p = d["P_W"].to_numpy().astype(np.float64)
            n = len(p)
            for h, t in cand.items():
                lo, hi = np.searchsorted(t, s0 - h), np.searchsorted(t, s0 + n)      # only candidates touching the span
                if lo >= hi:
                    continue
                tt = t[lo:hi]
                a_, b_ = tt - s0, tt + h - s0
                ina, inb = (a_ >= 0) & (a_ < n), (b_ >= 0) & (b_ < n)
                acc[h][0][lo:hi] += np.where(inb, p[np.clip(b_, 0, n - 1)], 0.0) - np.where(ina, p[np.clip(a_, 0, n - 1)], 0.0)
                acc[h][1][lo:hi] |= ina != inb
        for h in cand:
            w, e = acc[h]
            idx = np.flatnonzero((w != 0) | e)
            if not len(idx):
                continue
            S = st[h]
            S["tot"][idx] += w[idx]
            a = w[idx] * sign[h][idx]
            amin = S["A"][idx].min(axis=1)
            upd = a > amin
            if not upd.any():
                continue
            r = idx[upd]
            slot = S["A"][r].argmin(axis=1)
            S["A"][r, slot] = a[upd]; S["J"][r, slot] = ji; S["E"][r, slot] = e[idx][upd]; S["Wk"][r, slot] = w[idx][upd]
    out = []
    names = np.array(jobs, dtype=object)
    for h, t in cand.items():
        S = st[h]
        rows, slots = np.nonzero(S["J"] >= 0)
        if len(rows):
            out.append(pl.DataFrame({"h": np.full(len(rows), h, dtype=np.int16), "t": t[rows],
                                     "id_job": names[S["J"][rows, slots]].astype(str),
                                     "W": S["Wk"][rows, slots], "edge": S["E"][rows, slots], "dP": S["tot"][rows]}))
    if not out:
        return pl.DataFrame(schema={"h": pl.Int16, "t": pl.Int64, "id_job": pl.Utf8, "W": pl.Float64, "edge": pl.Boolean, "dP": pl.Float64})
    return pl.concat(out)

def job_info(red_dir, files=None, lo=None, hi=None) -> pl.DataFrame:
    """Per job: nodes (reduced files), seconds running in [lo, hi), energy e_Ws (W·s), mean power while
    running (kW). files: reduced files to use (default: all in red_dir)."""
    rows = []
    for f in (reduced_files(red_dir) if files is None else files):
        d = pl.read_parquet(f, columns=["sec", "P_W"])
        if lo is not None:
            d = d.filter((pl.col("sec") >= lo) & (pl.col("sec") < hi))
        if d.height:
            rows.append({"id_job": job_of(f), "secs": d.height, "e_Ws": float(d["P_W"].cast(pl.Float64).sum())})
    if not rows:
        return pl.DataFrame(schema={"id_job": pl.Utf8, "nodes": pl.UInt32, "secs": pl.Int64, "e_Ws": pl.Float64, "mean_kW": pl.Float64})
    return (pl.DataFrame(rows).group_by("id_job")
              .agg(pl.len().alias("nodes"), pl.col("secs").max(), pl.col("e_Ws").sum())
              .with_columns((pl.col("e_Ws") / pl.col("secs") / 1000).alias("mean_kW")))


def episodes(t: np.ndarray, gap: int = 30) -> np.ndarray:
    """Episode id per event second (sorted input not needed): a new episode starts after a gap > gap seconds."""
    o = np.argsort(t)
    ts = t[o]
    ep = np.concatenate([[0], np.cumsum(np.diff(ts) > gap)])
    out = np.empty_like(ep)
    out[o] = ep
    return out


def carriers(contrib: pl.DataFrame, gap: int = 30) -> pl.DataFrame:
    """Per event (h, t): net change dP, its top-1 carrier job and share, top-5 share, whether the top job is at its
    start / end (edge), episode id. Shares use aligned contributions over |dP| as in concentration().
    If contrib has a dP column (top-k rows from topk_contribs), it is used as the net change."""
    d = contrib if "dP" in contrib.columns else contrib.with_columns(pl.col("W").sum().over("h", "t").alias("dP"))
    d = d.with_columns((pl.col("W") * pl.col("dP").sign()).alias("a")).sort("a", descending=True)
    ev = (d.group_by("h", "t").agg(pl.col("dP").first(), pl.col("id_job").first().alias("top_job"),
                                   pl.col("edge").first().alias("top_edge"), pl.col("a").first().alias("A1"),
                                   pl.col("a").head(5).sum().alias("A5"))
            .with_columns((pl.col("A1") / pl.col("dP").abs()).clip(upper_bound=1).alias("top1"),
                          (pl.col("A5") / pl.col("dP").abs()).clip(upper_bound=1).alias("top5"))
            .sort("h", "t"))
    parts = []
    for (h,), g in ev.group_by(["h"], maintain_order=True):
        parts.append(g.with_columns(pl.Series("episode", episodes(g["t"].to_numpy(), gap))))
    return pl.concat(parts) if parts else ev.with_columns(pl.lit(0).alias("episode"))


def carrier_summary(ev: pl.DataFrame, k_excl: int = 3) -> pl.DataFrame:
    """Per h: events, episodes, distinct carrier jobs, |dP| share of the largest carriers, jobs for 50 % of |dP|,
    share at job start / end, and the top-5 share on events not carried by the k_excl largest carriers."""
    out = []
    for (h,), g in ev.group_by(["h"], maintain_order=True):
        w = g["dP"].abs()
        by = (g.with_columns(w.alias("w")).group_by("top_job")
                .agg(pl.col("w").sum(), pl.col("episode").n_unique().alias("episodes")).sort("w", descending=True))
        cum = by["w"].cum_sum() / by["w"].sum()
        big = by["top_job"].head(k_excl).to_list()
        rest = g.filter(~pl.col("top_job").is_in(big))
        wr = rest["dP"].abs()
        out.append({"h": h, "n_events": g.height, "n_episodes": g["episode"].n_unique(), "carrier_jobs": by.height,
                    "share_top_job": float(cum[0]), f"share_top{k_excl}_jobs": float(cum[min(k_excl, by.height) - 1]),
                    "jobs_for_50pct": int((cum < 0.5).sum() + 1), "episodes_top_job": int(by["episodes"][0]),
                    "share_at_start_end": float((w * g["top_edge"].cast(pl.Float64)).sum() / w.sum()),
                    "top1_wmean": float((g["top1"] * w).sum() / w.sum()), "top5_wmean": float((g["top5"] * w).sum() / w.sum()),
                    "rest_events": rest.height, "rest_episodes": rest["episode"].n_unique(),
                    "rest_top5_wmean": float((rest["top5"] * wr).sum() / wr.sum()) if rest.height else float("nan")})
    return pl.DataFrame(out).sort("h")


# ----------------------------------------------------------------------------- clock check
def clock_skew(red_dir, max_pairs: int = 400, max_lag: int = 10, span: int = 3600, corr_min: float = 0.3) -> pl.DataFrame:
    """Nodes of one multi-node job: lag (s) of the peak cross-correlation of their 1-s power changes."""
    by_job: dict[str, list[Path]] = {}
    for f in reduced_files(red_dir):
        by_job.setdefault(job_of(f), []).append(f)
    out = []
    for job, fs in by_job.items():
        if len(fs) < 2 or len(out) >= max_pairs:
            continue
        a = pl.read_parquet(fs[0], columns=["sec", "P_W", "n_gap"])
        for g in fs[1:2]:
            b = pl.read_parquet(g, columns=["sec", "P_W", "n_gap"])
            m = a.join(b, on="sec", suffix="_b").filter((pl.col("n_gap") == 0) & (pl.col("n_gap_b") == 0)).sort("sec")
            if m.height < span // 2:
                continue
            m = m.head(span)
            if int(m["sec"][-1] - m["sec"][0]) != m.height - 1:   # needs a gap-free stretch
                continue
            x, y = np.diff(m["P_W"].to_numpy().astype(float)), np.diff(m["P_W_b"].to_numpy().astype(float))
            if x.std() == 0 or y.std() == 0:
                continue
            x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
            cs = {L: float(np.mean(x[max(0, L): len(x) + min(0, L)] * y[max(0, -L): len(y) - max(0, L)])) for L in range(-max_lag, max_lag + 1)}
            L = max(cs, key=cs.get)
            out.append({"id_job": job, "lag_s": L, "peak_corr": cs[L], "corr_lag0": cs[0]})
    d = pl.DataFrame(out) if out else pl.DataFrame(schema={"id_job": pl.Utf8, "lag_s": pl.Int64, "peak_corr": pl.Float64, "corr_lag0": pl.Float64})
    return d.with_columns((pl.col("peak_corr") >= corr_min).alias("synchronised")) if d.height else d


# ----------------------------------------------------------------------------- Q3
LAGS = (1, 2, 5, 10, 20, 30, 60)


def design(P: np.ndarray, valid: np.ndarray, seas: np.ndarray, h: int, step: int = 1):
    """Features at t from P[t-60 .. t], target P(t+h) - P(t). Returns (t, X_site, x_seas, y)."""
    n = len(P)
    t = np.arange(60, n - h, step)
    cv = np.concatenate([[0], np.cumsum(~valid)])
    ok = (cv[t + h + 1] - cv[t - 60]) == 0                      # all seconds t-60 .. t+h valid
    t = t[ok]
    d1 = np.diff(P, prepend=P[0])
    c1, c2 = np.concatenate([[0], np.cumsum(d1)]), np.concatenate([[0], np.cumsum(d1 ** 2)])
    def rstd(w):
        m = (c1[t + 1] - c1[t + 1 - w]) / w
        return np.sqrt(np.maximum((c2[t + 1] - c2[t + 1 - w]) / w - m ** 2, 0))
    X = np.column_stack([P[t] - P[t - k] for k in LAGS] + [rstd(10), rstd(60)])
    return t, X, seas[t], P[t + h] - P[t]


def self_test(verbose: bool = True) -> None:
    import tempfile
    rng = np.random.default_rng(3)
    # period detection on a clean square wave (period 37 s) and on noise
    x = np.tile(np.r_[np.full(20, 300.0), np.full(17, 120.0)], 40)[:1200]
    assert period_of(x[:600] + rng.normal(0, 5, 600)) == 37
    assert period_of(rng.normal(0, 1, 600)) == 0
    # limited forward fill
    a = _ffill_limited(np.array([1, np.nan, np.nan, 4, np.nan, np.nan, np.nan, 8.0]), 2)
    assert np.allclose(a[:4], [1, 1, 1, 4]) and np.isnan(a[4:7]).all()
    w0 = 1_628_467_200
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # one job on two nodes (node 1 lags node 0 by 2 s), 2 GPUs each, 10 samples/s, periodic load
        def wave(sec):
            return np.where((sec % 37) < 20, 280.0, 110.0)
        for node, lag in ((0, 0), (1, 2)):
            ts = w0 - 30 + np.arange(0, 1500, 0.1)
            rows = []
            for g in range(2):
                p = wave(np.floor(ts - w0 - lag)) + rng.normal(0, 3, len(ts))
                keep = ~((ts > w0 + 400) & (ts < w0 + 403))          # 3-s gap (filled) on every GPU
                if g == 1 and node == 0:
                    keep &= ~((ts > w0 + 800) & (ts < w0 + 820))     # 20-s gap (stays missing)
                rows.append(pl.DataFrame({"timestamp": ts[keep], "gpu_index": g, "power_draw_W": p[keep]}))
            pl.concat(rows).write_csv(tmp / f"777-r1-n{node}.csv")
        files = pl.DataFrame({"name": ["777-r1-n0.csv", "777-r1-n1.csv"], "sub": "x", "size": 0})
        fails = run_reduce(files, w0, w0 + 1200, tmp / "red", tmp / "tmp", raw_src=tmp, workers=2)
        assert not fails, fails
        d0 = pl.read_parquet(tmp / "red" / "777-r1-n0.parquet")
        assert int(d0["sec"].min()) == 0 and int(d0["sec"].max()) == 1199            # clipped to the window
        r = d0.filter(pl.col("sec").is_between(805, 815))
        assert (r["n_gap"] == 1).all() and (r["n_ok"] == 1).all()                    # long gap stays missing
        assert (d0.filter(pl.col("sec") == 401)["n_gap"] == 0).all()                 # short gap filled
        assert set(d0.filter(pl.col("sec") >= 600)["period"].unique().to_list()) <= {37, 0}
        assert (d0.filter(pl.col("sec").is_between(600, 790))["period"] == 37).all()
        # periodic feature predicts exactly on a clean stretch: seas_h(t) = p(t+h) - p(t) up to noise
        q = d0.filter(pl.col("sec").is_between(620, 780))
        p = d0["P_W"].to_numpy()
        tt = q["sec"].to_numpy()
        assert np.mean(np.abs(q["seas10"].to_numpy() - (p[tt + 10] - p[tt]))) < 15
        assert np.mean(np.abs(q["seas30"].to_numpy() - (p[tt + 30] - p[tt]))) < 15   # T = 37 >= 30
        r60 = node_series(pl.DataFrame({"gpu_index": 0, "sec": np.arange(1500, dtype=np.int32),
                                        "p": np.where((np.arange(1500) % 23) < 12, 200.0, 50.0)}), hs=(30,))
        x = r60.filter(pl.col("sec").is_between(700, 1400))                          # T = 23 -> lag 46 >= 30
        pp = r60["P_W"].to_numpy(); u = x["sec"].to_numpy()
        assert (x["period"] == 23).all() and np.allclose(x["seas30"].to_numpy(), pp[u + 30] - pp[u])
        site = site_series(tmp / "red", 1200)
        assert site["valid"][100] and not site["valid"][810]                          # 1 of 4 GPUs missing
        sk = clock_skew(tmp / "red", span=300)
        assert sk.height == 1 and abs(sk["lag_s"][0]) == 2 and sk["peak_corr"][0] > 0.8
        ev = ramp_seconds(site["P_W"], site["valid"], 1)
        c = event_contribs(tmp / "red", {1: ev})
        conc = concentration(c, site["P_W"])
        assert np.allclose(conc.sort("t")["dP"].to_numpy(), site["P_W"][ev + 1] - site["P_W"][ev])
        assert (conc["top1"] > 0.99).all()                                            # one job only
        cj = event_contribs_jobs(tmp / "red", {1: ev})
        assert np.allclose(cj.sort("t")["W"].to_numpy(), c.sort("t")["W"].to_numpy()) and not cj["edge"].any()
        sl = site_series(tmp / "red", 300, files=reduced_files(tmp / "red"), s_from=500)
        assert np.allclose(sl["P_W"], site["P_W"][500:800]) and np.array_equal(sl["valid"], site["valid"][500:800])
        cand = {1: ev, 5: np.arange(0, 1100, 3)}
        full = carriers(event_contribs_jobs(tmp / "red", cand))
        sg = {h: np.sign(site["P_W"][np.minimum(t + h, 1199)] - site["P_W"][t]) for h, t in cand.items()}
        tk = topk_contribs(reduced_files(tmp / "red"), cand, sg, k=5)
        sub = carriers(tk)
        assert full.height == sub.height and np.allclose(full["dP"].to_numpy(), sub["dP"].to_numpy())
        assert np.allclose(full["top1"].to_numpy(), sub["top1"].to_numpy()) and np.allclose(full["top5"].to_numpy(), sub["top5"].to_numpy())
        ji = job_info(tmp / "red")
        assert ji["nodes"][0] == 2 and ji["secs"][0] == 1200 and 0.3 < ji["mean_kW"][0] < 0.9
        st = subminute_stats(site["P_W"], site["valid"])
        assert st["swing_p99_W"] > 600 and st["complete_hours"] == 0
        st2 = subminute_stats(site["P_W"][:780], site["valid"][:780], block=600)   # one complete 10-min block
        assert st2["complete_hours"] == 1 and st2["spectral_share_below_60s"] > 0.5      # 37-s wave
        t, X, s, y = design(site["P_W"], site["valid"], site["seas10"], 10)
        assert X.shape[1] == len(LAGS) + 2 and len(t) == len(y) and not np.isin(np.arange(795, 870), t).any() and np.isin(760, t)
    # carriers on a hand-made table: job A carries 3 events in one episode, B one event (start), C offsets
    cc = pl.DataFrame({"h": [10] * 7, "t": [100, 101, 102, 102, 500, 500, 900],
                       "id_job": ["A", "A", "A", "C", "B", "C", "A"], "W": [-900.0, -800.0, 700.0, -100.0, 600.0, -100.0, 50.0],
                       "edge": [False, False, False, False, True, False, False]})
    ev2 = carriers(cc)
    assert ev2["top_job"].to_list() == ["A", "A", "A", "B", "A"] and ev2["episode"].to_list() == [0, 0, 0, 1, 2]
    assert abs(ev2.filter(pl.col("t") == 102)["top1"][0] - 1.0) < 1e-12
    cs = carrier_summary(ev2, k_excl=1)
    w = np.array([900, 800, 600, 500, 50.0])
    assert cs["carrier_jobs"][0] == 2 and cs["n_episodes"][0] == 3 and cs["episodes_top_job"][0] == 2
    assert abs(cs["share_top_job"][0] - (w.sum() - 500) / w.sum()) < 1e-12 and cs["jobs_for_50pct"][0] == 1
    assert abs(cs["share_at_start_end"][0] - 500 / w.sum()) < 1e-12 and cs["rest_events"][0] == 1
    assert abs(cs["rest_top5_wmean"][0] - 1.0) < 1e-12
    assert episodes(np.array([50, 10, 45, 200])).tolist() == [1, 0, 1, 2]
    if verbose:
        print("second_scale self_test passed: period detection, limited gap fill, window clipping, periodic feature, "
              "site validity, clock lag between nodes, per-job event split, sub-minute stats, design matrix, "
              "carrier jobs / episodes")
