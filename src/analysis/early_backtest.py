"""early_backtest.py: monthly expanding-window backtest of early ramp detection (notebook 51).

Spec: project-archive/03-plans/early-backtest.md. Reuses early_ramps (triggers, ramp episodes, capture); the models are
fitted in the notebook (as notebook 44). Seconds are counted from the grid start TV_START (file clock = New York wall
clock written as epoch seconds, so the UTC calendar of TV_START + t is the local calendar).

Fold for an evaluation period [m0, m1): fit on triggers with t + H < m0 (purge), evaluate on triggers m0 <= t < m1.
Thresholds come from the fitting period only (t < m0).
Only numpy and polars.
"""
from __future__ import annotations

import calendar
import math
from datetime import datetime, timezone

import numpy as np

import early_ramps as er

MONTHS = ("2021-04", "2021-05", "2021-06", "2021-07", "2021-08")
VAL_MONTH_NOTE = "validation month, used for model choice in nb 38, not untouched"
BARS = {"E1": 0.10, "E2": 0.65, "F1": 0.10, "F2": 0.05}


# ----------------------------------------------------------------------------- folds
def month_folds(tv_start: int, test_start: int, months=MONTHS) -> list[dict]:
    """Calendar-month folds as seconds from tv_start; the last month is cut at the test start."""
    out = []
    for m in months:
        y, mo = int(m[:4]), int(m[5:7])
        a = calendar.timegm((y, mo, 1, 0, 0, 0))
        b = calendar.timegm((y + mo // 12, mo % 12 + 1, 1, 0, 0, 0))
        b = min(b, test_start)
        if b <= a or a < tv_start:
            raise ValueError(f"month {m} not inside [grid start, test start)")
        note = VAL_MONTH_NOTE if b == test_start else ""
        out.append({"fold": m, "start": a - tv_start, "end": b - tv_start, "note": note})
    return out


def fixed_folds(n: int, n_folds: int, fold_s: int) -> list[dict]:
    """Test only: n_folds pseudo-months of fold_s seconds ending at n (the test start)."""
    starts = [n - (n_folds - i) * fold_s for i in range(n_folds)]
    assert starts[0] > 0, "fixed folds do not fit in the series"
    return [{"fold": f"P{i + 1}", "start": s, "end": s + fold_s, "note": VAL_MONTH_NOTE if i == n_folds - 1 else ""}
            for i, s in enumerate(starts)]


def fold_masks(trig: np.ndarray, start: int, end: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """fit: t + H < start (no fit target reaches into the fold); eval: start <= t < end."""
    return trig + H < start, (trig >= start) & (trig < end)


def trig_threshold(P: np.ndarray, V: np.ndarray, k: int, end: int, q: float) -> float:
    """q-quantile of |P(t) - P(t-k)| over valid t in [k, end)."""
    t = np.arange(k, end)
    ok = V[t] & V[t - k]
    return float(np.quantile(np.abs(P[t[ok]] - P[t[ok] - k]), q))


def ramp_threshold(P: np.ndarray, V: np.ndarray, H: int, end: int, q: float) -> float:
    """q-quantile of |P(s+H) - P(s)| over valid windows with s + H < end."""
    s = np.arange(0, end - H)
    ok = er.valid_window(V, s, 0, H)
    return float(np.quantile(np.abs(P[s[ok] + H] - P[s[ok]]), q))


def day_of(tv_start: int, t: np.ndarray, block_s: int = 86400) -> np.ndarray:
    """Local day (or test-only block) index of seconds t."""
    return (tv_start + np.asarray(t)) // block_s


# ----------------------------------------------------------------------------- event metrics
def event_metrics(P: np.ndarray, V: np.ndarray, trig_eval: np.ndarray, start: int, end: int, H: int,
                  thr_h: float) -> dict:
    """H-ramp episodes starting in [start, end), capture by the eval triggers, false alarms per valid day."""
    hi = min(end + H, len(P))
    st = er.ramp_episodes(P[start:hi], V[start:hi], H, thr_h) + start
    st = st[st < end]
    tr = np.sort(np.asarray(trig_eval, dtype=np.int64))
    cap = er.capture(P, st, tr, H)
    inside = np.zeros(len(tr), bool)
    if len(st) and len(tr):
        j = np.searchsorted(st, tr, side="right") - 1                       # latest ramp start <= trigger
        inside = (j >= 0) & (tr - st[np.maximum(j, 0)] < H)
    valid_days = float(V[start:end].sum()) / 86400
    out = {"ramps": int(len(st)), "recall": cap.get("recall", np.nan), "delay_s_median": cap.get("delay_s_median", np.nan),
           "share_left_median": cap.get("share_left_median", np.nan), "trigger_precision": cap.get("precision", np.nan),
           "triggers": int(len(tr)), "share_outside_ramps": float((~inside).mean()) if len(tr) else np.nan,
           "valid_days": valid_days,
           "false_alarms_per_day": float((~inside).sum() / valid_days) if valid_days > 0 else np.nan}
    return out


# ----------------------------------------------------------------------------- conformal
def calib_split(t_fit: np.ndarray, H: int, frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into t_fit) of the first (1 - frac) by time (training) and of the calibration triggers: the last frac,
    keeping only those at least H s after the last training trigger (no target overlap)."""
    o = np.argsort(t_fit, kind="mergesort")
    n_tr = int(math.floor(len(o) * (1 - frac)))
    tr, cal = o[:n_tr], o[n_tr:]
    if n_tr:
        cal = cal[t_fit[cal] >= t_fit[tr[-1]] + H]
    return tr, cal


def conformal_q(resid: np.ndarray, alpha: float = 0.10) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest |residual| (inf if n is too small)."""
    r = np.sort(np.abs(np.asarray(resid, dtype=float)))
    k = int(math.ceil((len(r) + 1) * (1 - alpha)))
    return float(r[k - 1]) if 1 <= k <= len(r) else float("inf")


def interval_stats(y: np.ndarray, pred: np.ndarray, qhat, cont: np.ndarray) -> list[dict]:
    """Coverage and median width overall and by continuation (1 = ramp continues, 0 = falls back). qhat may be an
    array (pooled folds)."""
    qhat = np.broadcast_to(np.asarray(qhat, dtype=float), np.shape(y))
    cov = np.abs(y - pred) <= qhat
    out = []
    for grp, m in (("all", np.ones(len(y), bool)), ("continues", cont == 1), ("falls_back", cont == 0)):
        out.append({"group": grp, "n": int(m.sum()), "coverage": float(cov[m].mean()) if m.any() else np.nan,
                    "width_W_median": float(np.median(2 * qhat[m])) if m.any() else np.nan})
    return out


# ----------------------------------------------------------------------------- gate
def gate_flags(row: dict) -> dict:
    """Pass flags with the bars of notebook 44 cell 6; None when not computable."""
    v = lambda k: row.get(k, np.nan)
    keys = ["E1_skill", "E1_q05", "E2_auc_continue", "F1_skill_vs_best_baseline", "F1_q05", "F2_gain"]
    if not np.isfinite([float(v(k)) for k in keys]).all():
        return {"E1": None, "E2": None, "F1": None, "F2": None, "all4": None}
    f = {"E1": bool(v("E1_skill") >= BARS["E1"] and v("E1_q05") > 0), "E2": bool(v("E2_auc_continue") >= BARS["E2"]),
         "F1": bool(v("F1_skill_vs_best_baseline") >= BARS["F1"] and v("F1_q05") > 0), "F2": bool(v("F2_gain") >= BARS["F2"])}
    f["all4"] = all(f.values())
    return f


def fmt_epoch(e: int) -> str:
    return datetime.fromtimestamp(e, timezone.utc).strftime("%Y-%m-%d %H:%M")


# ----------------------------------------------------------------------------- self test
def self_test(verbose: bool = True) -> None:
    rng = np.random.default_rng(3)
    # month folds: real grid; August is cut at the test start and labelled
    tv = calendar.timegm((2021, 2, 1, 0, 0, 0)); te = calendar.timegm((2021, 8, 30, 8, 24, 0))
    F = month_folds(tv, te)
    assert [f["fold"] for f in F] == list(MONTHS)
    assert F[0]["start"] == (28 + 31) * 86400 and F[0]["end"] == F[1]["start"] == F[0]["start"] + 30 * 86400
    assert F[-1]["end"] == te - tv and F[-1]["note"] == VAL_MONTH_NOTE and F[3]["note"] == ""
    assert (F[-1]["end"] - F[-1]["start"]) == 29 * 86400 + 8 * 3600 + 24 * 60
    G = fixed_folds(1000, 5, 100)
    assert [g["start"] for g in G] == [500, 600, 700, 800, 900] and G[-1]["end"] == 1000
    # fold masks: purge
    t = np.array([10, 40, 49, 50, 51, 99, 100])
    fit, ev = fold_masks(t, 50, 100, 10)
    assert t[fit].tolist() == [10]                                                   # 40 + 10 = 50 is not < 50
    assert t[ev].tolist() == [50, 51, 99]
    # days
    assert day_of(86400 * 5, np.array([0, 86399, 86400])).tolist() == [5, 5, 6]
    # thresholds: only the fitting period counts
    P = np.zeros(2000); P[1000:] = np.arange(1000) * 100.0
    V = np.ones(2000, bool)
    assert trig_threshold(P, V, 5, 1000, 0.99) == 0.0 and trig_threshold(P, V, 5, 2000, 0.5) > 0
    assert ramp_threshold(P, V, 60, 1000, 0.99) == 0.0
    # conformal quantile: n = 9, alpha 0.1 -> 9th smallest; n = 8 -> inf
    r = np.arange(1, 10, dtype=float)
    assert conformal_q(r, 0.1) == 9.0 and conformal_q(r[:8], 0.1) == float("inf") and conformal_q(np.arange(1, 20.0), 0.1) == 18.0
    # coverage of split conformal on exchangeable data is >= 1 - alpha on average
    cov = []
    for _ in range(200):
        e = rng.normal(0, 1, 300)
        q = conformal_q(e[:100]); cov.append(np.mean(np.abs(e[100:]) <= q))
    assert 0.88 <= np.mean(cov) <= 0.94
    st = interval_stats(np.array([0.0, 3.0, 0.5, -5.0]), np.zeros(4), 1.0, np.array([1, 1, 0, 0]))
    assert st[0]["coverage"] == 0.5 and st[1]["coverage"] == 0.5 and st[2]["coverage"] == 0.5 and st[0]["width_W_median"] == 2.0
    # calibration split: last 20 % by time, purged by H
    tf = np.array([0, 100, 200, 300, 400, 500, 600, 700, 800, 805])
    rev = tf[::-1].copy()                                                            # input order does not matter
    tr, cal = calib_split(rev, 60)
    assert sorted(rev[tr].tolist()) == list(range(0, 800, 100)) and rev[cal].tolist() == [800, 805]
    tr, cal = calib_split(np.array([0, 100, 200, 300, 400, 500, 600, 700, 720, 900]), 60)
    assert cal.tolist() == [9]                                                       # 720 < 700 + 60: purged
    # event metrics: steps of +-1000 W taking 20 s, every 1500 s; triggers at each onset + 1 false alarm per gap
    n = 30_000
    P = np.full(n, 1000.0) + rng.normal(0, 3, n)
    on = np.arange(1500, n - 1500, 1500)
    for s in on:
        P[s:] += np.concatenate([np.linspace(0, 1000 * (1 if (s // 1500) % 2 else -1), 20), np.full(n - s - 20, 1000 * (1 if (s // 1500) % 2 else -1))])
    V = np.ones(n, bool)
    trig = np.sort(np.concatenate([on + 5, on + 700]))                               # on + 700: outside any ramp window
    m = event_metrics(P, V, trig, 0, n, 60, 500.0)
    assert m["ramps"] == len(on) and m["recall"] == 1.0 and 5 <= m["delay_s_median"] < 60 and 0 < m["share_left_median"] < 1
    assert abs(m["share_outside_ramps"] - 0.5) < 1e-9 and abs(m["false_alarms_per_day"] - len(on) / (n / 86400)) < 1e-6
    assert abs(m["trigger_precision"] - 0.5) < 1e-9
    # restricted to a sub-period, only ramps starting inside it count
    m2 = event_metrics(P, V, trig[(trig >= 5900) & (trig < 11900)], 5900, 11900, 60, 500.0)
    assert m2["ramps"] == 4 and m2["recall"] == 1.0
    # gate flags
    row = {"E1_skill": 0.2, "E1_q05": 0.05, "E2_auc_continue": 0.7, "F1_skill_vs_best_baseline": 0.12, "F1_q05": 0.01, "F2_gain": 0.06}
    assert gate_flags(row)["all4"] is True
    assert gate_flags({**row, "F2_gain": 0.04})["F2"] is False and gate_flags({**row, "E1_q05": np.nan})["E1"] is None
    if verbose:
        print("early_backtest self_test passed: folds, purge, thresholds, conformal, calibration split, events, gate")
