"""early_ramps.py: early ramp detection on the 1-s MIT site series (notebook 38).

Question: once a ramp has started, how much of what comes next is known from its first seconds?

Trigger (onset) at second t for lag k: |P(t) - P(t - k)| >= thr_k (thr_k from train: q99 of |dP_k|), and no trigger
in the previous `refractory` seconds (first crossing only). Everything used as a feature is known at t.
Targets at a trigger, for horizon H:
  remaining change  R_H = P(t + H) - P(t)        (what is still to come; baseline "ramp is over": R = 0)
  continuation      c_H = 1 if sign(R_H) == sign(D_k)  (the ramp goes on in the same direction)
where D_k = P(t) - P(t - k) is the part already seen. The total change P(t + H) - P(t - k) = D_k + R_H is not used for
the gate: its R² is high by construction because D_k is observed.
Ramp capture (descriptive): H-ramps = episodes of |P(s + H) - P(s)| >= thrH_H (train q99); detected if a trigger in
the same direction falls inside [s*, s* + H), with delay and the share of the ramp still to come at detection.

Only numpy and polars (models are fitted in the notebook).
"""
from __future__ import annotations

import numpy as np
import polars as pl

KS = (1, 5, 10)
HS = (30, 60, 300)
PAST = 60           # seconds of history used by features (must be valid)


def valid_window(V: np.ndarray, t: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """True where all seconds t + lo .. t + hi are valid (lo <= 0 <= hi), t inside the array."""
    n = len(V)
    cv = np.concatenate([[0], np.cumsum(~V)])
    a, b = t + lo, t + hi + 1
    ok = (a >= 0) & (b <= n)
    out = np.zeros(len(t), dtype=bool)
    out[ok] = (cv[b[ok]] - cv[a[ok]]) == 0
    return out


def triggers(P: np.ndarray, V: np.ndarray, k: int, thr: float, refractory: int = PAST, hmax: int = max(HS)) -> np.ndarray:
    """Onset seconds: first crossings of |P(t) - P(t-k)| >= thr, at least `refractory` s after the previous one,
    with seconds t - PAST .. t + hmax valid."""
    n = len(P)
    t = np.arange(max(k, PAST), n - hmax)
    d = np.abs(P[t] - P[t - k])
    cand = t[d >= thr]
    cand = cand[valid_window(V, cand, -PAST, hmax)]
    out, last = [], -10 ** 12
    for s in cand:
        if s - last >= refractory:
            out.append(s)
        last = s if s - last >= refractory else last
    return np.asarray(out, dtype=np.int64)


def features(P: np.ndarray, seas30: np.ndarray, t: np.ndarray, k: int) -> tuple[np.ndarray, list[str]]:
    """Site features known at t (needs t - PAST .. t valid)."""
    D = {j: P[t] - P[t - j] for j in (1, 2, 5, 10, 30, 60)}
    win = lambda w: np.stack([P[t - i] - P[t - i - 1] for i in range(w)], axis=1)
    dk = D[k]
    sgn = np.sign(dk)
    cols = {"D_k": dk, "abs_D_k": np.abs(dk), **{f"D{j}_aligned": D[j] * sgn for j in D},
            "std_d1_10": win(10).std(axis=1), "std_d1_60": win(60).std(axis=1),
            "P_now_kW": P[t] / 1000, "seas30_aligned": seas30[t] * sgn}
    names = list(cols)
    return np.column_stack([cols[c] for c in names]).astype(np.float64), names


def targets(P: np.ndarray, t: np.ndarray, k: int, H: int):
    R = P[t + H] - P[t]
    D = P[t] - P[t - k]
    cont = (np.sign(R) == np.sign(D)) & (R != 0)
    return R, D, cont.astype(int)


def ramp_episodes(P: np.ndarray, V: np.ndarray, H: int, thr: float, gap: int = 30) -> np.ndarray:
    """Start second s* of each H-ramp episode (max |P(s+H) - P(s)| within runs of seconds above thr)."""
    n = len(P)
    s = np.arange(0, n - H)
    ok = valid_window(V, s, 0, H)
    d = np.abs(P[s + H] - P[s])
    hit = s[ok & (d >= thr)]
    if not len(hit):
        return hit
    ep = np.concatenate([[0], np.cumsum(np.diff(hit) > gap)])
    best = pl.DataFrame({"s": hit, "ep": ep, "d": d[hit]}).sort("d", descending=True).group_by("ep").agg(pl.col("s").first())
    return np.sort(best["s"].to_numpy())


def capture(P: np.ndarray, starts: np.ndarray, trig: np.ndarray, H: int) -> dict:
    """Share of H-ramps with a same-direction trigger in [s*, s* + H); delay; share of the ramp left at detection;
    share of triggers that fall in such a ramp window (precision)."""
    if not len(starts):
        return {"ramps": 0}
    tot = P[starts + H] - P[starts]
    j = np.searchsorted(trig, starts)
    found, delay, left = np.zeros(len(starts), bool), np.full(len(starts), np.nan), np.full(len(starts), np.nan)
    used = np.zeros(len(trig), bool)
    for i, s in enumerate(starts):
        q = j[i]
        while q < len(trig) and trig[q] < s + H:
            tt = trig[q]
            if np.sign(P[tt] - P[s]) == np.sign(tot[i]) and P[tt] != P[s]:
                found[i], delay[i] = True, tt - s
                left[i] = (P[s + H] - P[tt]) / tot[i]
                used[q] = True
                break
            q += 1
    return {"ramps": int(len(starts)), "recall": float(found.mean()), "delay_s_median": float(np.nanmedian(delay)) if found.any() else np.nan,
            "share_left_median": float(np.nanmedian(left)) if found.any() else np.nan,
            "precision": float(used.mean()) if len(trig) else np.nan}


def mae_skill(y, pred, base=None) -> float:
    base = np.zeros_like(y) if base is None else base
    return 1 - float(np.mean(np.abs(y - pred))) / max(float(np.mean(np.abs(y - base))), 1e-12)


def boot_skill(y, pred, days, reps: int = 300, seed: int = 0) -> np.ndarray:
    """Day-block bootstrap of the MAE skill vs R = 0; quantiles 5 / 50 / 95 %."""
    rng = np.random.default_rng(seed)
    ud = np.unique(days)
    if len(ud) < 5:
        return np.array([np.nan] * 3)
    idx = {d: np.flatnonzero(days == d) for d in ud}
    out = []
    for _ in range(reps):
        tk = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        out.append(mae_skill(y[tk], pred[tk]))
    return np.quantile(out, [0.05, 0.5, 0.95])


def self_test(verbose: bool = True) -> None:
    rng = np.random.default_rng(1)
    # valid_window
    V = np.ones(100, bool); V[50] = False
    assert valid_window(V, np.array([10, 45, 55]), -5, 5).tolist() == [True, False, False]
    # a series of steps: ramps that take 20 s to complete, half going on after the trigger
    n = 40_000
    P = np.full(n, 1000.0) + rng.normal(0, 5, n)
    starts_true = np.arange(2000, n - 2000, 1500)
    for s in starts_true:
        up = rng.random() < 0.5
        amp = rng.uniform(800, 1500) * (1 if up else -1)
        P[s:] += np.concatenate([np.linspace(0, amp, 20), np.full(n - s - 20, amp)])
    V = np.ones(n, bool)
    thr = 150.0
    tr = triggers(P, V, 5, thr)
    assert len(tr) >= 0.9 * len(starts_true) and np.all(np.diff(tr) >= PAST)
    assert np.all(np.isin(tr, np.concatenate([np.arange(s, s + 20) for s in starts_true])))      # only at true onsets
    R, D, c = targets(P, tr, 5, 60)
    assert c.mean() > 0.9 and np.all(np.sign(R) == np.sign(D))                                   # ramps continue
    X, names = features(P, np.zeros(n), tr, 5)
    assert X.shape == (len(tr), len(names)) and np.isfinite(X).all()
    st = ramp_episodes(P, V, 60, 600.0)
    assert abs(len(st) - len(starts_true)) <= 1
    cap = capture(P, st, tr, 60)
    assert cap["recall"] > 0.9 and cap["precision"] > 0.9 and 0 < cap["share_left_median"] < 1
    # skill: predicting R by the linear continuation beats R = 0
    pred = D * 3.0
    assert mae_skill(R, pred) > 0.3
    q = boot_skill(R, pred, tr // 5000)
    assert q[0] > 0
    if verbose:
        print("early_ramps self_test passed: windows, triggers, targets, features, episodes, capture, skill")
