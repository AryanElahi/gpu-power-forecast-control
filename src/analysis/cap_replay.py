"""cap_replay.py: counterfactual replay of site-level GPU power capping against a 60-s ramp-rate limit (notebook 52;
v2 functions *_smoothed for notebook 53: limit on the trailing 60-s mean, spec capping-replay-v2.md).

ILLUSTRATION ONLY (spec: project-archive/03-plans/capping-replay.md). No storage, no cost model, no grid-code claim.

Delivered power Q (W, 1-s). While the cap is armed:  Q(s) = min(P(s), Q(s - lag) + L)  (power may rise only as far as
keeps the lag-second change <= L; the cap never raises power). Outside an armed window Q(s) = P(s).
A decision at second t arms the cap from t + d (actuation delay) for H seconds; the window is extended until the cap
has not bound for `lag` seconds, so that neither the release nor the lowered reference Q(s - lag) creates a violation
by itself (without this, power held back at s shows up as an extra up-change at s + lag: the "echo").
Up-violation at s: Q(s) - Q(s - lag) > L (s and s - lag valid). Down-violations (< -L) are counted separately: a cap
cannot stop a drop.

Policies are given by their decision seconds: `arm_at` (known in advance, e.g. early-warning alarms) and/or
`reactive=True` (decide at every second where the delivered change already exceeds L), or `always=True`.
Pure numpy + plain Python (the per-second loop is needed because Q(s) depends on Q(s - lag)).
"""
from __future__ import annotations

import numpy as np

LAG = 60
TOL = 1e-6          # W: Q(s - lag) + L - Q(s - lag) can exceed L by rounding


def pair_valid(V: np.ndarray, lag: int = LAG) -> np.ndarray:
    """ok[s] = V[s] and V[s - lag] (False for s < lag)."""
    ok = np.zeros(len(V), dtype=bool)
    ok[lag:] = V[lag:] & V[:-lag]
    return ok


def simulate(P: np.ndarray, V: np.ndarray, L: float, arm_at=None, reactive: bool = False, always: bool = False,
             d: int = 1, H: int = 60, lag: int = LAG) -> dict:
    """Replay one policy. Returns Q (delivered W), armed and binding masks."""
    n = len(P)
    Pl = np.asarray(P, dtype=np.float64).tolist()
    Q = list(Pl)
    ok = pair_valid(np.asarray(V, dtype=bool), lag).tolist()
    start = [False] * (n + d + 1)
    if arm_at is not None:
        for t in np.asarray(arm_at, dtype=np.int64).tolist():
            if 0 <= t + d < n:
                start[t + d] = True
    armed, binding = [False] * n, [False] * n
    until = n if always else -1
    for s in range(n):
        if start[s] and s + H - 1 > until:
            until = s + H - 1
        if s <= until:
            armed[s] = True
            if ok[s]:
                lim = Q[s - lag] + L
                if Pl[s] > lim:
                    Q[s] = lim
                    binding[s] = True
                    if not always and s + lag > until:
                        until = s + lag                  # release only after lag s without binding (no echo)
        if reactive and ok[s] and Q[s] - Q[s - lag] > L + TOL and s + d < n:
            start[s + d] = True
    return {"Q": np.asarray(Q), "armed": np.asarray(armed), "binding": np.asarray(binding)}


def runs(mask: np.ndarray) -> int:
    """Number of runs of True (capping events)."""
    m = np.asarray(mask, dtype=np.int8)
    return int(np.sum(np.diff(np.concatenate([[0], m])) == 1))


def metrics(P: np.ndarray, V: np.ndarray, L: float, sim: dict, lag: int = LAG, score_from: int = 0) -> dict:
    """Violations and costs on seconds >= score_from. Minutes are clock minutes s // 60 of the series index."""
    Q = sim["Q"]
    n = len(P)
    s = np.arange(n)
    sc = s >= score_from
    ok = pair_valid(V, lag) & sc
    dq = np.zeros(n)
    dq[lag:] = Q[lag:] - Q[:-lag]
    up = ok & (dq > L + TOL)
    dn = ok & (dq < -L - TOL)
    exc = dq[up] - L
    vs = V & sc
    held = np.where(vs, P - Q, 0.0)
    return {"up_viol_s": int(up.sum()), "up_viol_min": int(len(np.unique(s[up] // 60))),
            "up_excess_kWs": float(exc.sum() / 1e3), "up_max_excess_kW": float(exc.max() / 1e3) if len(exc) else 0.0,
            "down_viol_min": int(len(np.unique(s[dn] // 60))),
            "held_kWh": float(held.sum() / 3.6e6), "held_share": float(held.sum() / max(np.sum(np.where(vs, P, 0.0)), 1e-12)),
            "cap_events": runs(sim["armed"] & sc), "armed_share": float(np.mean(sim["armed"][vs])) if vs.any() else np.nan,
            "binding_s": int((sim["binding"] & sc).sum())}


def up_violation_mask(P: np.ndarray, V: np.ndarray, L: float, lag: int = LAG) -> np.ndarray:
    dq = np.zeros(len(P))
    dq[lag:] = P[lag:] - P[:-lag]
    return pair_valid(V, lag) & (dq > L + TOL)


def alarm_precision(alarms: np.ndarray, viol: np.ndarray, ahead: int = LAG) -> float:
    """Share of alarms followed by an up-violation (of the uncontrolled series) within [t, t + ahead]."""
    if not len(alarms):
        return float("nan")
    c = np.concatenate([[0], np.cumsum(viol)])
    a = np.asarray(alarms)
    b = np.minimum(a + ahead + 1, len(viol))
    return float(np.mean((c[b] - c[a]) > 0))


def limit_grid(P: np.ndarray, V: np.ndarray, tr_end: int, lag: int = LAG, shares=(0.05, 0.10)) -> dict:
    """Ramp-rate limits from TRAIN seconds only: p95 / p99 of |P(t + lag) - P(t)| and round shares of mean power."""
    t = np.arange(lag, tr_end)
    ok = V[t] & V[t - lag]
    a = np.abs(P[t[ok]] - P[t[ok] - lag])
    mean_p = float(P[:tr_end][V[:tr_end]].mean())
    out = {"train_p95": float(np.quantile(a, 0.95)), "train_p99": float(np.quantile(a, 0.99))}
    out.update({f"{round(100 * q)}pct_mean": q * mean_p for q in shares})
    return {"mean_train_W": mean_p, "L_W": out}


# ---------------------------------------------------------------- v2: limit on SMOOTHED power (notebook 53)
# Spec: project-archive/03-plans/capping-replay-v2.md. M(t) = trailing W-second mean of delivered power over its valid
# seconds (defined when at least ceil(MIN_FRAC * W) of them are valid); dM(t) = M(t) - M(t - lag). While armed,
# Q(s) = min(P(s), C(s)) with C(s) the largest value keeping dM(s) <= L. Same arming / hold rule as `simulate`.
MIN_FRAC = 0.9


def smoothed_mean(X: np.ndarray, V: np.ndarray, W: int = LAG, min_frac: float = MIN_FRAC) -> np.ndarray:
    """Trailing W-s mean of X over valid seconds; NaN where fewer than ceil(min_frac * W) are valid or s < W - 1."""
    X = np.where(V, np.asarray(X, dtype=np.float64), 0.0)
    cs = np.concatenate([[0.0], np.cumsum(X)])
    cv = np.concatenate([[0], np.cumsum(np.asarray(V, dtype=np.int64))])
    n = len(X)
    M = np.full(n, np.nan)
    s = np.arange(W - 1, n)
    cnt = cv[s + 1] - cv[s + 1 - W]
    good = (cnt >= int(np.ceil(min_frac * W))) & np.asarray(V, bool)[s]
    M[s[good]] = (cs[s + 1] - cs[s + 1 - W])[good] / cnt[good]
    return M


def delta_smoothed(X: np.ndarray, V: np.ndarray, W: int = LAG, lag: int = LAG) -> np.ndarray:
    """dM(t) = M(t) - M(t - lag); NaN where either is undefined."""
    M = smoothed_mean(X, V, W)
    d = np.full(len(M), np.nan)
    d[lag:] = M[lag:] - M[:-lag]
    return d


def simulate_smoothed(P: np.ndarray, V: np.ndarray, L: float, arm_at=None, reactive: bool = False,
                      always: bool = False, d: int = 10, H: int = 60, W: int = LAG, lag: int = LAG) -> dict:
    """Replay one policy against the smoothed limit dM <= L. Returns Q, armed and binding masks."""
    n = len(P)
    Pl = np.asarray(P, dtype=np.float64).tolist()
    Vl = np.asarray(V, dtype=bool).tolist()
    need = int(np.ceil(MIN_FRAC * W))
    Q = list(Pl)
    M = [float("nan")] * n
    start = [False] * (n + d + 1)
    if arm_at is not None:
        for t in np.asarray(arm_at, dtype=np.int64).tolist():
            if 0 <= t + d < n:
                start[t + d] = True
    armed, binding = [False] * n, [False] * n
    until = n if always else -1
    S, c = 0.0, 0                                     # sum / count of valid Q over [s - W + 1, s - 1]
    for s in range(n):
        if s - W >= 0 and Vl[s - W]:                  # drop the second leaving the window
            S -= Q[s - W]
            c -= 1
        if start[s] and s + H - 1 > until:
            until = s + H - 1
        ref = M[s - lag] if s >= lag else float("nan")
        if s <= until:
            armed[s] = True
            if Vl[s] and c + 1 >= need and ref == ref:
                cap = max((ref + L) * (c + 1) - S, 0.0)
                if Pl[s] > cap:
                    Q[s] = cap
                    binding[s] = True
                    if not always and s + lag > until:
                        until = s + lag
        if Vl[s]:
            S += Q[s]
            c += 1
            if c >= need and s >= W - 1:
                M[s] = S / c
        if reactive and ref == ref and M[s] == M[s] and M[s] - ref > L + TOL and s + d < n:
            start[s + d] = True
    return {"Q": np.asarray(Q), "armed": np.asarray(armed), "binding": np.asarray(binding)}


def metrics_smoothed(P: np.ndarray, V: np.ndarray, L: float, sim: dict, W: int = LAG, lag: int = LAG,
                     score_from: int = 0) -> dict:
    """Violations of the smoothed limit (dM of delivered power) and costs, on seconds >= score_from."""
    Q = sim["Q"]
    n = len(P)
    s = np.arange(n)
    sc = s >= score_from
    dm = delta_smoothed(Q, V, W, lag)
    ok = np.isfinite(dm) & sc
    up = ok & (np.nan_to_num(dm) > L + TOL)
    dn = ok & (np.nan_to_num(dm) < -L - TOL)
    exc = dm[up] - L
    vs = np.asarray(V, bool) & sc
    held = np.where(vs, P - Q, 0.0)
    return {"up_viol_s": int(up.sum()), "up_viol_min": int(len(np.unique(s[up] // 60))),
            "up_excess_kWs": float(exc.sum() / 1e3), "up_max_excess_kW": float(exc.max() / 1e3) if len(exc) else 0.0,
            "down_viol_min": int(len(np.unique(s[dn] // 60))),
            "held_kWh": float(held.sum() / 3.6e6), "held_share": float(held.sum() / max(np.sum(np.where(vs, P, 0.0)), 1e-12)),
            "cap_events": runs(sim["armed"] & sc), "armed_share": float(np.mean(sim["armed"][vs])) if vs.any() else np.nan,
            "binding_s": int((sim["binding"] & sc).sum())}


def up_violation_mask_smoothed(P: np.ndarray, V: np.ndarray, L: float, W: int = LAG, lag: int = LAG) -> np.ndarray:
    dm = delta_smoothed(P, V, W, lag)
    return np.isfinite(dm) & (np.nan_to_num(dm) > L + TOL)


def alarm_lead(alarms: np.ndarray, viol: np.ndarray, ahead: int = LAG) -> np.ndarray:
    """Seconds from each alarm t to the first violation in [t, t + ahead] (NaN if none)."""
    nxt = np.full(len(viol) + 1, np.iinfo(np.int64).max)
    idx = np.flatnonzero(viol)
    pos = np.searchsorted(idx, np.asarray(alarms, dtype=np.int64))
    out = np.full(len(alarms), np.nan)
    has = pos < len(idx)
    first = np.where(has, idx[np.minimum(pos, len(idx) - 1)], -1)
    lead = first - np.asarray(alarms)
    m = has & (lead <= ahead)
    out[m] = lead[m]
    return out


def limit_grid_smoothed(P: np.ndarray, V: np.ndarray, tr_end: int, W: int = LAG, lag: int = LAG,
                        qs=(0.95, 0.99, 0.999)) -> dict:
    """Limits from TRAIN seconds only: quantiles of |dM| of recorded power."""
    dm = delta_smoothed(P[:tr_end], V[:tr_end], W, lag)
    a = np.abs(dm[np.isfinite(dm)])
    mean_p = float(P[:tr_end][V[:tr_end]].mean())
    names = {0.95: "train_p95", 0.99: "train_p99", 0.999: "train_p99.9"}
    return {"mean_train_W": mean_p, "L_W": {names.get(q, f"train_q{q}"): float(np.quantile(a, q)) for q in qs}}


def self_test_smoothed(verbose: bool = True) -> None:
    W = lag = 10
    L = 600.0
    n = 300
    V = np.ones(n, bool)
    off = lambda: {"Q": None, "armed": np.zeros(n, bool), "binding": np.zeros(n, bool)}  # noqa: E731
    # 1) sustained step 0 -> 1000 W at s = 100: M ramps 100 W/s over s = 100..109; dM > 600 at s = 106..112 (7 s)
    P = np.where(np.arange(n) >= 100, 1000.0, 0.0)
    M = smoothed_mean(P, V, W)
    assert np.isnan(M[8]) and M[9] == 0.0 and abs(M[104] - 500.0) < 1e-9 and M[109] == 1000.0
    none = metrics_smoothed(P, V, L, {**off(), "Q": P.copy()}, W, lag)
    assert none["up_viol_s"] == 7 and none["up_viol_min"] == 1, none
    assert abs(none["up_excess_kWs"] - (100 + 200 + 300 + 400 + 300 + 200 + 100) / 1e3) < 1e-9
    # always armed: dM held at <= L everywhere, Q <= P, power only deferred
    al = simulate_smoothed(P, V, L, always=True, d=1, W=W, lag=lag)
    dm = delta_smoothed(al["Q"], V, W, lag)
    assert np.nanmax(dm) <= L + 1e-6 and np.all(al["Q"] <= P + 1e-9) and al["binding"].any()
    assert metrics_smoothed(P, V, L, al, W, lag)["up_viol_s"] == 0
    # 2) 3-s spike that falls back: dM max 300 < L -> no violation, an always-armed cap never binds
    Ps = np.where((np.arange(n) >= 100) & (np.arange(n) < 103), 1000.0, 0.0)
    assert metrics_smoothed(Ps, V, L, {**off(), "Q": Ps.copy()}, W, lag)["up_viol_s"] == 0
    assert not simulate_smoothed(Ps, V, L, always=True, d=1, W=W, lag=lag)["binding"].any()
    # 3) reactive: decides at the first violation (s = 106), acts from 106 + d. The window already holds 7 s at
    #    1000 W, so even Q = 0 keeps M at 700 > 600 until the reference M(s - 10) has risen: s = 106..109 violate
    #    with d = 1 (4 s), one more second with d = 3. This inertia is why an alarm BEFORE the step can matter.
    r1 = metrics_smoothed(P, V, L, simulate_smoothed(P, V, L, reactive=True, d=1, W=W, lag=lag), W, lag)
    r3 = metrics_smoothed(P, V, L, simulate_smoothed(P, V, L, reactive=True, d=3, W=W, lag=lag), W, lag)
    assert r1["up_viol_s"] == 4 and r3["up_viol_s"] == 5, (r1, r3)
    # 4) early alarm before the step: no violation; lead time 11 s from an alarm at 95 to the first violation at 106
    e = simulate_smoothed(P, V, L, arm_at=np.array([95]), d=1, W=W, lag=lag)
    me = metrics_smoothed(P, V, L, e, W, lag)
    assert me["up_viol_s"] == 0 and e["armed"][96] and not e["armed"][95] and me["held_kWh"] > 0
    viol = up_violation_mask_smoothed(P, V, L, W, lag)
    assert viol.sum() == 7 and alarm_lead(np.array([95, 200]), viol, ahead=lag + 5).tolist()[0] == 11.0
    assert np.isnan(alarm_lead(np.array([200]), viol, ahead=10)[0])
    # 5) hold rule: a short window H = 3 that is binding (alarm at 103) is extended to lag s after the last bind
    #    (binds 106..109 -> armed 104..119); one that ends before the step (alarm at 95) does nothing
    eh = simulate_smoothed(P, V, L, arm_at=np.array([103]), d=1, H=3, W=W, lag=lag)
    assert metrics_smoothed(P, V, L, eh, W, lag)["up_viol_s"] == 0 and eh["armed"][104:120].all() and not eh["armed"][120]
    e_short = simulate_smoothed(P, V, L, arm_at=np.array([95]), d=1, H=3, W=W, lag=lag)
    assert metrics_smoothed(P, V, L, e_short, W, lag)["up_viol_s"] == 7
    # 6) invalid seconds: too few valid seconds in the window -> no mean, no violation counted
    Vg = V.copy(); Vg[100:105] = False
    assert np.isnan(smoothed_mean(P, Vg, W)[104]) and np.isnan(smoothed_mean(P, Vg, W)[108])
    # 7) limit grid from train only
    g = limit_grid_smoothed(P, V, 200, W, lag)
    assert set(g["L_W"]) == {"train_p95", "train_p99", "train_p99.9"} and g["L_W"]["train_p99.9"] <= 1000.0 + 1e-9
    if verbose:
        print("cap_replay smoothed self_test passed: step, spike, always armed, reactive delay, early alarm + lead, hold, gaps, grid")


def self_test(verbose: bool = True) -> None:
    self_test_smoothed(verbose)
    lag, L = 10, 600.0
    # 1) step up of 1000 W at s = 100: known answers per policy
    P = np.where(np.arange(300) >= 100, 1000.0, 0.0)
    V = np.ones(300, bool)
    none = metrics(P, V, L, {"Q": P.copy(), "armed": np.zeros(300, bool), "binding": np.zeros(300, bool)}, lag)
    assert none["up_viol_s"] == 10 and abs(none["up_excess_kWs"] - 4.0) < 1e-9 and none["up_viol_min"] == 1
    r = simulate(P, V, L, reactive=True, d=1, H=60, lag=lag)
    m = metrics(P, V, L, r, lag)
    assert m["up_viol_s"] == 1 and abs(m["up_excess_kWs"] - 0.4) < 1e-9            # only the deciding second
    assert np.allclose(r["Q"][101:110], 600.0) and r["Q"][110] == 1000.0 and m["binding_s"] == 9
    assert r["armed"][101:161].all() and not r["armed"][161]                         # H = 60 s window
    assert abs(m["held_kWh"] - 9 * 400 / 3.6e6) < 1e-12 and m["cap_events"] == 1
    r5 = metrics(P, V, L, simulate(P, V, L, reactive=True, d=5, lag=lag), lag)
    assert r5["up_viol_s"] == 5 and abs(r5["up_excess_kWs"] - 2.0) < 1e-9             # slower actuator: 5 s lost
    e = simulate(P, V, L, arm_at=np.array([95]), d=1, H=60, lag=lag)
    me = metrics(P, V, L, e, lag)
    assert me["up_viol_s"] == 0 and np.allclose(e["Q"][100:110], 600.0) and abs(me["held_kWh"] - 4000 / 3.6e6) < 1e-12
    assert e["armed"][96:156].all() and not e["armed"][156] and not e["armed"][95] and me["armed_share"] == 60 / 300
    e2 = simulate(P, V, L, arm_at=np.array([95]), d=1, H=8, lag=lag)                 # short window: held to 10 s after the last bind
    assert e2["armed"][96:120].all() and not e2["armed"][120] and np.allclose(e2["Q"], e["Q"])
    late = metrics(P, V, L, simulate(P, V, L, arm_at=np.array([100]), d=1, lag=lag), lag)
    assert late["up_viol_s"] == 1                                                         # alarm too late = reactive
    al = metrics(P, V, L, simulate(P, V, L, always=True, lag=lag), lag)
    assert al["up_viol_s"] == 0 and al["armed_share"] == 1.0 and al["cap_events"] == 1
    # 2) step down: cannot be capped
    Pd = 1000.0 - P
    dn = metrics(Pd, V, L, simulate(Pd, V, L, always=True, lag=lag), lag)
    assert dn["down_viol_min"] == 1 and dn["held_kWh"] == 0 and dn["up_viol_s"] == 0
    # 3) steady ramp of 100 W/s (1000 W per 10 s): short window H = 5 is extended while binding
    Pr = np.arange(400) * 100.0
    Vr = np.ones(400, bool)
    s3 = simulate(Pr, Vr, L, arm_at=np.array([20]), d=1, H=5, lag=lag)
    m3 = metrics(Pr, Vr, L, s3, lag)
    assert s3["armed"][21:].all() and m3["up_viol_s"] == 11                           # s = 10 .. 20 before arming
    assert np.all(s3["Q"][21:] - s3["Q"][11:-10] <= L + 1e-9) and s3["binding"][21:].all()   # change held at L
    # 4) invalid seconds: no cap and no violation across a gap
    Vg = V.copy(); Vg[95:98] = False
    mg = metrics(P, Vg, L, simulate(P, Vg, L, always=True, lag=lag), lag)
    assert mg["up_viol_s"] == 0
    assert metrics(P, Vg, L, {"Q": P.copy(), "armed": np.zeros(300, bool), "binding": np.zeros(300, bool)}, lag)["up_viol_s"] == 7
    # 5) helpers
    viol = up_violation_mask(P, V, L, lag)
    assert viol.sum() == 10 and alarm_precision(np.array([95, 200]), viol, ahead=10) == 0.5
    g = limit_grid(np.where(np.arange(1000) % 200 < 100, 0.0, 100.0), np.ones(1000, bool), 1000, lag=10)
    assert abs(g["mean_train_W"] - 50.0) < 1 and g["L_W"]["train_p99"] == 100.0 and abs(g["L_W"]["10pct_mean"] - 5.0) < 0.1
    if verbose:
        print("cap_replay self_test passed: step up (none / reactive / early / late / always), delay, step down, "
              "extension while binding, gaps, helpers")


if __name__ == "__main__":
    self_test()
