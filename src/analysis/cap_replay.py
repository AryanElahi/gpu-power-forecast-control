"""cap_replay.py: counterfactual replay of site-level GPU power capping against a 60-s ramp-rate limit (notebook 52).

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


def self_test(verbose: bool = True) -> None:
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
