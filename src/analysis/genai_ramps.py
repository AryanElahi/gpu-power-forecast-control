"""genai_ramps.py: what the NLR GenAI node power profiles add (spec project-archive/03-plans/genai-ramps.md, parts A + B).

Data: measured power of one H100 node (sum over its GPUs), controlled benchmark runs (Vercellino et al., arXiv
2604.07345, CC BY 4.0). One run = one unit; runs are never concatenated or summed.

Definitions (fixed in the spec before any analysis; choices the spec left open are marked "[impl]"):
- P̄ = mean power of the run. d_k(t) = |P(t) - P(t - k)| / P̄ (relative units).
- Run edges: the first and last EDGE = 10 s are not workload; they are measured only as start / end steps.
- Trigger (as nb 38): d_5(t) >= θ, first crossing, REFR = 60 s refractory (nb 38 logic: a candidate counts if it is
  >= 60 s after the last counted trigger). Needs t - 60 ... t + 60 inside the run; [impl] and t - 5 ... t + 60 outside
  the edges, so eligible onsets are t in [60, T - 70] s (runs shorter than 130 s give none).
- θ per run type = pooled q99 of d_5 over all runs of the type; [impl] over samples whose two points are both outside
  the edges. Also reported at the MIT bar θ = 0.125.
- Revert within 60 s (spec): R_60 = P(t + 60) - P(t) is against the ramp direction and |R_60| >= 0.5 |D_5|.
  Not-continue (nb 38 flag reversed, the definition behind MIT's 84 %): NOT (sign R_60 == sign D_5 and R_60 != 0).
- Rise time: 10 % -> 90 % of the trigger's 5-s jump D_5 = P(t) - P(t - 5), first crossings, at the native step.
- Start step [impl]: level from the mean of the first 0.5 s to the mean over [10, 20) s; end step: from the mean over
  [T - 20, T - 10) to the mean of the last 0.5 s; size relative to P̄ (signed); 10 -> 90 % time inside the 10-s edge;
  runs shorter than 40 s are skipped.
- Part A: block means of the edge-trimmed run at step s (aligned to the trimmed start, remainder dropped);
  |ΔP| / P̄ between neighbouring blocks, pooled over runs; share kept = p99 at s / p99 at the native step.
  [impl] fewer than MIN_PAIRS pooled pairs -> not reported (NaN).
- Part A detection [impl]: a native trigger at t counts as still seen at step s if a block j of the run averaged to s
  has |Q_j - Q_{j-m}| / P̄ >= θ with lag m·s = max(5 s, s) and block centre inside [t - 5, t + max(5, s) + s].

Run: python -m src.analysis.genai_ramps --self-test
"""
from __future__ import annotations

import argparse

import numpy as np

EDGE = 10.0      # s
K = 5.0          # s, jump lag
H = 60.0         # s, horizon
REFR = 60.0      # s, refractory
PRE = 60.0       # s, history needed inside the run
MIN_RUN_SE = 40.0
MIN_PAIRS = 100
MIT_THETA = 0.125


def nsamp(sec: float, dt: float) -> int:
    return int(round(sec / dt))


def block_mean(P: np.ndarray, n: int) -> np.ndarray:
    m = len(P) // n
    return P[: m * n].reshape(m, n).mean(axis=1) if m else np.empty(0)


def trim_edges(P: np.ndarray, dt: float, edge: float = EDGE) -> np.ndarray:
    e = nsamp(edge, dt)
    return P[e: len(P) - e] if len(P) > 2 * e else np.empty(0)


def step_changes(P: np.ndarray, dt: float, step: float, pbar: float, edges: bool = False) -> np.ndarray:
    """|ΔP| / P̄ between neighbouring samples after block-averaging to `step` s (edges trimmed unless edges=True)."""
    x = P if edges else trim_edges(P, dt)
    n = max(1, nsamp(step, dt))
    q = block_mean(x, n)
    return np.abs(np.diff(q)) / pbar


def lag_changes(P: np.ndarray, dt: float, lag: float, pbar: float) -> np.ndarray:
    """POST-HOC (added 2026-12-18 after the fixed share exceeded 1, see report): |P(t) - P(t - lag)| / P̄ between
    instantaneous native samples of the edge-trimmed run. Same lag as neighbouring blocks at step = lag, so
    p99(step_changes) / p99(lag_changes) isolates what the averaging itself removes."""
    x = trim_edges(P, dt)
    n = max(1, nsamp(lag, dt))
    return np.abs(x[n:] - x[:-n]) / pbar if len(x) > n else np.empty(0)


def dk_inner(P: np.ndarray, dt: float, pbar: float, k: float = K) -> np.ndarray:
    """d_k at samples whose two points are both outside the edges (for θ)."""
    x = trim_edges(P, dt)
    n = nsamp(k, dt)
    return np.abs(x[n:] - x[:-n]) / pbar if len(x) > n else np.empty(0)


def eligible_span(T: float) -> float:
    """Seconds of eligible onset time in a run of length T (onsets t in [PRE, T - H - EDGE])."""
    return max(0.0, (T - H - EDGE) - PRE)


def triggers(P: np.ndarray, dt: float, theta: float, pbar: float) -> np.ndarray:
    """Onset indices (see module doc)."""
    n, T = len(P), (len(P) - 1) * dt
    k, h = nsamp(K, dt), nsamp(H, dt)
    lo, hi = nsamp(PRE, dt), nsamp(T - H - EDGE, dt)
    if hi < lo:
        return np.empty(0, dtype=np.int64)
    i = np.arange(lo, hi + 1)
    i = i[i + h < n]
    d = np.abs(P[i] - P[i - k]) / pbar
    out, last, r = [], -10 ** 12, nsamp(REFR, dt)
    for s in i[d >= theta]:
        if s - last >= r:
            out.append(s)
            last = s
    return np.asarray(out, dtype=np.int64)


def rise_time(P: np.ndarray, dt: float, i: int, k: float = K) -> float:
    """10 -> 90 % time of the jump P[i - k] -> P[i] (first crossings)."""
    n = nsamp(k, dt)
    seg = P[i - n: i + 1]
    D = seg[-1] - seg[0]
    if D == 0:
        return np.nan
    y = (seg - seg[0]) / D
    return (np.argmax(y >= 0.9 - 1e-9) - np.argmax(y >= 0.1 - 1e-9)) * dt


def outcome(P: np.ndarray, dt: float, i: np.ndarray, pbar: float) -> dict:
    """Per-trigger size, direction, revert (spec) and not-continue (nb 38) flags."""
    k, h = nsamp(K, dt), nsamp(H, dt)
    D = P[i] - P[i - k]
    R = P[i + h] - P[i]
    s = np.sign(D)
    return {"d5": np.abs(D) / pbar, "up": D > 0,
            "revert": (R * s < 0) & (np.abs(R) >= 0.5 * np.abs(D)),
            "not_continue": ~((np.sign(R) == s) & (R != 0)),
            "rise_s": np.array([rise_time(P, dt, int(j)) for j in i])}


def _cross_time(y: np.ndarray, dt: float) -> float:
    a, b = y >= 0.1 - 1e-9, y >= 0.9 - 1e-9          # tolerance: float noise on exact synthetic ramps
    return (np.argmax(b) - np.argmax(a)) * dt if b.any() and a.any() else np.nan


def start_end(P: np.ndarray, dt: float, pbar: float) -> dict | None:
    T = (len(P) - 1) * dt
    if T < MIN_RUN_SE:
        return None
    e, h, w = nsamp(EDGE, dt), max(1, nsamp(0.5, dt)), nsamp(2 * EDGE, dt)
    s0, s1 = P[:h].mean(), P[e: 2 * e].mean()
    e1, e0 = P[len(P) - w: len(P) - e].mean(), P[-h:].mean()
    out = {"start_size": (s1 - s0) / pbar, "end_size": (e0 - e1) / pbar, "start_rise_s": np.nan, "end_fall_s": np.nan}
    if s1 != s0:
        out["start_rise_s"] = _cross_time((P[: e + 1] - s0) / (s1 - s0), dt)
    if e0 != e1:
        out["end_fall_s"] = _cross_time((P[len(P) - e - 1:] - e1) / (e0 - e1), dt)
    return out


def seen_at(P: np.ndarray, dt: float, trig: np.ndarray, theta: float, pbar: float, step: float) -> np.ndarray:
    """For each native trigger: is a change >= θ still seen when the run is averaged to `step` s (module doc)."""
    n = max(1, nsamp(step, dt))
    Q = block_mean(P, n)
    L = max(K, step)
    m = max(1, int(round(L / step)))
    if len(Q) <= m:
        return np.zeros(len(trig), bool)
    d = np.abs(Q[m:] - Q[:-m]) / pbar
    c = (np.arange(m, len(Q)) + 0.5) * n * dt     # block centre times
    hit = c[d >= theta]
    t = trig * dt
    return np.array([np.any((hit >= x - K) & (hit <= x + L + step)) for x in t], bool)


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else np.nan


def metadata_check(mean_pq: float, peak_pq: float, mean_md: float, peak_md: float, tol: float = 0.01) -> bool:
    return abs(mean_pq / mean_md - 1) <= tol and abs(peak_pq / peak_md - 1) <= tol


# ------------------------------------------------------------------- part C (spec "Part C run notes", 2026-12-18)
LAGS = (1, 2, 5, 10, 30, 60)            # s
BARS = {"E1": 0.10, "E2": 0.65, "F1": 0.10, "F2": 0.05}   # nb 38 / 38b bars (spec note 2)
MIN_FIT, MIN_EVAL = 200, 100
Z95 = 1.6448536269514722


def features(P: np.ndarray, dt: float, i: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """nb 38 site features from P only, known at onset index i (uses samples i - 60 s ... i), seas30 dropped."""
    n = {j: nsamp(j, dt) for j in LAGS}
    n1 = nsamp(1, dt)
    D = {j: P[i] - P[i - n[j]] for j in LAGS}
    win = lambda w: np.stack([P[i - a * n1] - P[i - (a + 1) * n1] for a in range(w)], axis=1)  # noqa: E731
    dk = D[5]
    sg = np.sign(dk)
    cols = {"D_k": dk, "abs_D_k": np.abs(dk), **{f"D{j}_aligned": D[j] * sg for j in LAGS},
            "std_d1_10": win(10).std(axis=1), "std_d1_60": win(60).std(axis=1), "P_now_kW": P[i] / 1000}
    names = list(cols)
    return np.column_stack([cols[c] for c in names]).astype(float), names


def targets(P: np.ndarray, dt: float, i: np.ndarray):
    """Aligned remaining change Ra = R_60 * sign(D_5), D_5, continuation flag (nb 38)."""
    R = P[i + nsamp(H, dt)] - P[i]
    D = P[i] - P[i - nsamp(K, dt)]
    cont = ((np.sign(R) == np.sign(D)) & (R != 0)).astype(int)
    return R * np.sign(D), D, cont


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def skill(y, p, base) -> float:
    return 1 - mae(y, p) / max(mae(y, base), 1e-12)


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)])


def boot_runs(y, p, base, runs, reps: int = 300, seed: int = 0) -> list[float]:
    """Paired bootstrap over evaluation runs of 1 - MAE(p) / MAE(base); quantiles 5 / 50 / 95 %."""
    rng = np.random.default_rng(seed)
    ur = np.unique(runs)
    if len(ur) < 5:
        return [np.nan] * 3
    idx = {r: np.flatnonzero(runs == r) for r in ur}
    out = []
    for _ in range(reps):
        tk = np.concatenate([idx[r] for r in rng.choice(ur, len(ur))])
        out.append(skill(y[tk], p[tk], base[tk]))
    return list(np.quantile(out, [0.05, 0.5, 0.95]))


def p_from_q05(est: float, q05: float) -> float:
    """One-sided p for effect > 0 (gate-table normal approximation)."""
    from math import erf, sqrt
    se = (est - q05) / Z95
    if not (np.isfinite(se) and se > 0):
        return float("nan")
    return 1 - 0.5 * (1 + erf(est / se / sqrt(2)))


def holm(p: list[float]) -> list[float]:
    m, order = len(p), sorted(range(len(p)), key=lambda j: p[j])
    adj, run = [0.0] * m, 0.0
    for r, j in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[j]))
        adj[j] = run
    return adj


# ------------------------------------------------------------------------------------------------- self-test
def self_test(verbose: bool = True) -> None:
    dt = 0.1
    t = np.arange(0, 300 + dt / 2, dt)

    # 1. one instant step at 150 s that stays: one trigger at 150 s, size 1000 / P̄, up, no revert,
    #    not-continue (R = 0 counts as not continuing in nb 38), rise time 0 (one sample).
    P = np.where(t >= 150, 2000.0, 1000.0)
    pb = P.mean()
    tr = triggers(P, dt, 0.1, pb)
    assert len(tr) == 1 and abs(tr[0] * dt - 150) < 1e-9, tr
    o = outcome(P, dt, tr, pb)
    assert abs(o["d5"][0] - 1000 / pb) < 1e-12 and o["up"][0] and not o["revert"][0] and o["not_continue"][0]
    assert o["rise_s"][0] == 0

    # 2. a 30-s pulse up at 150 s, back down at 180 s: reverts; second step down is inside the refractory -> 1 trigger.
    P = np.where((t >= 150) & (t < 180), 2000.0, 1000.0)
    pb = P.mean()
    tr = triggers(P, dt, 0.1, pb)
    o = outcome(P, dt, tr, pb)
    assert len(tr) == 1 and o["revert"][0] and o["not_continue"][0]
    # two steps 70 s apart (both eligible: onsets must lie in [60, 230] s) -> 2 triggers; 30 s apart -> 1
    P = 1000.0 + 1000.0 * (t >= 100) + 1000.0 * (t >= 170)
    assert len(triggers(P, dt, 0.1, P.mean())) == 2
    P = 1000.0 + 1000.0 * (t >= 100) + 1000.0 * (t >= 130)
    assert len(triggers(P, dt, 0.1, P.mean())) == 1
    # a step at 240 s lies after T - 70 = 230 s -> no trigger; a run of 120 s has no eligible onset at all
    assert len(triggers(np.where(t >= 240, 2000.0, 1000.0), dt, 0.1, 1500.0)) == 0
    assert eligible_span(120) == 0 and eligible_span(300) == 170

    # 3. rise time of a linear 2-s ramp 150 -> 152 s, looked at from t = 155 s: 10 -> 90 % = 1.6 s
    P = np.interp(t, [0, 150, 152, 300], [1000, 1000, 2000, 2000])
    assert abs(rise_time(P, dt, nsamp(155, dt)) - 1.6) < 1e-9

    # 4. sawtooth, period 5 s, rise 0 -> A over the period then drop: native p99 |ΔP| = 0.98 A (the drop),
    #    1-s blocks keep 0.8 A (share 0.8 / 0.98), 10-s blocks are constant (share 0).
    A = 100.0
    ts = np.arange(0, 400, dt)
    P = 1000.0 + A * ((ts % 5.0) / 5.0)
    pb = 1.0
    nat = q(step_changes(P, dt, dt, pb), 0.99)
    s1 = q(step_changes(P, dt, 1.0, pb), 0.99)
    s10 = q(step_changes(P, dt, 10.0, pb), 0.99)
    assert abs(nat - 0.98 * A) < 1e-6 and abs(s1 - 0.8 * A) < 1e-6 and s10 < 1e-9, (nat, s1, s10)

    # 5. a step survives averaging to 1 and 10 s; a 1-s spike of the same height does not survive 10 s
    P = np.where(t >= 150, 2000.0, 1000.0)
    tr = triggers(P, dt, 0.5, 1000.0)
    assert seen_at(P, dt, tr, 0.5, 1000.0, 1.0).all() and seen_at(P, dt, tr, 0.5, 1000.0, 10.0).all()
    P = np.where((t >= 150) & (t < 151), 2000.0, 1000.0)
    tr = triggers(P, dt, 0.5, 1000.0)
    assert len(tr) == 1
    assert seen_at(P, dt, tr, 0.5, 1000.0, 1.0).all() and not seen_at(P, dt, tr, 0.5, 1000.0, 10.0).any()

    # 6. start / end steps: idle 500 W for 1 s, linear to 1500 W by 3 s, flat, down to 500 W over the last 3 -> 1 s
    P = np.interp(t, [0, 1, 3, 297, 299, 300], [500, 500, 1500, 1500, 500, 500])
    pb = P.mean()
    se = start_end(P, dt, pb)
    assert abs(se["start_size"] - 1000 / pb) < 1e-9 and abs(se["end_size"] + 1000 / pb) < 1e-9
    assert abs(se["start_rise_s"] - 1.6) < 1e-9 and abs(se["end_fall_s"] - 1.6) < 1e-9
    assert start_end(P[: nsamp(30, dt)], dt, pb) is None

    # 7. θ samples exclude the edges; metadata check tolerance 1 %
    P = np.where(t < 5, 0.0, 1000.0)                      # load step inside the first 10 s
    assert dk_inner(P, dt, 1000.0).max() == 0
    assert metadata_check(1000, 2000, 1009, 1985) and not metadata_check(1000, 2000, 1020, 2000)

    # 8. post-hoc same-lag share: on a straight ramp, block means and instantaneous samples change alike (ratio 1)
    P = 1000.0 + 2.0 * t
    for st in (1.0, 10.0):
        assert abs(q(step_changes(P, dt, st, 1.0), 0.99) / q(lag_changes(P, dt, st, 1.0), 0.99) - 1) < 1e-9

    # 9. part C: features use only samples up to the onset (changing the future leaves them unchanged);
    #    targets on a step that stays: Ra = 0, cont = 0; a ramp that goes on: Ra > 0, cont = 1
    P = np.where(t >= 150, 2000.0, 1000.0)
    i = np.array([nsamp(150, dt)])
    X, _ = features(P, dt, i)
    P2 = P.copy()
    P2[i[0] + 1:] += 500
    assert np.array_equal(X, features(P2, dt, i)[0]) and X[0, 0] == 1000
    Ra, D, c = targets(P, dt, i)
    assert Ra[0] == 0 and c[0] == 0 and D[0] == 1000
    Ra, D, c = targets(P2, dt, i)
    assert Ra[0] == 500 and c[0] == 1
    # 10. skill / bootstrap / Holm / p: perfect model -> skill 1; equal predictions -> bootstrap quantiles 0;
    #     Holm of (0.01, 0.04, 0.03) = (0.03, 0.06, 0.06); p(est = 1.645 SE) = 0.05
    y = np.arange(20.0)
    assert skill(y, y, np.zeros(20)) == 1
    assert boot_runs(y, y + 1, y + 1, np.repeat(np.arange(5), 4)) == [0.0, 0.0, 0.0]
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert abs(p_from_q05(1.0, 0.0) - 0.05) < 1e-6
    assert wmedian(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 5.0])) == 3.0
    if verbose:
        print("self-test passed (10 groups)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        self_test()
