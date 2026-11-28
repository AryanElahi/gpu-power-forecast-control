"""two_stage.py: a separate model for down-ramp minutes (notebook 34, PM100, validation only).

Target: the site change dP_h(t) = P(t + h) - P(t) in kW, modelled relative to the trailing 24-hour mean L24
(r = dP / L24, prediction back in kW = r_hat * L24). Persistence predicts 0.

Models, all fitted on train origins only, scored on validation:
  G   normal model alone: LightGBM with L1 (median) loss on all train minutes
  N   normal expert: the same model on train minutes without a down-ramp
  R   ramp expert: linear median regression (few rows: ~1 % of minutes) on train down-ramp minutes
  p   detector: P(down-ramp within h | site features + expected end drop), logistic (as in notebook 31)
  two-stage forecast = p * R + (1 - p) * N
The L1 loss matches the MAE gate (data-project playbook section 1). Settings are fixed in advance, not tuned on
validation (validation decides the gate).

Ramp type of a minute (atlas categories, sign of the change): the group of categories (job end / job start / running
jobs) that contributes most in the direction of the change.

numpy, polars, scikit-learn and LightGBM.
"""
from __future__ import annotations

import numpy as np
import polars as pl

GROUPS = {"end": ["end_deadline", "end_completed", "end_cancelled", "end_failed", "end_other"],
          "start": ["start_queued", "start_new"],
          "running": ["cont_young", "cont_old", "cont_gap"]}
LGB_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1)


def ramp_type(table: pl.DataFrame) -> np.ndarray:
    """Per row of an atlas table: 'end', 'start' or 'running', the group carrying most of the change in its direction."""
    sgn = np.sign(table["dP_md_kW"].fill_null(0).to_numpy())
    names = list(GROUPS)
    contrib = np.column_stack([table.select(pl.sum_horizontal(GROUPS[g])).to_series().fill_null(0).to_numpy() for g in names])
    return np.array(names)[np.argmax(contrib * sgn[:, None], axis=1)]


def fit_predict(Xtr, rtr, dtr, Xva, ptr_va, seed: int = 0):
    """Fit G, N, R on train (relative targets rtr, down-ramp flags dtr) and return validation predictions (relative).

    ptr_va: detector probabilities on validation. Returns dict with keys G, N, R, two_stage.
    """
    import lightgbm as lgb
    from sklearn.linear_model import QuantileRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    dtr = np.asarray(dtr, bool)
    g = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed).fit(Xtr, rtr)
    n = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed).fit(Xtr[~dtr], rtr[~dtr])
    r = make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=1e-3, solver="highs")).fit(Xtr[dtr], rtr[dtr])
    out = {"G": g.predict(Xva), "N": n.predict(Xva), "R": r.predict(Xva)}
    p = np.clip(np.asarray(ptr_va, float), 0, 1)
    out["two_stage"] = p * out["R"] + (1 - p) * out["N"]
    return out


def mae(y, pred, mask=None) -> float:
    m = np.isfinite(y) & np.isfinite(pred) if mask is None else (mask & np.isfinite(y) & np.isfinite(pred))
    return float(np.mean(np.abs(y[m] - pred[m]))) if m.any() else float("nan")


def boot_gain(y, base, new, mask, days, reps: int = 300, seed: int = 0) -> np.ndarray:
    """Day-block bootstrap of the relative MAE gain 1 - MAE(new) / MAE(base) on rows in mask; quantiles 5/50/95 %."""
    rng = np.random.default_rng(seed)
    ud = np.unique(days)
    if len(ud) < 5:
        return np.array([np.nan] * 3)
    idx = {d: np.flatnonzero(days == d) for d in ud}
    out = []
    for _ in range(reps):
        take = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        cnt = np.bincount(take, minlength=len(y)).astype(float) * mask   # rows drawn twice count twice
        if cnt.sum() == 0:
            continue
        e0, e1 = np.abs(y - base), np.abs(y - new)
        out.append(1 - np.sum(cnt * e1) / max(np.sum(cnt * e0), 1e-12))
    return np.quantile(out, [0.05, 0.5, 0.95])


def self_test(verbose: bool = True) -> None:
    rng = np.random.default_rng(0)
    # ramp_type: end part dominates a negative change, start part a positive one
    t = pl.DataFrame({"dP_md_kW": [-5.0, 4.0, -1.0], "end_completed": [-4.0, 0.0, -0.2], "start_new": [0.0, 3.5, 0.0],
                      "cont_old": [-1.0, 0.5, -0.8], **{c: [0.0] * 3 for c in sum(GROUPS.values(), [])
                                                        if c not in ("end_completed", "start_new", "cont_old")}})
    assert ramp_type(t).tolist() == ["end", "start", "running"]
    # synthetic: a hidden switch d; with d the change is -1 * x0, without it small noise; a detector knows d well
    n = 6000
    X = rng.normal(size=(n, 3))
    d = (X[:, 1] > 1.6)
    y = np.where(d, -1.0 - 0.5 * X[:, 0], 0.05 * rng.normal(size=n))
    tr, va = slice(0, 4000), slice(4000, n)
    p = 1 / (1 + np.exp(-8 * (X[va, 1] - 1.6)))
    pr = fit_predict(X[tr], y[tr], d[tr], X[va], p)
    dv = d[va]
    zero = np.zeros(n - 4000)
    assert mae(y[va], pr["two_stage"], dv) < 0.8 * mae(y[va], zero, dv)
    assert mae(y[va], pr["two_stage"], ~dv) < 0.1
    assert mae(y[va], pr["R"], dv) < mae(y[va], pr["N"], dv)
    q = boot_gain(y[va], zero, pr["two_stage"], dv.astype(float), np.arange(n - 4000) // 100)
    assert q[0] > 0, q
    if verbose:
        print("two_stage self_test passed: ramp types, experts, mixture beats persistence on ramp rows, bootstrap")
