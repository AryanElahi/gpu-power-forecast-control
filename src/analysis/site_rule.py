"""site_rule.py: job-end gain per site-month, out of sample (leave one month out). Plan: project-archive/03-plans/site-rule.md.

For one site and horizon h, given the job rows of notebooks 31 / 32 / 41 (one row per origin minute t and running job,
features known at t, label y_h = the job ends within h):
  1. end probabilities per row from LightGBM fitted on all OTHER months (each month predicted by a model that never saw it),
  2. expected end drop per origin D(t) = -sum_j pi_j p_j(t),
  3. down-ramp probe per held-out month: logistic regression on site features (base) vs site features + D (full), both
     fitted on the other months; AUC on the held-out month; gain = AUC(full) - AUC(base).
  4. R2 of the atlas end part E by D within the month.
Models are passed in (LightGBM / scikit-learn live in the notebook environment); only numpy and polars here.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def months(epoch_s) -> np.ndarray:
    """'YYYY-MM' (UTC) of epoch seconds."""
    return np.datetime_as_string(np.asarray(epoch_s, dtype="int64").astype("datetime64[s]"), unit="M")


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = np.empty(len(s)); o = np.argsort(s, kind="mergesort"); r[o] = np.arange(1, len(s) + 1)
    # average ranks of ties
    ss = s[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def lomo_scores(X: np.ndarray, y: np.ndarray, mon: np.ndarray, make_model) -> np.ndarray:
    """P(y = 1) per row from a model fitted on all other months."""
    out = np.full(len(y), np.nan)
    for m in np.unique(mon):
        te = mon == m
        if (~te).sum() == 0 or y[~te].min() == y[~te].max():
            continue
        out[te] = make_model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return out


def expected_drop(t: np.ndarray, p_kW: np.ndarray, w: np.ndarray) -> pl.DataFrame:
    """Per origin t: -sum_j w_j p_j (kW)."""
    return (pl.DataFrame({"t": t, "v": -np.asarray(w, float) * np.asarray(p_kW, float)})
              .group_by("t").agg(pl.col("v").sum().alias("D_kW")).sort("t"))


def lomo_probe(base: np.ndarray, extra: np.ndarray, y: np.ndarray, mon: np.ndarray, make_clf, min_pos: int = 30) -> pl.DataFrame:
    """Per held-out month: AUC of base vs base + extra (both fitted on the other months)."""
    full = np.column_stack([base, extra])
    rows = []
    for m in np.unique(mon):
        te = mon == m
        tr = ~te
        ok_tr = tr & np.isfinite(full).all(1)
        ok_te = te & np.isfinite(full).all(1)
        r = {"month": str(m), "n": int(ok_te.sum()), "n_pos": int(y[ok_te].sum()), "rate": float(y[ok_te].mean()) if ok_te.any() else np.nan}
        if r["n_pos"] < min_pos or y[ok_tr].min() == y[ok_tr].max() or y[ok_te].min() == y[ok_te].max():
            rows.append({**r, "auc_base": np.nan, "auc_full": np.nan, "gain": np.nan}); continue
        a0 = auc(y[ok_te], make_clf().fit(base[ok_tr], y[ok_tr]).predict_proba(base[ok_te])[:, 1])
        a1 = auc(y[ok_te], make_clf().fit(full[ok_tr], y[ok_tr]).predict_proba(full[ok_te])[:, 1])
        rows.append({**r, "auc_base": a0, "auc_full": a1, "gain": a1 - a0})
    return pl.DataFrame(rows)


def r2_by_month(E: np.ndarray, D: np.ndarray, mon: np.ndarray) -> pl.DataFrame:
    rows = []
    for m in np.unique(mon):
        k = mon == m
        e, d = E[k], D[k]
        ss = np.sum((e - e.mean()) ** 2)
        rows.append({"month": str(m), "r2_E_by_D": float(1 - np.sum((e - d) ** 2) / ss) if ss > 0 else np.nan,
                     "corr_E_D": float(np.corrcoef(e, d)[0, 1]) if k.sum() > 2 and np.std(d) > 0 else np.nan})
    return pl.DataFrame(rows)


def self_test(verbose: bool = True) -> None:
    rng = np.random.default_rng(0)
    # auc with ties
    assert abs(auc(np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.4, 0.8])) - 0.875) < 1e-12
    assert np.isnan(auc(np.array([1, 1]), np.array([0.2, 0.3])))
    assert months(np.array([1_580_515_200])).tolist() == ["2020-02"]

    class Mean:   # tiny classifier on the last column: P(y = 1 | x > 0) from training data (enough to test leakage)
        def fit(self, X, y):
            x = X[:, -1] > 0
            self.p = (y[x].mean() if x.any() else 0.5, y[~x].mean() if (~x).any() else 0.5); return self
        def predict_proba(self, X):
            p = np.where(X[:, -1] > 0, self.p[0], self.p[1]); return np.column_stack([1 - p, p])

    n = 3000
    mon = np.repeat(np.array(["2020-01", "2020-02", "2020-03"]), n // 3)
    X = rng.normal(size=(n, 1)); y = (X[:, 0] + rng.normal(0, 0.5, n) > 0).astype(int)
    s = lomo_scores(X, y, mon, Mean)
    y2 = y.copy(); k = mon == "2020-02"; y2[k] = rng.permutation(y2[k])     # shuffling a month's labels
    s2 = lomo_scores(X, y2, mon, Mean)
    assert np.allclose(s[k], s2[k]), "a month's predictions must not depend on its own labels"
    assert not np.allclose(s[~k], s2[~k])
    D = expected_drop(np.array([1, 1, 2]), np.array([2.0, 3.0, 1.0]), np.array([0.5, 1.0, 0.0]))
    assert D["D_kW"].to_list() == [-4.0, 0.0]
    base = rng.normal(size=(n, 1)); extra = X
    pr = lomo_probe(base, extra, y, mon, Mean)
    assert pr.height == 3 and (pr["gain"] > 0.2).all()
    rr = r2_by_month(np.arange(n, dtype=float), np.arange(n, dtype=float), mon)
    assert np.allclose(rr["r2_E_by_D"].to_numpy(), 1.0)
    if verbose:
        print("site_rule self_test passed: auc (ties), months, leave-one-month-out without leakage, expected drop, probe, R2")


if __name__ == "__main__":
    self_test()
