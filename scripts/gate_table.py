"""One table of all gates of the ramp-predictability line (notebooks 30-46), with Holm and Benjamini-Hochberg
corrections over the 20 inferential criteria (18 + nb 48 M1 / M2). Rules fixed in project-archive/03-plans/gate-table.md before running.

Reads only the committed summary JSONs in reports/. Writes reports/gate_table/{gate_table.csv, gate_table.md,
gate_table.json}.

Bootstrap criteria store only the estimate and the day-block q05, so their one-sided p is a normal approximation:
SE = (est - q05) / 1.645, p = 1 - Phi(est / SE).

Run: python scripts/gate_table.py          (self-test: python scripts/gate_table.py --self-test)
"""
import json
import sys
from math import erf, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
Z95 = 1.6448536269514722


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def p_from_q05(est, q05):
    """One-sided p for effect > 0 from the estimate and the bootstrap 5 % quantile (normal approximation)."""
    se = (est - q05) / Z95
    if not se > 0:
        return float("nan")
    return 1 - phi(est / se)


def holm(p):
    m, order = len(p), sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def bh(p):
    m, order = len(p), sorted(range(len(p)), key=lambda i: p[i], reverse=True)
    adj, run = [0.0] * m, 1.0
    for r, i in enumerate(order):
        run = min(run, p[i] * m / (m - r))
        adj[i] = run
    return adj


def load(rel):
    return json.loads((REP / rel).read_text())


# (id, notebook, site, criterion, json, est key, q05 key or None, p key or None, pass key, extra thresholds text)
FAMILY = [
    ("T1", "30", "MIT", "G3 per-job telemetry AUC gain", "job_ramps/job_ramps_summary.json", "G3_auc_gain", "G3_gain_q05", None, "G3"),
    ("T2", "30-PM100", "PM100", "G3 per-job telemetry AUC gain", "pm100/pm100_summary.json", "G3_auc_gain", "G3_gain_q05", None, "G3"),
    ("T3", "31", "PM100", "P1 job-end AUC gain (h15)", "pm100_job_ends/job_ends_summary.json", "P1_auc_gain_down", "P1_gain_q05", None, "P1"),
    ("T4", "32", "MIT", "P1 job-end AUC gain (h15)", "mit_job_ends/job_ends_summary.json", "P1_auc_gain_down", "P1_gain_q05", None, "P1"),
    ("T5", "33", "MIT 1 week (1 s)", "S3 AUC gain at 10 s", "second_scale/second_scale_summary.json", "S3_auc_gain_10s", "S3_gain_q05_10s", None, None),
    ("T6", "37", "MIT 31 weeks (1 s)", "S3 AUC gain at 10 s", "second_full/second_full_summary.json", "S3_auc_gain_10s", "S3_gain_q05_10s", None, None),
    ("T7", "34", "PM100", "two-stage down-ramp gain (h15)", "pm100_two_stage/two_stage_summary.json", "down_gain_q50", "down_gain_q05", None, "pass"),
    ("T8", "38", "MIT (1 s)", "E1 early skill vs R = 0", "early_ramps/early_ramps_summary.json", "E1_best_skill", "E1_skill_q05", None, "E1"),
    ("T9", "38b", "MIT (1 s)", "F1 skill vs best fall-back", "early_baselines/early_baselines_summary.json", "F1_skill_vs_best", "F1_q05", None, "F1"),
    ("T10", "40", "Summit", "G3 per-job telemetry AUC gain", "summit/summit_summary.json", "G3_auc_gain", "G3_gain_q05", None, "G3"),
    ("T11", "41", "Summit", "P1 job-end AUC gain (h15)", "summit_job_ends/job_ends_summary.json", "P1_auc_gain_down", "P1_gain_q05", None, "P1"),
    ("T12", "41b", "PM100", "L1 job-end gain, Summit-like features", "pm100_job_ends_ablation/ablation_summary.json", "L1_gain_summit_like", "L1_q05", None, "L1"),
    ("T13", "42", "Summit (10 s)", "E1 early skill vs R = 0", "summit_early/summit_early_summary.json", "E1_best_skill", "E1_q05", None, "E1"),
    ("T14", "42", "Summit (10 s)", "F1 skill vs best baseline", "summit_early/summit_early_summary.json", "F1_skill_vs_best_baseline", "F1_q05", None, "F1"),
    ("T15", "42b", "MIT (10 s)", "E1 early skill vs R = 0", "early_mit10/mit10_early_summary.json", "E1_best_skill", "E1_q05", None, "E1"),
    ("T16", "42b", "MIT (10 s)", "F1 skill vs best baseline", "early_mit10/mit10_early_summary.json", "F1_skill_vs_best_baseline", "F1_q05", None, "F1"),
    ("T17", "43", "3 sites (14 site-months)", "R1 rho(top-5 down share, job-end gain) < 0", "site_rule_joint/joint_gate.json", "R1_rho_X1_gain", None, "R1_perm_p_one_sided_neg", "R1"),
    ("T18", "46", "Summit sub-sites (39)", "S1 rho(log nodes, F1) < 0", "summit_subsites/subsite_summary.json", "S1_rho_lognodes_F1", None, "S1_perm_p_one_sided", "S1"),
    ("T19", "48", "Summit job classes", "M1 F1 of small jobs (C5, 1-45 nodes) >= 0.10", "summit_job_mix/job_mix_summary.json", "M1_F1_C5", "M1_q05", None, "M1"),
    ("T20", "48", "Summit job classes", "M2 F1(C5) - median F1(random equal-size job sets) >= 0.05", "summit_job_mix/job_mix_summary.json", "M2_diff", "M2_q05", None, "M2"),
]

# Summit per-job rows re-run on carried tables (03-plans/summit-carried-rerun.md). The end rule failed calibration, so
# the two bounds are "cut at midnight" (original) and "carried until the nodes are reused". Replacement rule (fixed
# before the re-run): a decision stands only if both bounds agree, otherwise "not decidable"; p = the larger of the two.
BOUNDS = {"T10": "summit_reuse/summit_summary.json",
          "T11": "summit_job_ends_reuse/job_ends_summary.json",
          "T17": "site_rule_joint/joint_gate_reuse.json"}

# Threshold criteria (no test): (notebook, site, criterion, json, value key, pass key)
THRESH = [
    ("30", "MIT", "G1 top-5 job share of ramps", "job_ramps/job_ramps_summary.json", "G1_top5_wmean", "G1"),
    ("30", "MIT", "G2 carrier power known in advance", "job_ramps/job_ramps_summary.json", "G2_prior_job_power_share", "G2"),
    ("30-PM100", "PM100", "G1 top-5 job share of ramps", "pm100/pm100_summary.json", "G1_top5_wmean", "G1"),
    ("30-PM100", "PM100", "G2 carrier power known in advance", "pm100/pm100_summary.json", "G2_prior_job_power_share", "G2"),
    ("31", "PM100", "P2 R2 of end drop by expected drop", "pm100_job_ends/job_ends_summary.json", "P2_r2_E_by_D", "P2"),
    ("32", "MIT", "P2 R2 of end drop by expected drop", "mit_job_ends/job_ends_summary.json", "P2_r2_E_by_D", "P2"),
    ("33", "MIT 1 week", "S1 swing / minute-change ratio", "second_scale/second_scale_summary.json", "S1_swing_over_minute_change_p99", "S1"),
    ("33", "MIT 1 week", "S2 top-5 share at 10 s", "second_scale/second_scale_summary.json", "S2_top5_wmean_10s", "S2"),
    ("37", "MIT 31 weeks", "S1 swing / minute-change ratio", "second_full/second_full_summary.json", "S1_ratio_pooled", "S1"),
    ("37", "MIT 31 weeks", "S2 top-5 share at 10 s", "second_full/second_full_summary.json", "S2_top5_wmean_10s", "S2"),
    ("37", "MIT 31 weeks", "C1 share of top job", "second_full/second_full_summary.json", "C1_share_top_job_10s", "C1"),
    ("37", "MIT 31 weeks", "C2 rest top-5 share", "second_full/second_full_summary.json", "C2_rest_top5_wmean_10s", "C2"),
    ("38", "MIT (1 s)", "E2 continuation AUC", "early_ramps/early_ramps_summary.json", "E2_best_auc_continue", "E2"),
    ("38b", "MIT (1 s)", "F2 AUC gain over size only", "early_baselines/early_baselines_summary.json", "F2_gain", "F2"),
    ("40", "Summit", "G1 top-5 job share of ramps", "summit/summit_summary.json", "G1_top5_wmean", "G1"),
    ("40", "Summit", "G2 carrier power known in advance", "summit/summit_summary.json", "G2_prior_job_power_share", "G2"),
    ("40", "Summit", "S1 10-s swing ratio", "summit/summit_summary.json", "S1_ratio_10s", "S1"),
    ("41", "Summit", "P2 R2 of end drop by expected drop", "summit_job_ends/job_ends_summary.json", "P2_r2_E_by_D", "P2"),
    ("42", "Summit (10 s)", "E2 continuation AUC", "summit_early/summit_early_summary.json", "E2_auc_continue", "E2"),
    ("42", "Summit (10 s)", "F2 AUC gain over size only", "summit_early/summit_early_summary.json", "F2_gain", "F2"),
    ("42b", "MIT (10 s)", "E2 continuation AUC", "early_mit10/mit10_early_summary.json", "E2_auc_continue", "E2"),
    ("42b", "MIT (10 s)", "F2 AUC gain over size only", "early_mit10/mit10_early_summary.json", "F2_gain", "F2"),
    ("43", "3 sites", "R2 within-site rho", "site_rule_joint/joint_gate.json", "R2_rho_within_site", "R2"),
    ("46", "Summit sub-sites", "S2 median F1 of 72-node groups", "summit_subsites/subsite_summary.json", "S2_median_F1_1bucket", "S2"),
]

CONFIRM = [
    ("35", "PM100 test month", "P1 job-end AUC gain (h15)", "pm100_test/test_summary.json", "gate_test_h15", "P1_auc_gain_down", "P1_gain_q05", "P1"),
    ("44", "MIT test month (1 s)", "E1 early skill vs R = 0", "early_test_dl/early_test/early_test_summary.json", "gate", "E1_skill", "E1_q05", "E1"),
    ("44", "MIT test month (1 s)", "F1 skill vs best baseline", "early_test_dl/early_test/early_test_summary.json", "gate", "F1_skill_vs_best_baseline", "F1_q05", "F1"),
]


def gate_of(d):
    return d.get("gate", d.get("gate_test_h15", d))


def build():
    rows = []
    for tid, nb, site, crit, rel, ek, qk, pk, passk in FAMILY:
        g = gate_of(load(rel))
        est = float(g[ek])
        q05 = float(g[qk]) if qk else None
        p = float(g[pk]) if pk else p_from_q05(est, q05)
        if passk is None:   # nb 33 / 37 S3 is a composite gate; the AUC-gain part is q05 > 0
            passed = q05 > 0
        else:
            passed = bool(g[passk])
        row = {"id": tid, "notebook": nb, "site": site, "criterion": crit, "estimate": est, "q05": q05,
               "p_kind": "permutation" if pk else "bootstrap normal approx.", "p_raw": p,
               "gate_pass_as_run": passed, "estimate_reuse": None, "q05_reuse": None,
               "decision": "pass" if passed else "fail"}
        if tid in BOUNDS:
            g2 = gate_of(load(BOUNDS[tid]))
            e2 = float(g2[ek])
            q2 = float(g2[qk]) if qk else None
            p2 = float(g2[pk]) if pk else p_from_q05(e2, q2)
            pass2 = bool(g2[passk])
            row.update(estimate_reuse=e2, q05_reuse=q2, p_raw=max(p, p2), gate_pass_as_run=bool(passed and pass2),
                       decision=("pass" if passed and pass2 else "fail" if not (passed or pass2) else "not decidable"))
        rows.append(row)
    ps = [r["p_raw"] for r in rows]
    for r, h, b in zip(rows, holm(ps), bh(ps)):
        r["p_holm"], r["p_bh"] = h, b
        r["survives_holm"] = bool(r["gate_pass_as_run"] and h < 0.05)
        r["survives_bh"] = bool(r["gate_pass_as_run"] and b < 0.05)
    thr = []
    for nb, site, crit, rel, vk, passk in THRESH:
        g = gate_of(load(rel))
        thr.append({"notebook": nb, "site": site, "criterion": crit, "value": float(g[vk]), "pass": bool(g[passk])})
    conf = []
    for nb, site, crit, rel, block, ek, qk, passk in CONFIRM:
        g = load(rel)[block]
        est, q05 = float(g[ek]), float(g[qk])
        conf.append({"notebook": nb, "site": site, "criterion": crit, "estimate": est, "q05": q05,
                     "p_raw": p_from_q05(est, q05), "pass": bool(g[passk])})
    return rows, thr, conf


def fmt(x, nd=3):
    if x is None:
        return ""
    if isinstance(x, bool):
        return "yes" if x else "no"
    if x != x:
        return "n/a"
    return f"{x:.1e}" if 0 < abs(x) < 10 ** -nd else f"{x:.{nd}f}"


def write(rows, thr, conf):
    out = REP / "gate_table"
    out.mkdir(exist_ok=True)
    cols = list(rows[0])
    (out / "gate_table.csv").write_text("\n".join([",".join(cols)] + [",".join(
        f'"{r[c]}"' if isinstance(r[c], str) else ("" if r[c] is None else str(r[c])) for c in cols) for r in rows]) + "\n")
    passes = [r for r in rows if r["gate_pass_as_run"]]
    lost = [r["id"] for r in passes if not r["survives_holm"]]
    text = (f"Every positive gate holds after a Holm correction over {len(rows)} tests." if not lost else
            f"Nominal passes not significant after Holm: {', '.join(lost)}.")
    md = ["# Gate table (ramp-predictability line, notebooks 30–48, test months nb 35 / 44)", "",
          "Rules: `project-archive/03-plans/gate-table.md` (fixed before computing). One-sided tests of effect > 0; "
          "bootstrap p-values are a normal approximation from the estimate and the day-block q05.", "",
          f"**Result: {text}** ({len(passes)} of {len(rows)} criteria passed as run; "
          f"{sum(r['survives_holm'] for r in rows)} survive Holm, {sum(r['survives_bh'] for r in rows)} survive BH.)", "",
          "## Inferential criteria (corrected together)", "",
          "| id | nb | site | criterion | estimate | q05 | estimate / q05 (reuse) | p raw | p Holm | p BH | decision | survives Holm |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        alt = ("" if r["estimate_reuse"] is None else fmt(r["estimate_reuse"]) if r["q05_reuse"] is None
               else f"{fmt(r['estimate_reuse'])} / {fmt(r['q05_reuse'])}")
        md.append(f"| {r['id']} | {r['notebook']} | {r['site']} | {r['criterion']} | {fmt(r['estimate'])} | {fmt(r['q05'])} | {alt} | "
                  f"{fmt(r['p_raw'], 4)} | {fmt(r['p_holm'], 4)} | {fmt(r['p_bh'], 4)} | {r['decision']} | {fmt(r['survives_holm'])} |")
    md += ["", "Summit per-job rows (T10, T11, T17): ClusterWise cuts jobs at midnight; estimate = cut at midnight (original), "
           "reuse = jobs carried until their nodes are reused (03-plans/summit-carried-rerun.md). A decision stands only if both "
           "bounds agree; p raw = the larger of the two."]
    md += ["", "## Threshold criteria (no test, not corrected)", "", "| nb | site | criterion | value | pass |", "|---|---|---|---|---|"]
    md += [f"| {t['notebook']} | {t['site']} | {t['criterion']} | {fmt(t['value'])} | {fmt(t['pass'])} |" for t in thr]
    md += ["", "## Confirmation on a test month (single pre-specified test, not in the family)", "",
           "| nb | site | criterion | estimate | q05 | p raw | pass |", "|---|---|---|---|---|---|---|"]
    md += [f"| {c['notebook']} | {c['site']} | {c['criterion']} | {fmt(c['estimate'])} | {fmt(c['q05'])} | {fmt(c['p_raw'], 4)} | {fmt(c['pass'])} |" for c in conf]
    (out / "gate_table.md").write_text("\n".join(md) + "\n")
    (out / "gate_table.json").write_text(json.dumps({"conclusion": text, "n_tests": len(rows), "family": rows,
                                                     "thresholds": thr, "confirmation": conf}, indent=1))
    return text


def self_test():
    # Holm / BH against hand-computed values
    p = [0.01, 0.04, 0.03, 0.20]
    assert [round(x, 6) for x in holm(p)] == [0.04, 0.09, 0.09, 0.2], holm(p)
    assert [round(x, 6) for x in bh(p)] == [0.04, 0.053333, 0.053333, 0.2], bh(p)
    # normal approximation: est = 2 SE above 0, q05 = est - 1.645 SE
    assert abs(p_from_q05(2.0, 2.0 - Z95) - (1 - phi(2.0))) < 1e-12
    assert p_from_q05(0.0, -1.0) == 0.5
    print("self-test passed")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        self_test()
        print(write(*build()))
