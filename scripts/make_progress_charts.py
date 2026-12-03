"""Charts for the supervisor progress deck (2 Dec 2026), from the aggregate report files only.

    python scripts/make_progress_charts.py <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

INK, SOFT, GRID, BG = "#14213D", "#4A5568", "#D9D6CC", "#F7F5EF"
BLUE, ORANGE, TEAL, GREY = "#2F5FD0", "#D9762B", "#1F7A6E", "#9AA0A6"
SITE = {"MIT": BLUE, "PM100": ORANGE, "Summit": TEAL}
_have = {f.name for f in font_manager.fontManager.ttflist}
fam = next((f for f in ("Inter", "Helvetica Neue", "Arial") if f in _have), "DejaVu Sans")
plt.rcParams.update({"font.family": fam, "font.size": 20, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "legend.frameon": False,
                     "axes.titlesize": 22, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=120)
    plt.close(fig)


def jl(p):
    d = json.loads((R / p).read_text())
    return d.get("gate", d)


# 1 point forecasts vs persistence (PM100, nb 34)
m = pd.read_csv(R / "pm100_two_stage/two_stage_mae.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
mods = [("persistence", "Persistence", GREY), ("G", "LightGBM (global)", BLUE), ("two_stage", "Two-stage", ORANGE)]
x = np.arange(3)
for i, (k, lab, c) in enumerate(mods):
    v = m[m.model == k].set_index("h")
    ax[0].bar(x + (i - 1) * 0.27, v["mae_all"].values, 0.27, color=c, label=lab)
    ax[1].bar(x + (i - 1) * 0.27, v["mae_down-ramp"].values, 0.27, color=c)
for a, t in zip(ax, ["All minutes: MAE (kW)", "Down-ramp minutes: MAE (kW)"]):
    a.set_xticks(x, ["1 min", "5 min", "15 min"]); a.set_title(t); a.grid(axis="x", visible=False)
ax[0].legend(fontsize=18, loc="upper left")
save(fig, "c01_persistence")

# 2 minute data hides fast swings (MIT 1 s per week, nb 37; Summit 10 s, nb 40)
w = pd.read_csv(R / "second_full/weeks_q1.csv")
w = w[w.complete_hours >= 24]
fig, ax = plt.subplots(figsize=(13, 6))
cols = [BLUE if s == "train" else ORANGE for s in w.split]
ax.bar(np.arange(len(w)), w.S1_ratio, color=cols, width=0.75)
ax.axhline(1, color=INK, lw=2, ls="--")
ax.axhline(jl("summit/summit_summary.json")["S1_ratio_10s"], color=TEAL, lw=3)
ax.set_xticks(np.arange(len(w))[::4], [s[5:10] for s in w.start.iloc[::4]], fontsize=16)
ax.set_ylabel("within-minute swing ÷ minute change (p99)")
ax.grid(axis="x", visible=False)
save(fig, "c02_swings")

# 3 concentration: top-5 job share of ramp |dP|
def top5(p):
    c = pd.read_csv(R / p)
    c = c[(c.direction == "both") & (c.group == "all_ramps")].set_index("h")
    return [c.loc[h, "top5_wmean"] for h in (1, 5, 15)]
fig, ax = plt.subplots(figsize=(13, 6))
for i, (s, p) in enumerate([("MIT", "job_ramps/concentration_summary.csv"), ("PM100", "pm100/pm100_concentration_summary.csv"),
                            ("Summit", "summit_reuse/summit_concentration_summary.csv")]):
    v = top5(p)
    ax.bar(np.arange(3) + (i - 1) * 0.27, v, 0.27, color=SITE[s], label=s)
ax.axhline(0.6, color=INK, ls="--", lw=2)
ax.set_xticks(range(3), ["1-min ramps", "5-min ramps", "15-min ramps"]); ax.set_ylim(0, 1)
ax.set_ylabel("share of ramp carried by top-5 jobs"); ax.legend(ncol=3, loc="upper right"); ax.grid(axis="x", visible=False)
save(fig, "c03_concentration")

# 4 PM100 job-end warning: AUC val vs test (down-ramps)
p = pd.read_csv(R / "pm100_test/probe_val_test.csv")
p = p[p.target == "down"]
fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for a, sp, t in zip(ax, ["val", "test"], ["Validation month", "Test month (opened once)"]):
    q = p[p.split == sp].set_index("h")
    a.bar(np.arange(3) - 0.2, q.loc[[1, 5, 15], "auc_site"], 0.4, color=GREY, label="site data only")
    a.bar(np.arange(3) + 0.2, q.loc[[1, 5, 15], "auc_site+ends"], 0.4, color=ORANGE, label="+ predicted job ends")
    a.set_xticks(range(3), ["1 min", "5 min", "15 min"]); a.set_title(t); a.set_ylim(0.4, 1); a.grid(axis="x", visible=False)
ax[0].set_ylabel("down-ramp detection AUC"); ax[0].legend(fontsize=17, loc="lower left")
save(fig, "c04_pm100_auc")

# 5 job-end gain across sites (h15 down-ramps)
rows = [("PM100\nvalidation", jl("pm100_job_ends/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", ORANGE),
        ("PM100\nno scheduler\nfeatures", jl("pm100_job_ends_ablation/ablation_summary.json"), "L1_gain_summit_like", "L1_q05", ORANGE),
        ("MIT", jl("mit_job_ends/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", BLUE),
        ("Summit\ncut", jl("summit_job_ends/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", TEAL),
        ("Summit\nreuse", jl("summit_job_ends_reuse/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", TEAL)]
fig, ax = plt.subplots(figsize=(13, 6))
for i, (lab, g, e, q, c) in enumerate(rows):
    est, lo = g[e], g[q]
    ax.bar(i, est, 0.6, color=c, alpha=1 if "reuse" not in lab else 0.55)
    ax.plot([i, i], [lo, est], color=INK, lw=3)
    ax.plot(i, lo, marker="_", ms=26, mew=3, color=INK)
ax.axhline(0.03, color=INK, ls="--", lw=2); ax.axhline(0, color=SOFT, lw=1.5)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=17); ax.set_ylabel("AUC gain, 15-min down-ramps")
ax.grid(axis="x", visible=False)
save(fig, "c05_jobends_sites")

# 6 early detection MIT 1 s: skill vs best fall-back baseline over k x H
b = pd.read_csv(R / "early_baselines/baselines.csv")
fig, ax = plt.subplots(figsize=(13, 6))
for j, (H, c) in enumerate([(30, BLUE), (60, ORANGE), (300, TEAL)]):
    v = b[b.H_s == H].set_index("k_s").loc[[1, 5, 10]]
    xs = np.arange(3) + (j - 1) * 0.27
    ax.bar(xs, v.skill_model_vs_best, 0.27, color=c, label=f"next {H} s")
    for xx, lo, hi in zip(xs, v.q05, v.skill_model_vs_best):
        ax.plot([xx, xx], [lo, hi], color=INK, lw=2.5)
ax.axhline(0, color=SOFT, lw=1.5)
ax.set_xticks(range(3), ["1 s after onset", "5 s after onset", "10 s after onset"])
ax.set_ylabel("MAE skill vs best fair baseline"); ax.legend(ncol=3, loc="upper left"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 0.42)
save(fig, "c06_early_grid")

# 7 capture of ramps (MIT 1 s, k = 5 s)
c = pd.read_csv(R / "early_ramps/capture.csv")
c = c[c.k_s == 5].set_index("H_s").loc[[30, 60, 300]]
fig, ax = plt.subplots(figsize=(13, 6))
xs = np.arange(3)
ax.bar(xs - 0.2, c.recall, 0.4, color=ORANGE, label="ramps caught")
ax.bar(xs + 0.2, c.precision, 0.4, color=BLUE, label="alarms that were real ramps")
ax.set_xticks(xs, ["30-s ramps", "1-min ramps", "5-min ramps"]); ax.set_ylim(0, 1)
ax.set_ylabel("share"); ax.legend(loc="upper left"); ax.grid(axis="x", visible=False)
save(fig, "c07_capture")

# 8 early detection across sites
E = [("MIT 1 s", jl("early_baselines/early_baselines_summary.json"), "F1_skill_vs_best", "F1_q05", "F2_auc_model", BLUE),
     ("MIT 10 s", jl("early_mit10/mit10_early_summary.json"), "F1_skill_vs_best_baseline", "F1_q05", "E2_auc_continue", BLUE),
     ("Summit 10 s", jl("summit_early/summit_early_summary.json"), "F1_skill_vs_best_baseline", "F1_q05", "E2_auc_continue", TEAL)]
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for i, (lab, g, e, q, a2, col) in enumerate(E):
    ax[0].bar(i, g[e], 0.6, color=col); ax[0].plot([i, i], [g[q], g[e]], color=INK, lw=3)
    ax[1].bar(i, g[a2], 0.6, color=col)
ax[0].axhline(0.05, color=INK, ls="--", lw=2); ax[1].axhline(0.5, color=SOFT, ls="--", lw=2)
ax[0].set_title("Skill vs best fair baseline"); ax[1].set_title("Does the ramp continue? AUC")
ax[1].set_ylim(0.4, 0.9)
for a in ax:
    a.set_xticks(range(3), [r[0] for r in E], fontsize=17); a.grid(axis="x", visible=False)
save(fig, "c08_early_sites")

# 9 Summit: sub-site scale (nb 46) and job mix (nb 48)
s = pd.read_csv(R / "summit_subsites/by_size.csv")
j = pd.read_csv(R / "summit_job_mix/job_mix.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
ax[0].plot(s.buckets * 72, s.F1_median, marker="o", ms=12, lw=3, color=TEAL)
ax[0].set_xscale("log"); ax[0].set_title("Node groups of any size"); ax[0].set_xlabel("nodes in the group")
ax[0].axhline(jl("early_mit10/mit10_early_summary.json")["F1_skill_vs_best_baseline"], color=BLUE, ls="--", lw=2)
cl, rd = j[j.kind == "class"], j[j.kind == "random"]
ax[1].scatter(rd.nodes_mean, rd.F1, marker="x", s=160, lw=3, color=GREY, label="random job sets")
ax[1].scatter(cl.nodes_mean, cl.F1, marker="o", s=200, color=TEAL, label="job-size classes")
ax[1].axhline(0.10, color=INK, ls="--", lw=2); ax[1].set_xlabel("mean nodes in the series"); ax[1].set_xlim(200, 2000)
ax[1].set_title("Split by job size"); ax[1].legend(fontsize=17, loc="upper right")
ax[0].set_ylabel("early-detection skill F1")
save(fig, "c09_summit_why")

# 10 cross-site rule
u = pd.read_csv(ROOT / "project-archive/07-site-rule/joint_units_reuse.csv")
fig, ax = plt.subplots(figsize=(13, 6))
for site, col in SITE.items():
    d = u[u.site == site]
    ax.scatter(d.X1_top5_down, d.gain, s=260, color=col, label=site, edgecolor=INK, lw=1)
ax.axhline(0, color=SOFT, lw=1.5)
ax.set_xlabel("down-ramp concentration (top-5 job share), per site-month")
ax.set_ylabel("job-end AUC gain"); ax.legend(loc="upper right")
save(fig, "c10_site_rule")

# 11 Summit midnight cut: calibration of the end rule + bounds
cal = pd.read_csv(R / "summit_carried_tables/calibration.csv")
cal = cal[cal.k_steps == 6]
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
ax[0].bar(range(len(cal)), cal.C0b_visible_end, 0.6, color=TEAL)
ax[0].axhline(0.9, color=INK, ls="--", lw=2); ax[0].set_ylim(0, 1)
ax[0].set_xticks(range(len(cal)), [f"+{int(d)} W" for d in cal.delta_W]); ax[0].set_title("Job ends visible in power")
ax[0].set_xlabel("threshold above idle"); ax[0].grid(axis="x", visible=False)
B = [("Telemetry\n(T10)", 0.0272, 0.0360), ("Job ends\n(T11)", 0.0103, 0.0406)]
for i, (lab, a_, b_) in enumerate(B):
    ax[1].plot([i, i], [a_, b_], color=TEAL, lw=6, solid_capstyle="round")
    ax[1].scatter([i], [a_], s=220, color=GREY, zorder=3, label="cut at midnight" if i == 0 else None)
    ax[1].scatter([i], [b_], s=220, color=TEAL, zorder=3, label="carried until reuse" if i == 0 else None)
ax[1].axhline(0.03, color=INK, ls="--", lw=2); ax[1].set_xlim(-0.6, 1.6)
ax[1].set_xticks(range(2), [b[0] for b in B]); ax[1].set_title("Gain lies between two bounds")
ax[1].legend(fontsize=16, loc="lower left"); ax[1].grid(axis="x", visible=False)
save(fig, "c11_midnight")

# 12 gate table: Holm-adjusted p per test
g = json.loads((R / "gate_table/gate_table.json").read_text())["family"]
fig, ax = plt.subplots(figsize=(13, 6.6))
ids = [r["id"] for r in g]
ph = np.array([max(r["p_holm"], 1e-9) for r in g])
colr = [ORANGE if r["survives_holm"] else (TEAL if r["decision"] == "not decidable" else (BLUE if r["decision"] == "pass" else GREY)) for r in g]
ax.bar(range(len(g)), -np.log10(ph), color=colr, width=0.7)
ax.axhline(-np.log10(0.05), color=INK, ls="--", lw=2)
ax.set_xticks(range(len(g)), ids, fontsize=15, rotation=0)
ax.set_ylabel("−log10 (Holm-adjusted p)"); ax.grid(axis="x", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label="pass, survives Holm"), Patch(color=BLUE, label="pass, not after Holm"),
                   Patch(color=TEAL, label="not decidable (Summit bounds)"), Patch(color=GREY, label="fail")],
          fontsize=16, loc="upper right")
save(fig, "c12_gates")

# 13 competitor reproduction: data check (ours, Mar–Aug 28) vs paper (Feb–Oct)
rp = json.loads((R / "competitor_repro/repro_summary.json").read_text())["data"]
lab = ["mean power\n(kW)", "max power\n(kW)", "largest 5-min\nchange (kW)"]
ours = [rp["power_kw_mean"], rp["power_kw_max"], rp["max_5min_ramp_kw"]]
theirs = [31.2, 66.1, 28.3]
fig, ax = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [3, 1.2]})
ax[0].bar(np.arange(3) - 0.2, theirs, 0.4, color=GREY, label="their paper (Feb–Oct)")
ax[0].bar(np.arange(3) + 0.2, ours, 0.4, color=BLUE, label="our rebuild (Mar–Aug)")
ax[0].set_xticks(range(3), lab, fontsize=17); ax[0].legend(fontsize=16, loc="upper left"); ax[0].grid(axis="x", visible=False)
ax[1].bar([0, 1], [0.31, rp["r2_dpower_on_dalloc_5min"]], 0.6, color=[GREY, BLUE])
ax[1].set_xticks([0, 1], ["paper", "ours"]); ax[1].set_ylim(0, 0.5); ax[1].set_title("“31 %” claim")
ax[1].grid(axis="x", visible=False)
save(fig, "c13_repro_data")
print("charts:", sorted(p.name for p in OUT.glob("*.png")))

# 14 competitor reproduction: their models on our data (August test), relative to persistence
t = pd.read_csv(R / "competitor_repro/repro_table.csv")
TK = [("mit-5min-1h", "5 min ahead\n(to 1 h)"), ("mit-15min-4h", "15 min ahead\n(to 4 h)"), ("mit-1h-24h", "1 h ahead\n(to 24 h)")]
MD = [("persistence", "Persistence", GREY), ("qlgbm_rel", "LightGBM", BLUE), ("qtcn", "TCN (neural net)", ORANGE)]
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for k, (col, ttl) in enumerate([("mae_kw", "Point error, MAE (lower is better)"), ("crps_kw", "Interval error, CRPS (lower is better)")]):
    for i, (mk, ml, c) in enumerate(MD):
        v = [t[(t.task == tk) & (t.model == mk)][col].item() / t[(t.task == tk) & (t.model == "persistence")][col].item() for tk, _ in TK]
        ax[k].bar(np.arange(3) + (i - 1) * 0.27, v, 0.27, color=c, label=ml)
    ax[k].axhline(1, color=INK, ls="--", lw=2); ax[k].set_ylim(0.8, 1.15)
    ax[k].set_xticks(range(3), [x[1] for x in TK], fontsize=16); ax[k].set_title(ttl); ax[k].grid(axis="x", visible=False)
ax[0].set_ylabel("relative to persistence (1 = equal)")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=17, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "c14_repro_results.png", dpi=120); plt.close(fig)

# 16 schematic: early warning (synthetic numbers, illustration only)
rng = np.random.default_rng(3)
ts = np.arange(0, 300)
pw = 30 + 8 / (1 + np.exp(-(ts - 130) / 9)) + rng.normal(0, 0.35, ts.size)
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(ts[:110], pw[:110], color=INK, lw=2.5)
ax.plot(ts[110:], pw[110:], color=GREY, lw=2.5, ls=":")
ax.axvline(110, color=ORANGE, lw=3)
ax.annotate("alarm 5 s after the ramp starts", xy=(108, 39.5), xytext=(95, 39.5), fontsize=19, color=ORANGE, va="center",
            ha="right", arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.5))
ax.fill_between(ts[110:200], 30.5, 38.5, color=BLUE, alpha=0.12)
ax.text(205, 32.3, "not seen yet:\nthe model predicts this part", fontsize=19, color=BLUE)
ax.set_xlabel("time (s)"); ax.set_ylabel("total power (kW)"); ax.set_ylim(27, 41)
ax.set_title("Synthetic example, for illustration only", fontsize=17, color=SOFT)
save(fig, "c16_early_idea")

# 17 the three sites by size
fig, ax = plt.subplots(figsize=(13, 5.2))
SZ = [("MIT", 31, "MIT\n448 GPUs"), ("PM100", 350, "PM100\n980 nodes"), ("Summit", 5000, "Summit\n4,626 nodes")]
for i, (k, kw, lab) in enumerate(SZ):
    ax.barh(i, kw, 0.6, color=SITE[k]); ax.text(kw * 1.15, i, f"{kw:,} kW", va="center", fontsize=20, color=INK)
ax.set_xscale("log"); ax.set_xlim(10, 40000); ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"]); ax.minorticks_off()
ax.set_yticks(range(3), [s[2] for s in SZ]); ax.invert_yaxis()
ax.set_xlabel("typical power (kW, log scale)"); ax.grid(axis="y", visible=False)
save(fig, "c17_sites")

# 18 the 20 tests at a glance
cnt = [sum(r["decision"] == "pass" and r["survives_holm"] for r in g), sum(r["decision"] == "pass" and not r["survives_holm"] for r in g),
       sum(r["decision"] == "not decidable" for r in g), sum(r["decision"] == "fail" for r in g)]
labs = ["pass, survives correction", "pass, weaker", "not decidable", "fail"]
fig, ax = plt.subplots(figsize=(13, 3.6))
left = 0
for i, (n, l, c) in enumerate(zip(cnt, labs, [ORANGE, BLUE, TEAL, GREY])):
    ax.barh(0, n, color=c, edgecolor=BG, lw=3, left=left)
    ax.text(left + n / 2, 0, f"{n}", ha="center", va="center", fontsize=34, color="white", weight="bold")
    ax.text(left + n / 2, -0.52 if i == 2 else 0.52, l, ha="center", va="top" if i == 2 else "bottom", fontsize=18, color=INK)
    left += n
ax.set_xlim(0, 20); ax.set_ylim(-1.0, 1.0); ax.axis("off")
save(fig, "c18_tests_glance")
print("charts:", sorted(p.name for p in OUT.glob("*.png")))
