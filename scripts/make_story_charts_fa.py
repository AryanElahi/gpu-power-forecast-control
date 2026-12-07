"""Simple Persian story charts for the progress deck: one message per chart, numbers written on the bars.

    python scripts/make_story_charts_fa.py <out_dir>

Output is SVG with text kept as text (render with a browser engine so Persian is shaped).
"""
import json
import re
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
BLUE, ORANGE, TEAL, GREY, LGREY, RED = "#2F5FD0", "#D9762B", "#1F7A6E", "#9AA0A6", "#C9CCD1", "#B23A3A"
font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/Farisi.ttf")
plt.rcParams.update({"font.family": ["Farisi", "Helvetica Neue"], "svg.fonttype": "none", "font.size": 24, "axes.edgecolor": SOFT,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": False, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "legend.frameon": False})
PD = str.maketrans("0123456789.-", "۰۱۲۳۴۵۶۷۸۹٫−")


def fa(t):
    return "\n".join("‫" + ln + "‬" for ln in t.split("\n"))


def pn(x, f="{:.2f}"):
    """Number in Persian digits."""
    return f.format(x).translate(PD)


def save(fig, name, left=None):
    fig.tight_layout()
    if left is not None:
        fig.subplots_adjust(left=left)
    plt.rcParams["svg.hashsalt"] = name
    p = OUT / f"{name}.svg"
    fig.savefig(p)
    plt.close(fig)
    t = p.read_text()
    t = re.sub(r"font-family:[^;\"]*", "font-family:Vazirmatn,'SF Arabic','Geeza Pro',Tahoma,sans-serif", t)
    t = re.sub(r"<metadata>.*?</metadata>\s*", "", t, flags=re.S)
    t = re.sub(r'<svg ([^>]*?)width="[^"]*" height="[^"]*"', r'<svg \1', t, count=1)
    t = re.sub(r"<\?xml[^>]*>\s*<!DOCTYPE[^>]*>\s*", "", t)
    p.write_text(t)


def jl(p):
    d = json.loads((R / p).read_text())
    return d.get("gate", d)


def hbars(name, rows, xmax, fmt, ref=None, ref_label=None, size=(13, 6), xlabel=None, label_size=24, left=None):
    """rows: (label, value, colour, value_text or None). Top row first."""
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, c, txt) in zip(y, rows):
        ax.barh(yy, v, 0.62, color=c)
        t = txt if txt is not None else fmt(v)
        ax.text(max(v, 0) + xmax * 0.015, yy, t, va="center", ha="left", fontsize=26, color=INK, weight="bold")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=label_size)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(min(0, min(r[1] for r in rows) * 1.3), xmax)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color=SOFT, lw=1.5)
    if ref is not None:
        ax.axvline(ref, color=INK, ls="--", lw=2.5)
        if ref_label:
            ax.text(ref, len(rows) - 0.45, ref_label, ha="center", va="bottom", fontsize=20, color=INK)
        ax.set_ylim(-0.6, len(rows) - 0.05)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=20, color=SOFT)
    save(fig, name, left)


# ---------------------------------------------------------------- act 1: before the meeting
b = pd.read_csv(R / "week6/benchmark_test_all.csv")
b1 = b[b.h == 1].set_index("model").skill_MAE * 100
hbars("s01_models", [
    (fa("مدل ما (LightGBM + زمان‌بند)"), b1["lightgbm_cov"], ORANGE, None),
    ("LightGBM", b1["lightgbm"], GREY, None),
    (fa("مدل پایهٔ بزرگ TimesFM"), b1["timesfm_2p5_200m"], GREY, None),
    (fa("GRU (از مقاله‌ها)"), b1["gru"], GREY, None),
    (fa("LSTM (از مقاله‌ها)"), b1["lstm"], GREY, None),
    (fa("بهترین مدل کوانتومی"), b1["hqnn_noent_noreup_q4_l2"], BLUE, None),
    (fa("DLinear (از مقاله‌ها)"), b1["dlinear"], GREY, None),
], 14, lambda v: pn(v, "{:.1f}") + "٪", left=0.33)

# quantum vs its matched classical control (1 and 5 min)
fig, ax = plt.subplots(figsize=(13, 6))
qs = [b[(b.h == h) & (b.model == "hqnn_noent_noreup_q4_l2")].skill_MAE.item() * 100 for h in (1, 5)]
cs = [b[(b.h == h) & (b.model == "ctrl_bottleneck_q4_l2")].skill_MAE.item() * 100 for h in (1, 5)]
x = np.arange(2)
ax.bar(x + 0.2, qs, 0.38, color=BLUE, label=fa("مدل کوانتومی (۴ کیوبیت)"))
ax.bar(x - 0.2, cs, 0.38, color=GREY, label=fa("همان مدل، کلاسیک"))
for xx, v in list(zip(x + 0.2, qs)) + list(zip(x - 0.2, cs)):
    ax.text(xx, v + 0.1, pn(v, "{:.1f}") + "٪", ha="center", fontsize=26, weight="bold", color=INK)
ax.set_xticks(x, [fa("۱ دقیقه جلوتر"), fa("۵ دقیقه جلوتر")]); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_ylim(0, 4.5); ax.legend(loc="upper left", fontsize=22, ncol=2)
save(fig, "s02_quantum")

# error on ramp minutes vs calm minutes (test month, 1 min ahead)
rb = pd.read_csv(R / "week4/ramp_breakdown_test.csv")
rb = rb[rb.h == 1].set_index("model")
fig, ax = plt.subplots(figsize=(13, 6))
vals = [rb.loc["lightgbm_cov", "MAE_normal"], rb.loc["lightgbm_cov", "MAE_ramp"]]
ax.bar([0, 1], vals, 0.55, color=[GREY, ORANGE])
for xx, v in zip([0, 1], vals):
    ax.text(xx, v + 0.03, fa(pn(v) + " کیلووات"), ha="center", fontsize=26, weight="bold", color=INK)
ax.text(0.5, 0.55, fa(f"{pn(vals[1] / vals[0], '{:.1f}')} برابر"), ha="center", fontsize=34, weight="bold", color=ORANGE)
ax.set_xticks([0, 1], [fa("دقیقه‌های آرام\n(۹۶٪ زمان)"), fa("دقیقه‌های رمپ\n(۴٪ زمان)")])
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0, 1.25)
save(fig, "s03_ramp_error")

# ramp atlas: where does the power of a 1-minute up-ramp come from
A = {(k["h"], k["direction"]): k for k in json.loads((R / "ramp_atlas/atlas_summary.json").read_text())["key_shares"] if k["group"] == "ramp_p99"}
rows = []
for h, lab in [(1, "۱ دقیقه‌ای"), (5, "۵ دقیقه‌ای"), (15, "۱۵ دقیقه‌ای")]:
    rows.append((h, lab, A[(h, "up")]["cont_old"], A[(h, "up")]["bucket_knowable_at_t"]))
fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(3)
ax.bar(x + 0.2, [r[2] * 100 for r in rows], 0.38, color=ORANGE, label=fa("از jobهای در حال اجرا"))
ax.bar(x - 0.2, [r[3] * 100 for r in rows], 0.38, color=GREY, label=fa("از قبل معلوم (زمان‌بند)"))
for r, xx in zip(rows, x):
    ax.text(xx + 0.2, r[2] * 100 + 2, pn(r[2] * 100, "{:.0f}") + "٪", ha="center", fontsize=26, weight="bold")
    ax.text(xx - 0.2, r[3] * 100 + 2, pn(r[3] * 100, "{:.0f}") + "٪", ha="center", fontsize=26, weight="bold")
ax.set_xticks(x, [fa("رمپ " + r[1]) for r in rows]); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_ylim(0, 128); ax.set_xlim(-1.1, 2.5); ax.legend(loc="upper left", ncol=1, fontsize=22)
save(fig, "s04_atlas")

# ---------------------------------------------------------------- act 2: after the meeting
def top5(p):
    c = pd.read_csv(R / p)
    c = c[(c.direction == "both") & (c.group == "all_ramps")].set_index("h")
    return [c.loc[h, "top5_wmean"] for h in (1, 5, 15)]
SITES = [("MIT", "job_ramps/concentration_summary.csv", BLUE), ("PM100", "pm100/pm100_concentration_summary.csv", ORANGE),
         ("Summit", "summit_reuse/summit_concentration_summary.csv", TEAL)]
fig, ax = plt.subplots(figsize=(13, 6))
for i, (s, p, c) in enumerate(SITES):
    v = top5(p)
    for j, vv in enumerate(v):
        xx = i * 1.1 + (j - 1) * 0.3
        ax.bar(xx, vv * 100, 0.27, color=c, alpha=[1, 0.7, 0.45][j])
        ax.text(xx, vv * 100 + 2, pn(vv * 100, "{:.0f}") + "٪", ha="center", fontsize=20, weight="bold")
        ax.text(xx, -6, ["۱", "۵", "۱۵"][j], ha="center", fontsize=18, color=SOFT)
ax.axhline(60, color=INK, ls="--", lw=2.5)
ax.text(2.6, 62, fa("«چند job»"), ha="right", va="bottom", fontsize=20)
ax.set_xticks([0, 1.1, 2.2], ["MIT", "PM100", "Summit"]); ax.tick_params(axis="x", pad=34, length=0)
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(-9, 90)
ax.text(-0.45, -6, fa("دقیقه:"), ha="right", fontsize=18, color=SOFT)
save(fig, "s05_concentration")

# PM100 test month: down-ramp warning with / without job ends
pr = pd.read_csv(R / "pm100_test/probe_val_test.csv")
pr = pr[(pr.target == "down") & (pr.split == "test")].set_index("h")
fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(3)
ax.bar(x - 0.2, pr.loc[[1, 5, 15], "auc_site"], 0.38, color=GREY, label=fa("فقط توان سایت"))
ax.bar(x + 0.2, pr.loc[[1, 5, 15], "auc_site+ends"], 0.38, color=ORANGE, label=fa("+ پایان jobها"))
for xx, a_, b_ in zip(x, pr.loc[[1, 5, 15], "auc_site"], pr.loc[[1, 5, 15], "auc_site+ends"]):
    ax.text(xx - 0.2, a_ + 0.01, pn(a_), ha="center", fontsize=24, weight="bold")
    ax.text(xx + 0.2, b_ + 0.01, pn(b_), ha="center", fontsize=24, weight="bold", color=ORANGE)
ax.axhline(0.5, color=SOFT, ls=":", lw=2); ax.text(2.6, 0.505, fa("شانسی"), ha="right", fontsize=18, color=SOFT)
ax.set_xticks(x, [fa("افت ۱ دقیقه بعد"), fa("افت ۵ دقیقه بعد"), fa("افت ۱۵ دقیقه بعد")])
ax.set_ylim(0.45, 1.13); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.legend(loc="upper left", ncol=2, fontsize=22)
save(fig, "s06_pm100_test")

# job-end gain by site (h15 down-ramps, AUC points)
g_p = jl("pm100_job_ends/job_ends_summary.json")["P1_auc_gain_down"]
g_m = jl("mit_job_ends/job_ends_summary.json")["P1_auc_gain_down"]
g_s0 = jl("summit_job_ends/job_ends_summary.json")["P1_auc_gain_down"]
g_s1 = jl("summit_job_ends_reuse/job_ends_summary.json")["P1_auc_gain_down"]
fig, ax = plt.subplots(figsize=(13, 5.6))
ax.barh(2, g_p * 100, 0.6, color=ORANGE); ax.text(g_p * 100 + 0.15, 2, fa("+" + pn(g_p * 100, "{:.1f}") + "  قبول"), va="center", fontsize=26, weight="bold")
ax.barh(1, g_m * 100, 0.6, color=BLUE); ax.text(0.15, 1, fa(pn(g_m * 100, "{:.1f}") + "  رد"), va="center", fontsize=26, weight="bold")
ax.barh(0, (g_s1 - g_s0) * 100, 0.6, left=g_s0 * 100, color=TEAL, alpha=0.55)
ax.text(g_s1 * 100 + 0.15, 0, fa(pn(g_s0 * 100, "{:.1f}") + " تا " + pn(g_s1 * 100, "{:.1f}") + "  نامعلوم"), va="center", fontsize=26, weight="bold")
ax.axvline(3, color=INK, ls="--", lw=2.5); ax.text(3, -0.62, fa("حد قبولی"), ha="center", va="top", fontsize=19)
ax.axvline(0, color=SOFT, lw=1.5)
ax.set_yticks([2, 1, 0], ["PM100", "MIT", "Summit"]); ax.tick_params(axis="y", length=0)
ax.set_xlim(-2.5, 10.5); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.set_ylim(-0.95, 2.5)
save(fig, "s07_jobends")

# site rule: monthly concentration vs job-end gain
u = pd.read_csv(ROOT / "project-archive/07-site-rule/joint_units_reuse.csv")
fig, ax = plt.subplots(figsize=(13, 6))
for site, col in [("MIT", BLUE), ("PM100", ORANGE), ("Summit", TEAL)]:
    d = u[u.site == site]
    ax.scatter(d.X1_top5_down * 100, d.gain * 100, s=320, color=col, label=site, edgecolor=INK, lw=1)
ax.axhline(0, color=SOFT, lw=1.5)
ax.set_xlabel(fa("سهم ۵ job بزرگ از افت‌ها در آن ماه (٪)"), fontsize=21)
ax.set_ylabel(fa("کمک پایان jobها (امتیاز AUC)"), fontsize=21); ax.legend(loc="upper right", fontsize=21)
ax.spines["left"].set_visible(True)
save(fig, "s08_siterule")

# fast swings inside the minute
s_mit = jl("second_full/second_full_summary.json")["S1_ratio_pooled"]
s_sum = jl("summit/summit_summary.json")["S1_ratio_10s"]
hbars("s09_swings", [("MIT  " + fa("(۱ ثانیه)"), s_mit, BLUE, fa(pn(s_mit, "{:.1f}") + " برابر")),
                     ("Summit  " + fa("(۱۰ ثانیه)"), s_sum, TEAL, fa(pn(s_sum, "{:.1f}") + " برابر"))],
      5.6, None, ref=1, ref_label=fa("بدون نوسان پنهان"), size=(13, 4.6), label_size=26, left=0.27)

# early warning skill by site
E = [("MIT  " + fa("(۱ ثانیه)"), jl("early_baselines/early_baselines_summary.json")["F1_skill_vs_best"], BLUE, "قبول"),
     ("MIT  " + fa("(۱۰ ثانیه)"), jl("early_mit10/mit10_early_summary.json")["F1_skill_vs_best_baseline"], BLUE, "قبول"),
     ("Summit  " + fa("(۱۰ ثانیه)"), jl("summit_early/summit_early_summary.json")["F1_skill_vs_best_baseline"], TEAL, "رد")]
hbars("s10_early_sites", [(l, v * 100, c, fa(pn(v * 100, "{:.0f}") + "٪   " + s)) for l, v, c, s in E], 50, None, size=(13, 5), label_size=26, left=0.27)

# capture of ramps (MIT 1 s, warning 5 s after start)
c = pd.read_csv(R / "early_ramps/capture.csv")
c = c[c.k_s == 5].set_index("H_s")
hbars("s11_capture", [(fa("رمپ‌های ۵ دقیقه‌ای"), c.loc[300, "recall"] * 100, ORANGE, None),
                      (fa("رمپ‌های ۱ دقیقه‌ای"), c.loc[60, "recall"] * 100, LGREY, None),
                      (fa("رمپ‌های ۳۰ ثانیه‌ای"), c.loc[30, "recall"] * 100, LGREY, None)],
      110, lambda v: pn(v, "{:.0f}") + "٪", size=(13, 5), label_size=26, left=0.25)

# Summit midnight cut
hbars("s12_midnight", [(fa("قبل از اصلاح"), 8061, RED, pn(8061, "{:,}").replace(",", "٬")),
                       (fa("بعد از اصلاح"), 494, TEAL, pn(494, "{:d}"))], 10000, None, size=(13, 4), label_size=26, left=0.2)

# the 20 tests
g = json.loads((R / "gate_table/gate_table.json").read_text())["family"]
cnt = [sum(r["decision"] == "pass" and r["survives_holm"] for r in g), sum(r["decision"] == "pass" and not r["survives_holm"] for r in g),
       sum(r["decision"] == "not decidable" for r in g), sum(r["decision"] == "fail" for r in g)]
labs = [fa("قبول و محکم"), fa("قبول، ضعیف"), fa("نامعلوم"), fa("رد")]
fig, ax = plt.subplots(figsize=(13, 3.2))
left = 0
for i, (n, l, col) in enumerate(zip(cnt, labs, [ORANGE, BLUE, TEAL, GREY])):
    ax.barh(0, n, color=col, edgecolor=BG, lw=4, left=left)
    ax.text(left + n / 2, 0, pn(n, "{:d}"), ha="center", va="center", fontsize=40, color="white", weight="bold")
    ax.text(left + n / 2, 0.5 if i != 2 else -0.5, l, ha="center", va="bottom" if i != 2 else "top", fontsize=22, color=INK)
    left += n
ax.set_xlim(0, 20); ax.set_ylim(-1.0, 1.0); ax.axis("off")
save(fig, "s13_tests")

# ---------------------------------------------------------------- act 3: competitors
t = pd.read_csv(R / "competitor_repro/repro_table.csv")
TK = [("mit-5min-1h", fa("گام ۵ دقیقه")), ("mit-15min-4h", fa("گام ۱۵ دقیقه")), ("mit-1h-24h", fa("گام ۱ ساعت"))]
def ratio(tk, m, col):
    return t[(t.task == tk) & (t.model == m)][col].item() / t[(t.task == tk) & (t.model == "persistence")][col].item()
fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(3)
mae = [(ratio(k, "qtcn", "mae_kw") - 1) * 100 for k, _ in TK]
crps = [(ratio(k, "qtcn", "crps_kw") - 1) * 100 for k, _ in TK]
ax.bar(x - 0.2, mae, 0.38, color=RED, label=fa("عدد دقیق (MAE)"))
ax.bar(x + 0.2, crps, 0.38, color=TEAL, label=fa("بازهٔ مطمئن (CRPS)"))
for xx, v in list(zip(x - 0.2, mae)) + list(zip(x + 0.2, crps)):
    ax.text(xx, v + (0.6 if v > 0 else -0.6), ("+" if v > 0 else "") + pn(v, "{:.0f}") + "٪", ha="center", va="bottom" if v > 0 else "top", fontsize=24, weight="bold")
ax.axhline(0, color=INK, lw=2)
ax.text(2.62, 7.5, fa("بدتر از روش ساده ↑"), ha="right", fontsize=20, color=RED)
ax.text(2.62, -21, fa("بهتر از روش ساده ↓"), ha="right", fontsize=19, color=TEAL)
ax.set_xticks(x, [k[1] for k in TK]); ax.tick_params(axis="x", length=0, pad=12); ax.set_xlim(-1.3, 2.7)
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False); ax.set_ylim(-23, 11)
ax.legend(loc="lower left", ncol=1, fontsize=21)
save(fig, "s14_competitor_tcn")

# reproduction check: their numbers vs our rebuild
rp = json.loads((R / "competitor_repro/repro_summary.json").read_text())["data"]
TK19 = [("mit-5min-1h", 0.738, fa("گام ۵ دقیقه")), ("mit-15min-4h", 1.286, fa("گام ۱۵ دقیقه")), ("mit-1h-24h", 2.801, fa("گام ۱ ساعت"))]
ours = [t[(t.task == k) & (t.model == "persistence")]["mae_kw"].item() for k, _, _ in TK19]
fig, ax = plt.subplots(figsize=(13, 6))
ax.bar(x - 0.2, [v for _, v, _ in TK19], 0.38, color=GREY, label=fa("مقالهٔ آن‌ها"))
ax.bar(x + 0.2, ours, 0.38, color=BLUE, label=fa("بازسازی ما"))
for i, (o, (_, th, _)) in enumerate(zip(ours, TK19)):
    ax.text(i - 0.2, th + 0.05, pn(th), ha="center", fontsize=22)
    ax.text(i + 0.2, o + 0.05, pn(o), ha="center", fontsize=22, weight="bold", color=BLUE)
ax.set_xticks(x, [k[2] for k in TK19]); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_ylim(0, 4.2); ax.legend(loc="upper left", fontsize=22)
ax.set_title(fa("خطای روش ساده (کیلووات)"), loc="right", fontsize=22, color=SOFT)
save(fig, "s15_repro_level")

# skill over persistence, everyone on one axis (each on its own task)
P = [(fa("ما، MIT، ۱ دقیقه جلوتر (قبل از جلسه)"), b1["lightgbm_cov"], ORANGE),
     (fa("ما، MIT، ۵ دقیقه جلوتر"), b[(b.h == 5) & (b.model == "lightgbm_cov")].skill_MAE.item() * 100, ORANGE),
     (fa("رقیب: TCN، گام ۵ دقیقه"), (1 - ratio("mit-5min-1h", "qtcn", "mae_kw")) * 100, GREY),
     (fa("رقیب: LightGBM، گام ۵ دقیقه"), (1 - ratio("mit-5min-1h", "qlgbm_rel", "mae_kw")) * 100, GREY)]
hbars("s16_skill_all", [(l, v, c, ("+" if v > 0 else "") + pn(v, "{:.1f}") + "٪") for l, v, c in P], 17, None, label_size=22, left=0.4)

print(sorted(p.name for p in OUT.glob("*.svg")))

# ---------------------------------------------------------------- one chart: real power, our forecast, competitor forecast (August 2021)
# Their test month (Aug 1-28) is our validation month, so both models forecast the same days without touching a closed test set.
# Their series = metered GPU power + 40 W per unmetered GPU; ours = metered power only, so each model is drawn next to its own truth.
PR = R / "competitor_repro"
zo = np.load(PR / "preds_origin/preds_mit-5min-1h_persistence_s0.npz")
blk = pd.to_datetime(zo["origin"], unit="s", utc=True) + pd.Timedelta("5min")      # block [T+5, T+10) forecast at T+5
zt = np.load(PR / "preds/preds_mit-5min-1h_qtcn_s0.npz")
md = int(np.searchsorted(zt["taus"], 0.5))
their_y = pd.Series(zo["y"][:, 0], index=blk)
their_f = pd.Series(zt["q"][:, 0, md], index=blk)
d = pd.read_parquet(R / "classical/val_predictions.parquet", filters=[("model", "==", "lightgbm_cov"), ("h", "==", 5)])
# minute_epoch = forecast ORIGIN on the New York wall clock (not UTC, not the target): convert, then add h = 5 min
sys.path.insert(0, str(ROOT / "scripts"))
from competitor_repro import local_to_utc_epoch  # noqa: E402
d["t"] = pd.to_datetime(local_to_utc_epoch(d.minute_epoch.to_numpy(), "America/New_York") + 5 * 60, unit="s", utc=True)
d = d.set_index("t").sort_index()
our_y, our_f = d.y.resample("5min").mean(), d.yhat.resample("5min").mean()
J = pd.concat([their_y.rename("ty"), their_f.rename("tf"), our_y.rename("oy"), our_f.rename("of")], axis=1, sort=True).dropna()
full = J.oy.asfreq("5min")
jump = full.diff().abs()
ok = full.notna().rolling(73, center=True).sum() >= 72          # a 6-hour window with no gaps
c0 = jump[ok].idxmax()
W = J.loc[c0 - pd.Timedelta("3h"): c0 + pd.Timedelta("3h")]
fig, ax = plt.subplots(2, 1, figsize=(13, 7.4), sharex=True, sharey=True)
for a, yk, fk, col, ttl in [(ax[0], "oy", "of", ORANGE, fa("ما: دادهٔ واقعی با تعریف ما + پیش‌بینی ما")),
                            (ax[1], "ty", "tf", BLUE, fa("رقیب: دادهٔ واقعی با تعریف آن‌ها + پیش‌بینی TCN آن‌ها"))]:
    a.plot(W.index, W[yk], color=INK, lw=3.5, label=fa("دادهٔ واقعی"))
    a.plot(W.index, W[fk], color=col, lw=2.8, ls="--", label=fa("پیش‌بینی ۵ دقیقه جلوتر"))
    a.set_title(ttl, loc="right", fontsize=20, color=col)
    a.spines["left"].set_visible(True); a.grid(axis="y", color=GRID); a.tick_params(labelsize=18)
ax[1].set_ylim(18, 50); ax[1].set_yticks([20, 30, 40, 50])
ax[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
fig.supylabel(fa("توان (کیلووات)"), fontsize=20)
ax[1].set_xlabel(fa(f"خط پر مشکی = دادهٔ واقعی · خط‌چین = پیش‌بینی ۵ دقیقه جلوتر · {pn(c0.day, '{:d}')} آگوست ۲۰۲۱، ساعت UTC، میانگین ۵ دقیقه"), fontsize=17, color=SOFT)
plt.rcParams["svg.hashsalt"] = "s17"
save(fig, "s17_real_vs_models")
mae = lambda a, b: float(np.mean(np.abs(a - b)))
print("window", W.index[0], W.index[-1], "MAE ours", mae(W.oy, W.of), "theirs", mae(W.ty, W.tf), "range ours", W.oy.max() - W.oy.min(), "theirs", W.ty.max() - W.ty.min(),
      "| whole August (n=%d): ours" % len(J), mae(J.oy, J.of), "ours-persist", mae(J.oy, J.oy.shift(1)), "theirs", mae(J.ty, J.tf), "their-persist", mae(J.ty, J.ty.shift(1)))
