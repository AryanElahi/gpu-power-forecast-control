"""Persian versions of the progress-deck charts (SVG, text kept as text so the browser shapes Persian).

    python scripts/make_progress_charts_fa.py <out_dir>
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
font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/Farisi.ttf")
plt.rcParams.update({"font.family": ["Farisi", "Helvetica Neue"], "svg.fonttype": "none", "font.size": 20, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "legend.frameon": False,
                     "axes.titlesize": 22, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left"})


import re


def fa(t):
    """Wrap each line in a right-to-left isolate so mixed Persian / Latin text reads correctly."""
    return "\n".join("\u202b" + ln + "\u202c" for ln in t.split("\n"))


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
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


# 1 point forecasts vs persistence (PM100, nb 34)
m = pd.read_csv(R / "pm100_two_stage/two_stage_mae.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
mods = [("persistence", fa("روش ساده (persistence)"), GREY), ("G", "LightGBM", BLUE), ("two_stage", fa("مدل دومرحله‌ای"), ORANGE)]
x = np.arange(3)
for i, (k, lab, c) in enumerate(mods):
    v = m[m.model == k].set_index("h")
    ax[0].bar(x + (i - 1) * 0.27, v["mae_all"].values, 0.27, color=c, label=lab)
    ax[1].bar(x + (i - 1) * 0.27, v["mae_down-ramp"].values, 0.27, color=c)
for a, t in zip(ax, [fa("همهٔ دقیقه‌ها: خطا (کیلووات)"), fa("فقط دقیقه‌های افت: خطا (کیلووات)")]):
    a.set_xticks(x, [fa("۱ دقیقه جلوتر"), fa("۵ دقیقه جلوتر"), fa("۱۵ دقیقه جلوتر")]); a.set_title(t, loc="right"); a.grid(axis="x", visible=False)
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
ax.set_ylabel(fa("نوسان داخل دقیقه ÷ تغییر بین دقیقه‌ها"))
ax.set_xlabel(fa("هفته‌ها (آبی: آموزش، نارنجی: اعتبارسنجی، سبز: Summit)"))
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
ax.set_xticks(range(3), [fa("رمپ‌های ۱ دقیقه‌ای"), fa("رمپ‌های ۵ دقیقه‌ای"), fa("رمپ‌های ۱۵ دقیقه‌ای")]); ax.set_ylim(0, 1)
ax.set_ylabel(fa("سهم ۵ job بزرگ از رمپ")); ax.legend(ncol=3, loc="upper right"); ax.grid(axis="x", visible=False)
save(fig, "c03_concentration")

# 4 PM100 job-end warning: AUC val vs test (down-ramps)
p = pd.read_csv(R / "pm100_test/probe_val_test.csv")
p = p[p.target == "down"]
fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for a, sp, t in zip(ax, ["val", "test"], [fa("ماه اعتبارسنجی"), fa("ماه تست (یک بار باز شد)")]):
    q = p[p.split == sp].set_index("h")
    a.bar(np.arange(3) - 0.2, q.loc[[1, 5, 15], "auc_site"], 0.4, color=GREY, label=fa("فقط دادهٔ سایت"))
    a.bar(np.arange(3) + 0.2, q.loc[[1, 5, 15], "auc_site+ends"], 0.4, color=ORANGE, label=fa("+ پیش‌بینی پایان jobها"))
    a.set_xticks(range(3), [fa("۱ دقیقه"), fa("۵ دقیقه"), fa("۱۵ دقیقه")]); a.set_title(t, loc="right"); a.set_ylim(0.4, 1); a.grid(axis="x", visible=False)
ax[0].set_ylabel(fa("دقت تشخیص افت (AUC)"))
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=17, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "c04_pm100_auc", tight=False)

# 5 job-end gain across sites (h15 down-ramps)
rows = [(fa("PM100\nاعتبارسنجی"), jl("pm100_job_ends/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", ORANGE),
        (fa("PM100\nبدون اطلاعات\nزمان‌بند"), jl("pm100_job_ends_ablation/ablation_summary.json"), "L1_gain_summit_like", "L1_q05", ORANGE),
        ("MIT", jl("mit_job_ends/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", BLUE),
        (fa("Summit\nکران پایین"), jl("summit_job_ends/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", TEAL),
        (fa("Summit\nکران بالا"), jl("summit_job_ends_reuse/job_ends_summary.json"), "P1_auc_gain_down", "P1_gain_q05", TEAL)]
fig, ax = plt.subplots(figsize=(13, 6))
for i, (lab, g, e, q, c) in enumerate(rows):
    est, lo = g[e], g[q]
    ax.bar(i, est, 0.6, color=c, alpha=1 if "بالا" not in lab else 0.55)
    ax.plot([i, i], [lo, est], color=INK, lw=3)
    ax.plot(i, lo, marker="_", ms=26, mew=3, color=INK)
ax.axhline(0.03, color=INK, ls="--", lw=2); ax.axhline(0, color=SOFT, lw=1.5)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=17); ax.set_ylabel(fa("بهبود AUC (افت‌های ۱۵ دقیقه‌ای)"))
ax.grid(axis="x", visible=False)
save(fig, "c05_jobends_sites")

# 6 early detection MIT 1 s: skill vs best fall-back baseline over k x H
b = pd.read_csv(R / "early_baselines/baselines.csv")
fig, ax = plt.subplots(figsize=(13, 6))
for j, (H, c) in enumerate([(30, BLUE), (60, ORANGE), (300, TEAL)]):
    v = b[b.H_s == H].set_index("k_s").loc[[1, 5, 10]]
    xs = np.arange(3) + (j - 1) * 0.27
    ax.bar(xs, v.skill_model_vs_best, 0.27, color=c, label=fa(f"{H} ثانیهٔ بعد"))
    for xx, lo, hi in zip(xs, v.q05, v.skill_model_vs_best):
        ax.plot([xx, xx], [lo, hi], color=INK, lw=2.5)
ax.axhline(0, color=SOFT, lw=1.5)
ax.set_xticks(range(3), [fa("۱ ثانیه بعد از شروع"), fa("۵ ثانیه بعد از شروع"), fa("۱۰ ثانیه بعد از شروع")])
ax.set_ylabel(fa("بهتر بودن از بهترین روش ساده")); ax.legend(ncol=3, loc="upper left"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 0.42)
save(fig, "c06_early_grid")

# 7 capture of ramps (MIT 1 s, k = 5 s)
c = pd.read_csv(R / "early_ramps/capture.csv")
c = c[c.k_s == 5].set_index("H_s").loc[[30, 60, 300]]
fig, ax = plt.subplots(figsize=(13, 6))
xs = np.arange(3)
ax.bar(xs - 0.2, c.recall, 0.4, color=ORANGE, label=fa("سهم رمپ‌هایی که گرفته شد"))
ax.bar(xs + 0.2, c.precision, 0.4, color=BLUE, label=fa("سهم هشدارهایی که درست بود"))
ax.set_xticks(xs, [fa("رمپ‌های ۳۰ ثانیه‌ای"), fa("رمپ‌های ۱ دقیقه‌ای"), fa("رمپ‌های ۵ دقیقه‌ای")]); ax.set_ylim(0, 1)
ax.set_ylabel(fa("سهم")); ax.legend(loc="upper left"); ax.grid(axis="x", visible=False)
save(fig, "c07_capture")

# 8 early detection across sites
E = [(fa("MIT\n۱ ثانیه"), jl("early_baselines/early_baselines_summary.json"), "F1_skill_vs_best", "F1_q05", "F2_auc_model", BLUE),
     (fa("MIT\n۱۰ ثانیه"), jl("early_mit10/mit10_early_summary.json"), "F1_skill_vs_best_baseline", "F1_q05", "E2_auc_continue", BLUE),
     (fa("Summit\n۱۰ ثانیه"), jl("summit_early/summit_early_summary.json"), "F1_skill_vs_best_baseline", "F1_q05", "E2_auc_continue", TEAL)]
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for i, (lab, g, e, q, a2, col) in enumerate(E):
    ax[0].bar(i, g[e], 0.6, color=col); ax[0].plot([i, i], [g[q], g[e]], color=INK, lw=3)
    ax[1].bar(i, g[a2], 0.6, color=col)
ax[0].axhline(0.05, color=INK, ls="--", lw=2); ax[1].axhline(0.5, color=SOFT, ls="--", lw=2)
ax[0].set_title(fa("بهتر از روش ساده؟"), loc="right"); ax[1].set_title(fa("ادامهٔ رمپ را می‌فهمد؟ (AUC)"), loc="right")
ax[1].set_ylim(0.4, 0.9)
for a in ax:
    a.set_xticks(range(3), [r[0] for r in E], fontsize=17); a.grid(axis="x", visible=False)
save(fig, "c08_early_sites")

# 9 Summit: sub-site scale (nb 46) and job mix (nb 48)
s = pd.read_csv(R / "summit_subsites/by_size.csv")
j = pd.read_csv(R / "summit_job_mix/job_mix.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
ax[0].plot(s.buckets * 72, s.F1_median, marker="o", ms=12, lw=3, color=TEAL)
ax[0].set_xscale("log"); ax[0].set_xticks([100, 300, 1000, 3000], ["100", "300", "1000", "3000"]); ax[0].minorticks_off(); ax[0].set_title(fa("گروه‌های نود با هر اندازه"), loc="right"); ax[0].set_xlabel(fa("تعداد نود در گروه"))
ax[0].axhline(jl("early_mit10/mit10_early_summary.json")["F1_skill_vs_best_baseline"], color=BLUE, ls="--", lw=2)
cl, rd = j[j.kind == "class"], j[j.kind == "random"]
ax[1].scatter(rd.nodes_mean, rd.F1, marker="x", s=160, lw=3, color=GREY, label=fa("مجموعه‌های تصادفی job"))
ax[1].scatter(cl.nodes_mean, cl.F1, marker="o", s=200, color=TEAL, label=fa("دسته‌بندی بر اساس اندازهٔ job"))
ax[1].axhline(0.10, color=INK, ls="--", lw=2); ax[1].set_xlabel(fa("میانگین نود")); ax[1].set_xlim(200, 2000)
ax[1].set_title(fa("تقسیم بر اساس اندازهٔ job"), loc="right"); ax[1].legend(fontsize=17, loc="upper right")
ax[0].set_ylabel(fa("مهارت تشخیص زودهنگام"))
save(fig, "c09_summit_why")

# 10 cross-site rule
u = pd.read_csv(ROOT / "project-archive/07-site-rule/joint_units_reuse.csv")
fig, ax = plt.subplots(figsize=(13, 6))
for site, col in SITE.items():
    d = u[u.site == site]
    ax.scatter(d.X1_top5_down, d.gain, s=260, color=col, label=site, edgecolor=INK, lw=1)
ax.axhline(0, color=SOFT, lw=1.5)
ax.set_xlabel(fa("تمرکز افت‌ها (سهم ۵ job بزرگ) در هر ماه"))
ax.set_ylabel(fa("کمک اطلاعات پایان job")); ax.legend(loc="upper right")
save(fig, "c10_site_rule")

# 11 Summit midnight cut: calibration of the end rule + bounds
cal = pd.read_csv(R / "summit_carried_tables/calibration.csv")
cal = cal[cal.k_steps == 6]
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
ax[0].bar(range(len(cal)), cal.C0b_visible_end, 0.6, color=TEAL)
ax[0].axhline(0.9, color=INK, ls="--", lw=2); ax[0].set_ylim(0, 1)
ax[0].set_xticks(range(len(cal)), [f"+{int(d)} W" for d in cal.delta_W]); ax[0].set_title(fa("پایان jobها در توان دیده می‌شود؟"), loc="right")
ax[0].set_xlabel(fa("آستانه بالای توان بیکاری")); ax[0].grid(axis="x", visible=False)
B = [(fa("تلهمتری\n(T10)"), 0.0272, 0.0360), (fa("پایان jobها\n(T11)"), 0.0103, 0.0406)]
for i, (lab, a_, b_) in enumerate(B):
    ax[1].plot([i, i], [a_, b_], color=TEAL, lw=6, solid_capstyle="round")
    ax[1].scatter([i], [a_], s=220, color=GREY, zorder=3, label=fa("قطع سر نیمه‌شب") if i == 0 else None)
    ax[1].scatter([i], [b_], s=220, color=TEAL, zorder=3, label=fa("ادامه تا استفادهٔ بعدی") if i == 0 else None)
ax[1].axhline(0.03, color=INK, ls="--", lw=2); ax[1].set_xlim(-0.6, 1.6)
ax[1].set_xticks(range(2), [b[0] for b in B]); ax[1].set_title(fa("نتیجه بین دو کران"), loc="right")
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
ax.set_ylabel(fa("قدرت شاهد (−log10 p)")); ax.grid(axis="x", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label=fa("قبول و معنادار بعد از اصلاح")), Patch(color=BLUE, label=fa("قبول، ولی نه بعد از اصلاح")),
                   Patch(color=TEAL, label=fa("قابل تصمیم نیست")), Patch(color=GREY, label=fa("رد"))],
          fontsize=16, loc="upper left")
save(fig, "c12_gates")

# 13 competitor reproduction: data check (ours, Mar–Aug 28) vs paper (Feb–Oct)
rp = json.loads((R / "competitor_repro/repro_summary.json").read_text())["data"]
lab = [fa("میانگین توان\n(کیلووات)"), fa("بیشینهٔ توان\n(کیلووات)"), fa("بزرگ‌ترین تغییر\n۵ دقیقه‌ای")]
ours = [rp["power_kw_mean"], rp["power_kw_max"], rp["max_5min_ramp_kw"]]
theirs = [31.2, 66.1, 28.3]
fig, ax = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [3, 1.2]})
ax[0].bar(np.arange(3) - 0.2, theirs, 0.4, color=GREY, label=fa("مقالهٔ آن‌ها"))
ax[0].bar(np.arange(3) + 0.2, ours, 0.4, color=BLUE, label=fa("بازسازی ما"))
ax[0].set_xticks(range(3), lab, fontsize=17); ax[0].legend(fontsize=16, loc="upper left"); ax[0].grid(axis="x", visible=False)
ax[1].bar([0, 1], [0.31, rp["r2_dpower_on_dalloc_5min"]], 0.6, color=[GREY, BLUE])
ax[1].set_xticks([0, 1], [fa("مقاله"), fa("ما")]); ax[1].set_ylim(0, 0.5); ax[1].set_title(fa("ادعای «۳۱٪»"), loc="right")
ax[1].grid(axis="x", visible=False)
save(fig, "c13_repro_data")


# 14 competitor reproduction: their models on our data (August test)
t = pd.read_csv(R / "competitor_repro/repro_table.csv")
TK = [("mit-5min-1h", fa("۵ دقیقه\n(تا ۱ ساعت)")), ("mit-15min-4h", fa("۱۵ دقیقه\n(تا ۴ ساعت)")), ("mit-1h-24h", fa("۱ ساعت\n(تا ۲۴ ساعت)"))]
MD = [("persistence", fa("روش ساده"), GREY), ("qlgbm_rel", "LightGBM", BLUE), ("qtcn", fa("شبکهٔ عصبی TCN"), ORANGE)]
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for k, (col, ttl) in enumerate([("mae_kw", fa("خطای نقطه‌ای MAE (کمتر بهتر)")), ("crps_kw", fa("خطای بازه‌ای CRPS (کمتر بهتر)"))]):
    for i, (mk, ml, c) in enumerate(MD):
        v = [t[(t.task == tk) & (t.model == mk)][col].item() / t[(t.task == tk) & (t.model == "persistence")][col].item() for tk, _ in TK]
        ax[k].bar(np.arange(3) + (i - 1) * 0.27, v, 0.27, color=c, label=ml)
    ax[k].axhline(1, color=INK, ls="--", lw=2); ax[k].set_ylim(0.8, 1.15)
    ax[k].set_xticks(range(3), [x[1] for x in TK], fontsize=16); ax[k].set_title(ttl, loc="right"); ax[k].grid(axis="x", visible=False)
ax[0].set_ylabel(fa("نسبت به روش ساده (۱ = برابر)"))
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=17, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "c14_repro_results", tight=False)

# 15 schematic: what a ramp is (synthetic numbers, illustration only)
rng = np.random.default_rng(3)
ts = np.arange(0, 300)
pw = 30 + 8 / (1 + np.exp(-(ts - 130) / 9)) + rng.normal(0, 0.35, ts.size)
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(ts, pw, color=INK, lw=2.5)
ax.axvspan(105, 160, color=ORANGE, alpha=0.18)
ax.annotate(fa("رمپ: توان در زمان کوتاه\nزیاد بالا می‌رود"), xy=(132, 34), xytext=(185, 32), fontsize=20, color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.5))
ax.set_xlabel(fa("زمان (ثانیه)")); ax.set_ylabel(fa("توان کل (کیلووات)")); ax.set_ylim(27, 41)
ax.set_title(fa("مثال ساختگی، فقط برای توضیح"), loc="right", fontsize=17, color=SOFT)
save(fig, "c15_what_ramp")

# 16 schematic: early warning (synthetic)
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(ts[:110], pw[:110], color=INK, lw=2.5)
ax.plot(ts[110:], pw[110:], color=GREY, lw=2.5, ls=":")
ax.axvline(110, color=ORANGE, lw=3)
ax.annotate(fa("هشدار: ۵ ثانیه بعد از شروع"), xy=(108, 39.5), xytext=(95, 39.5), fontsize=19, color=ORANGE, va="center", ha="right",
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.5))
ax.fill_between(ts[110:200], 30.5, 38.5, color=BLUE, alpha=0.12)
ax.text(295, 32.3, fa("این بخش هنوز نیامده\nو مدل آن را پیش‌بینی می‌کند"), fontsize=19, color=BLUE, ha="right")
ax.set_xlabel(fa("زمان (ثانیه)")); ax.set_ylabel(fa("توان کل (کیلووات)")); ax.set_ylim(27, 41)
ax.set_title(fa("مثال ساختگی، فقط برای توضیح"), loc="right", fontsize=17, color=SOFT)
save(fig, "c16_early_idea")

# 17 the three sites by size
fig, ax = plt.subplots(figsize=(13, 5.2))
SZ = [("MIT", 31, fa("MIT\n۴۴۸ GPU")), ("PM100", 350, fa("PM100\n۹۸۰ نود")), ("Summit", 5000, fa("Summit\n۴٬۶۲۶ نود"))]
for i, (k, kw, lab) in enumerate(SZ):
    ax.barh(i, kw, 0.6, color=SITE[k]); ax.text(kw * 1.15, i, f"{kw:,} kW", va="center", fontsize=20, color=INK)
ax.set_xscale("log"); ax.set_xlim(10, 40000); ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"]); ax.minorticks_off(); ax.set_yticks(range(3), [s[2] for s in SZ]); ax.invert_yaxis()
ax.set_xlabel(fa("توان معمول (کیلووات، مقیاس لگاریتمی)")); ax.grid(axis="y", visible=False)
save(fig, "c17_sites")

# 18 the 20 tests at a glance
cnt = [sum(r["decision"] == "pass" and r["survives_holm"] for r in g), sum(r["decision"] == "pass" and not r["survives_holm"] for r in g),
       sum(r["decision"] == "not decidable" for r in g), sum(r["decision"] == "fail" for r in g)]
labs = [fa("قبول و محکم"), fa("قبول، کمتر محکم"), fa("قابل تصمیم نیست"), fa("رد")]
fig, ax = plt.subplots(figsize=(13, 3.6))
left = 0
for i, (n, l, c) in enumerate(zip(cnt, labs, [ORANGE, BLUE, TEAL, GREY])):
    ax.barh(0, n, color=c, edgecolor=BG, lw=3, left=left)
    ax.text(left + n / 2, 0, f"{n}", ha="center", va="center", fontsize=34, color="white", weight="bold")
    ax.text(left + n / 2, -0.52 if i == 2 else 0.52, l, ha="center", va="top" if i == 2 else "bottom", fontsize=18, color=INK)
    left += n
ax.set_xlim(0, 20); ax.set_ylim(-1.0, 1.0); ax.axis("off")
save(fig, "c18_tests_glance")

# 19 competitor reproduction: persistence MAE, their paper (Aug-Sep) vs our rebuild (Aug only)
TK19 = [("mit-5min-1h", 0.738, fa("۵ دقیقه")), ("mit-15min-4h", 1.286, fa("۱۵ دقیقه")), ("mit-1h-24h", 2.801, fa("۱ ساعت"))]
ours19 = [t[(t.task == k) & (t.model == "persistence")]["mae_kw"].item() for k, _, _ in TK19]
fig, ax = plt.subplots(figsize=(13, 6))
ax.bar(np.arange(3) - 0.2, [v for _, v, _ in TK19], 0.4, color=GREY, label=fa("مقالهٔ آن‌ها (آگوست و سپتامبر)"))
ax.bar(np.arange(3) + 0.2, ours19, 0.4, color=BLUE, label=fa("بازسازی ما (فقط آگوست)"))
for i, (o, (_, th, _)) in enumerate(zip(ours19, TK19)):
    ax.text(i + 0.2, o + 0.06, f"+{(o / th - 1) * 100:.0f}%", ha="center", fontsize=19, color=INK)
ax.set_xticks(range(3), [x[2] for x in TK19]); ax.set_ylabel(fa("خطای روش ساده، MAE (کیلووات)"))
ax.legend(loc="upper left", fontsize=17); ax.grid(axis="x", visible=False); ax.set_ylim(0, 4)
save(fig, "c19_repro_level")
print("charts:", sorted(p.name for p in OUT.glob("*.svg")))
