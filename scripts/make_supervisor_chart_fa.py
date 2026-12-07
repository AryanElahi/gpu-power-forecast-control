"""One figure for the supervisor: every model we trained vs the competitor models, against the real power, for the
three horizons (1, 5, 15 min), September 2021 test month (MIT Supercloud).

    python scripts/make_supervisor_chart_fa.py <out_dir>

Rows = horizons. Left: a few hours of September around the largest 15-minute power jump: real power (thick black)
and the forecasts of our best model and the competitor models; one point is labelled with its numbers.
Right: all models ranked by their mean distance to the real line (MAE, kW) on the same minutes, with accuracy
(= 100 - WAPE %) and our gain over each competitor.

Inputs: reports/week4/test_predictions.parquet, reports/week6/quantum_test_predictions.parquet (frozen test runs),
reports/competitor_repro/preds_sept/*.parquet (competitor models, scripts/competitor_sept.py).
minute_epoch in all of them is the forecast ORIGIN (New York wall clock as epoch seconds); y = P(origin + h).
Output: SVG with text kept as text (Persian is shaped by the browser), plus a JSON of the numbers.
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

INK, SOFT, GRID, BG = "#14213D", "#4A5568", "#D9D6CC", "#FFFFFF"
ORANGE, BLUE, LBLUE, PURPLE, GREY, LGREY = "#D9762B", "#2F5FD0", "#8FA9E8", "#7B4FA8", "#8A9099", "#C9CCD1"
font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/Farisi.ttf")
plt.rcParams.update({"font.family": ["Farisi", "Helvetica Neue"], "svg.fonttype": "none", "font.size": 15,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG, "legend.frameon": False})
PD = str.maketrans("0123456789.-", "۰۱۲۳۴۵۶۷۸۹٫−")


def fa(t):
    return "\n".join("‫" + ln + "‬" for ln in t.split("\n"))


def pn(x, f="{:.2f}"):
    return f.format(x).translate(PD)


HS = (1, 5, 15)
HNAME = {1: "۱ دقیقه جلوتر", 5: "۵ دقیقه جلوتر", 15: "۱۵ دقیقه جلوتر"}
OURS = "lightgbm_cov"
COMP = {  # models from the competitor papers (same MIT Supercloud data): (label, colour)
    "qtcn": ("TCN  [1]", BLUE), "qlgbm_rel": ("LightGBM  [1]", BLUE),
    "lstm": ("LSTM  [2]", BLUE), "gru": ("GRU  [2]", BLUE),
    "dlinear": ("DLinear  [3]", BLUE), "nlinear": ("NLinear  [3]", BLUE), "patchtst": ("PatchTST  [3]", BLUE),
}
QUANTUM = {"hqnn_noreup_q4_l2", "hqnn_noent_noreup_q4_l2", "hqnn_noreup_q4_l2_heron_r2", "qrc_q8_d4", "qrc_noent_q8_d4"}
GENERAL = {"persistence", "auto_arima", "auto_ets", "nhits", "timesfm_2p5_200m", "chronos_bolt_small"}
NICE = {"lightgbm_cov": "LightGBM + scheduler (main model)", "persistence": "Persistence: P(t+h)=P(t)",
        "timesfm_2p5_200m": "TimesFM 2.5  [5]", "chronos_bolt_small": "Chronos-Bolt  [6]", "nhits": "N-HiTS  [4]",
        "auto_ets": "ETS (exp. smoothing)", "auto_arima": "ARIMA",
        "hqnn_noreup_q4_l2": "Quantum hybrid, 4 qubits", "hqnn_noent_noreup_q4_l2": "Quantum hybrid, no entanglement",
        "hqnn_noreup_q4_l2_heron_r2": "Quantum hybrid, IBM Heron noise", "qrc_q8_d4": "Quantum reservoir, 8 qubits",
        "qrc_noent_q8_d4": "Quantum reservoir, no entanglement", "lightgbm": "LightGBM, no scheduler",
        "gru_uni": "GRU, power only", "ar_lags": "AR", "ar_lags_cal": "AR + calendar",
        "ar_lags_cal_cov": "AR + calendar + scheduler", "pers_mod5_rolling": "Persistence + 5-min fix (rolling)",
        "pers_mod5_static": "Persistence + 5-min fix (static)", "ctrl_mlp_q4_l2": "Classical twin of quantum hybrid (MLP)",
        "ctrl_bottleneck_q4_l2": "Classical twin (bottleneck)", "ctrl_rf_q8_f40": "Classical twin of reservoir",
        "ctrl_raw_q8": "Classical twin (raw inputs)"}
REFS = [
    "[1]  Yao, Lin, Zhao, Yue, Wang. Grid-Oriented Probabilistic Load Forecasting for AI Data Centers. arXiv:2611.08929, 2026.  (run with the authors' own code on our data)",
    "[2]  Mughees, Li, Chen, Li. Short-Term Load Forecasting for AI-Data Center. IEEE PES General Meeting 2025, arXiv:2503.07756.  (their LSTM / GRU, trained by us on our task)",
    "[3]  AlShaikh Saleh, Chawla, Bayhan, Abu-Rub, Ghrayeb. A Physics-Aware Framework for Short-Term GPU Power Forecasting of AI Data Centers (PI-DLinear). arXiv:2605.04074, 2026.",
    "       DLinear is the base of PI-DLinear; NLinear and PatchTST are strong baselines reported in [3]. PI-DLinear itself was not run: its physics terms need GPU and memory temperatures, which our modelling series does not include.",
    "[4]  Challu et al. N-HiTS. AAAI 2023.     [5]  Das et al. A decoder-only foundation model for time-series forecasting (TimesFM). ICML 2024.     [6]  Ansari et al. Chronos. TMLR 2024.",
]
EXCLUDE = {"seasonal_naive_1d"}   # 9-15x the persistence error; would squash the axis (stated in the footnote)


def load():
    t = pd.read_parquet(R / "week4/test_predictions.parquet")
    q = pd.read_parquet(R / "week6/quantum_test_predictions.parquet")
    parts = [t, q]
    for m in COMP:
        f = R / "competitor_repro/preds_sept" / f"{m}.parquet"
        if f.exists():
            c = pd.read_parquet(f)
            c["seed"] = 0
            parts.append(c[["model", "seed", "h", "minute_epoch", "yhat"]])
    p = pd.concat(parts, ignore_index=True)
    truth = t[t.model == "persistence"][["h", "minute_epoch", "y"]].drop_duplicates(["h", "minute_epoch"])
    p = p.drop(columns=["y", "p0"], errors="ignore").merge(truth, on=["h", "minute_epoch"], how="inner")
    return p[~p.model.isin(EXCLUDE)]


def scores(p):
    rows = []
    for h in HS:
        d = p[p.h == h]
        common = None
        for m, g in d.groupby("model"):
            s = set(g.minute_epoch[g.yhat.notna()])
            common = s if common is None else common & s
        d = d[d.minute_epoch.isin(common)]
        for m, g in d.groupby("model"):
            per_seed = g.groupby("seed").apply(lambda x: pd.Series({"mae": np.mean(np.abs(x.yhat - x.y)),
                                                                     "wape": np.sum(np.abs(x.yhat - x.y)) / np.sum(x.y)}),
                                               include_groups=False)
            rows.append({"h": h, "model": m, "mae": per_seed.mae.mean(), "acc": 100 * (1 - per_seed.wape.mean()),
                         "n": len(common), "seeds": len(per_seed)})
    return pd.DataFrame(rows)


def group(m):
    return "comp" if m in COMP else "general" if m in GENERAL else "ours"


def colour(m):
    if m == OURS:
        return ORANGE
    if m in COMP:
        return COMP[m][1]
    if m in QUANTUM:
        return PURPLE
    if m in GENERAL:
        return GREY
    return "#E9A66B"


def label(m):
    return COMP[m][0] if m in COMP else NICE.get(m, m)


def save(fig, name):
    p = OUT / f"{name}.svg"
    fig.savefig(p)
    plt.close(fig)
    t = p.read_text()
    t = re.sub(r"font-family:[^;\"]*", "font-family:Vazirmatn,'SF Arabic','Geeza Pro',Tahoma,sans-serif", t)
    t = re.sub(r"<metadata>.*?</metadata>\s*", "", t, flags=re.S)
    t = re.sub(r"<\?xml[^>]*>\s*<!DOCTYPE[^>]*>\s*", "", t)
    p.write_text(t)


def pick_window(p):
    """90 minutes around the largest 30-minute change of the smoothed real power (target clock, local)."""
    r = p[(p.h == 1) & (p.model == OURS) & (p.seed == 0)]
    y = pd.Series(r.y.to_numpy(), index=r.minute_epoch.to_numpy() + 60).sort_index()
    y = y.reindex(np.arange(y.index.min(), y.index.max() + 60, 60))
    sm = y.rolling(15, min_periods=12).mean()
    ch = (sm - sm.shift(30)).abs()
    ch = ch[(ch.index > y.index.min() + 6 * 3600) & (ch.index < y.index.max() - 6 * 3600)]
    c = int(ch.idxmax())
    return c - 60 * 60, c + 30 * 60


def main():
    p = load()
    S = scores(p)
    present = [m for m in COMP if m in set(p.model)]
    lo, hi = pick_window(p)
    show = [OURS] + [m for m in ("qtcn", "qlgbm_rel", "gru") if m in present]
    style = {OURS: (ORANGE, "-", 3.2), "qtcn": (BLUE, "--", 2.4), "qlgbm_rel": (BLUE, ":", 2.6), "gru": (LBLUE, "-.", 2.2)}

    fig = plt.figure(figsize=(26, 38))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], hspace=0.55, wspace=0.40, left=0.05, right=0.985, top=0.93, bottom=0.14)
    out = {"window_local_target": [str(pd.to_datetime(lo, unit="s")), str(pd.to_datetime(hi, unit="s"))], "horizons": {}}
    for r, h in enumerate(HS):
        ax = fig.add_subplot(gs[r, 0])
        d = p[(p.h == h) & (p.seed == 0)].copy()
        d["tt"] = d.minute_epoch + 60 * h                                   # TARGET minute (local clock)
        d = d[d.tt.between(lo, hi)]
        d["t"] = pd.to_datetime(d.tt, unit="s")
        real = d[d.model == OURS].set_index("t").y.sort_index()
        ax.plot(real.index, real.values, color=INK, lw=4.6, label=fa("مقدار واقعی"), zorder=5)
        for m in show:
            g = d[d.model == m].set_index("t").sort_index()
            col, ls, lw = style[m]
            w = np.mean(np.abs(g.yhat - g.y))
            ax.plot(g.index, g.yhat, color=col, lw=lw, ls=ls, zorder=6 if m == OURS else 4,
                    label=f"{label(m)}   ({w:.2f} kW)")
        ax.set_title(fa(f"{HNAME[h]}: خط مشکی = مقدار واقعی"), loc="right", fontsize=22, color=INK, pad=14)
        ax.set_ylabel(fa("توان (کیلووات)"), fontsize=16)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
        ax.grid(axis="y", color=GRID)
        lg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=13.5, ncol=2, columnspacing=4,
                       title=fa("داخل پرانتز: فاصلهٔ متوسط هر مدل از خط واقعی در همین بازه"), title_fontsize=13)
        lg.get_title().set_color(SOFT)

        bx = fig.add_subplot(gs[r, 1])
        sh = S[S.h == h]
        ours_mae = sh[sh.model == OURS].mae.iloc[0]
        rows, ypos, heads, y = [], [], [], 0.0
        for gname, title, gcol in (("comp", "مدل‌های مقالات رقیب (روی همین دادهٔ MIT)", BLUE),
                                   ("ours", "مدل‌هایی که خودمان ساختیم", ORANGE),
                                   ("general", "روش‌های عمومی و پایه (نه رقیب، نه ما)", SOFT)):
            g = sh[sh.model.map(group) == gname].sort_values("mae")
            if not len(g):
                continue
            heads.append((y, title, gcol))
            y += 1.15
            for _, row in g.iterrows():
                rows.append(row)
                ypos.append(y)
                y += 1
            y += 0.6
        s = pd.DataFrame(rows).reset_index(drop=True)
        yy = np.array(ypos)
        key = [m == OURS or m in COMP or m == "persistence" for m in s.model]
        for yv in yy:
            bx.axhline(yv, color=GRID, lw=0.7, zorder=1)
        bx.axvline(ours_mae, color=ORANGE, lw=1.6, ls="--", zorder=2)
        bx.scatter(s.mae, yy, s=[260 if k else 110 for k in key], c=[colour(m) for m in s.model], zorder=3,
                   edgecolors="white", linewidths=1.2)
        span = s.mae.max() - s.mae.min()
        for i, row in s.iterrows():
            if key[i]:
                bx.text(row.mae + span * 0.035, yy[i], f"{row.mae:.3f} kW · {row.acc:.2f}%", va="center", fontsize=12.5,
                        color=INK, weight="bold")
        bx.set_yticks(yy, [label(m) for m in s.model], fontsize=12)
        for tl, m in zip(bx.get_yticklabels(), s.model):
            tl.set_color({"comp": BLUE, "ours": "#B45A17", "general": SOFT}[group(m)])
            if m == OURS or m in COMP:
                tl.set_fontweight("bold")
        xl = (s.mae.min() - 0.06 * span, s.mae.max() + 0.45 * span)
        bx.set_xlim(*xl)
        for yh, title, gcol in heads:
            bx.text(xl[1], yh, fa(title), ha="right", va="center", fontsize=15, color=gcol, weight="bold")
        bx.set_ylim(y - 0.4, -0.9)
        bx.tick_params(axis="y", length=0)
        bx.spines["left"].set_visible(False)
        bx.set_xlabel(fa("فاصلهٔ متوسط از خط واقعی در کل سپتامبر (MAE، کیلووات) — چپ‌تر یعنی نزدیک‌تر"), fontsize=14)
        ours = S[(S.h == h) & (S.model == OURS)].iloc[0]
        cs = S[(S.h == h) & S.model.isin(present)].sort_values("mae")
        bc = cs.iloc[0]
        gain = 100 * (bc.mae - ours.mae) / bc.mae
        bx.set_title(fa(f"{HNAME[h]}: خطای ما {pn(gain, '{:.1f}')}٪ کمتر از بهترین مدل رقبا"),
                     loc="right", fontsize=20, color=INK, pad=14)
        out["horizons"][h] = {"n_minutes": int(ours.n), "best_competitor": bc.model,
                              "ours": {"mae": ours.mae, "acc": ours.acc},
                              "competitors": {m: {"mae": float(cs[cs.model == m].mae.iloc[0]), "acc": float(cs[cs.model == m].acc.iloc[0]),
                                                  "ours_less_error_pct": float(100 * (cs[cs.model == m].mae.iloc[0] - ours.mae) / cs[cs.model == m].mae.iloc[0])}
                                              for m in present},
                              "all": S[S.h == h].sort_values("mae")[["model", "mae", "acc", "seeds"]].to_dict("records")}
    fig.text(0.985, 0.972, fa("مدل ما در برابر رقبا و همهٔ مدل‌هایی که آموزش دادیم — ماه تست سپتامبر ۲۰۲۱ (MIT Supercloud)"),
             fontsize=30, ha="right", color=INK)
    fig.text(0.985, 0.955, fa("آبی = مدل‌های مقالات رقیب [۱] تا [۳]   ·   نارنجی = مدل‌های ما (بنفش: مدل‌های کوانتومی ما)   ·   خاکستری = روش‌های عمومی و پایه   ·   خط‌چین نارنجی = مدل اصلی ما"),
             fontsize=17, ha="right", color=SOFT)
    fig.text(0.985, 0.066, fa("دقت = ۱۰۰ − خطای نسبی (WAPE). همهٔ مدل‌ها روی دقیقه‌های یکسان سنجیده شدند (۴۲٬۵۰۰ دقیقه برای هر افق)؛ برای مدل‌های چند-seed میانگین آمده. Seasonal naive (۹ تا ۱۵ برابر خطای روش ساده) برای خوانایی حذف شد."),
             fontsize=13.5, ha="right", color=SOFT)
    fig.text(0.05, 0.053, "References", ha="left", fontsize=15, color=INK, weight="bold")
    for k, ref in enumerate(REFS):
        fig.text(0.05, 0.044 - k * 0.0082, ref, ha="left", fontsize=13.5, color=INK if ref.startswith("[") else SOFT)
    save(fig, "supervisor_comparison")
    (OUT / "supervisor_comparison.json").write_text(json.dumps(out, indent=1, default=float))
    for h in HS:
        o = out["horizons"][h]
        print(h, "n", o["n_minutes"], "ours", round(o["ours"]["mae"], 4), round(o["ours"]["acc"], 3), "best", o["best_competitor"],
              {m: (round(v["mae"], 4), round(v["ours_less_error_pct"], 1)) for m, v in o["competitors"].items()})
    print("window", out["window_local_target"])


if __name__ == "__main__":
    main()
