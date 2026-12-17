"""Final paper figures and tables in one English style.

Reads committed aggregate files in reports/; two figures (fig_data_overview, fig_forecast_vs_actual) also read
git-ignored local MIT-derived files (data/processed/model_dataset.parquet, reports/week4/test_predictions.parquet,
reports/competitor_repro/preds_sept/*.parquet; MIT data is CC BY-NC-ND: only the figures are committed, never the
series). Runs on the Mac in under a minute:
    /opt/miniconda3/envs/dcpower/bin/python scripts/make_paper_figures.py
Writes reports/paper/figures/*.{pdf,png} and reports/paper/tables/*.{md,tex}.

Style (one place, used by every figure):
- sizes for a two-column journal: single column 3.5 in, double column 7.16 in; 8 pt text;
- sites keep one colour + one marker everywhere (MIT blue circle, PM100 orange square, Summit aqua triangle);
  palette checked with the dataviz validator (CVD separation passes; low contrast on white -> every mark is also
  direct-labelled or has its own marker);
- "ours" is the only coloured series in model comparisons; competitors are grey;
- filled marker = gate passed, hollow = failed; error bars are one-sided day-block bootstrap q05 lower bounds.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
OUT = REP / "paper"
FIG, TAB = OUT / "figures", OUT / "tables"

SINGLE, DOUBLE = 3.5, 7.16
INK, INK2, GRID, GREY = "#1f1f1f", "#6b6b6b", "#e3e3e3", "#9a9a9a"
SITE = {"MIT": ("#257de0", "o"), "PM100": ("#f47230", "s"), "Summit": ("#00b894", "^")}
OURS = SITE["MIT"][0]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def load(rel):
    return json.loads((REP / rel).read_text())


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def site_of(label):
    first = label.replace(",", " ").split()[0].lower()   # "Summit" contains "mit": match the first word only
    return next(s for s in SITE if s.lower() == first)


def write_table(name, df, caption, fmt, align=None):
    TAB.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    cell = {c: fmt.get(c, "{}") for c in cols}
    rows = [[cell[c].format(v) if pd.notna(v) else "" for c, v in zip(cols, r)] for r in df.itertuples(index=False)]
    md = [f"<!-- {caption} -->", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n")
    esc = lambda s: str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")  # noqa: E731
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{" + (align or "l" * 1 + "r" * (len(cols) - 1)) + "}", r"\toprule",
           " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(x) for x in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(tex) + "\n")


# ---------------------------------------------------------------- 1. minute forecasts vs competitor papers
COMP = {"qtcn": "TCN [1]", "qlgbm_rel": "LightGBM [1]", "lstm": "LSTM [2]", "gru": "GRU [2]",
        "dlinear": "DLinear [3]", "nlinear": "NLinear [3]", "patchtst": "PatchTST [3]"}


def forecast_accuracy():
    d = load("supervisor_chart_fa/supervisor_comparison.json")["horizons"]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3), sharey=True)
    rows = []
    order = None
    for ax, h in zip(axes, ["1", "5", "15"]):
        hd = d[h]
        pers = next(a["mae"] for a in hd["all"] if a["model"] == "persistence")
        items = [("Ours: LightGBM + scheduler", hd["ours"]["mae"], True)]
        items += [(COMP[k], v["mae"], False) for k, v in hd["competitors"].items()]
        if order is None:   # one fixed order (by the 1-min MAE) so a model keeps its row in every panel
            order = [n for n, _, _ in sorted(items, key=lambda t: -t[1])]
        by = {n: (m, o) for n, m, o in items}
        for y, n in enumerate(order):
            m, o = by[n]
            ax.plot([pers, m], [y, y], color=GRID, lw=1, zorder=1)
            ax.scatter(m, y, s=26 if o else 18, color=OURS if o else GREY, zorder=3,
                       edgecolor="white", linewidth=0.6)
        ax.axvline(pers, color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.text(pers, len(order) - 0.4, "persistence", ha="right", va="bottom", fontsize=6.5, color=INK2)
        best = min(v["mae"] for v in hd["competitors"].values())
        gain = 100 * (1 - hd["ours"]["mae"] / best)
        ax.set_title(f"{h}-min horizon: ours {gain:.1f} % lower MAE\nthan the best competitor", loc="left", fontsize=7)
        ax.set_xlabel("MAE (kW), September test month")
        ax.grid(axis="y", visible=False)
        rows.append({"Horizon (min)": int(h), "Ours MAE (kW)": hd["ours"]["mae"], "Ours accuracy (%)": hd["ours"]["acc"],
                     "Best competitor": COMP[hd["best_competitor"]], "Best competitor MAE (kW)": best,
                     "Persistence MAE (kW)": pers, "Our MAE lower by (%)": gain, "Test minutes": hd["n_minutes"]})
    axes[0].set_yticks(range(len(order)), order)
    axes[0].set_ylim(-0.6, len(order) + 0.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_forecast_accuracy")
    write_table("tab_forecast_accuracy", pd.DataFrame(rows),
                "Site-level GPU power forecasts on the MIT September test month (same minutes for every model). "
                "Accuracy = 100 - WAPE. [1] Yao et al., arXiv 2611.08929 (their code); [2] Mughees et al., IEEE PES GM 2025, "
                "arXiv 2503.07756; [3] AlShaikh Saleh et al., arXiv 2605.04074 (baselines of PI-DLinear).",
                {"Ours MAE (kW)": "{:.3f}", "Ours accuracy (%)": "{:.2f}", "Best competitor MAE (kW)": "{:.3f}",
                 "Persistence MAE (kW)": "{:.3f}", "Our MAE lower by (%)": "{:.1f}", "Test minutes": "{:,}"})


# ---------------------------------------------------------------- 1b. every model we trained vs the competitor papers
NICE = {"lightgbm_cov": "LightGBM + scheduler (main)", "lightgbm": "LightGBM, no scheduler",
        "ar_lags_cal_cov": "AR + calendar + scheduler", "ar_lags_cal": "AR + calendar", "ar_lags": "AR",
        "gru_uni": "GRU, power only", "pers_mod5_rolling": "Persistence + 5-min fix (rolling)",
        "pers_mod5_static": "Persistence + 5-min fix (static)",
        "hqnn_noreup_q4_l2": "Quantum hybrid, 4 qubits", "hqnn_noent_noreup_q4_l2": "Quantum hybrid, no entanglement",
        "hqnn_noreup_q4_l2_heron_r2": "Quantum hybrid, IBM Heron noise", "qrc_q8_d4": "Quantum reservoir, 8 qubits",
        "qrc_noent_q8_d4": "Quantum reservoir, no entanglement", "ctrl_mlp_q4_l2": "Classical twin of hybrid (MLP)",
        "ctrl_bottleneck_q4_l2": "Classical twin (bottleneck)", "ctrl_rf_q8_f40": "Classical twin of reservoir",
        "ctrl_raw_q8": "Classical twin (raw inputs)",
        "persistence": "Persistence", "auto_arima": "ARIMA", "auto_ets": "ETS", "nhits": "N-HiTS",
        "timesfm_2p5_200m": "TimesFM 2.5", "chronos_bolt_small": "Chronos-Bolt"}
QUANTUM = {"hqnn_noreup_q4_l2", "hqnn_noent_noreup_q4_l2", "hqnn_noreup_q4_l2_heron_r2", "qrc_q8_d4", "qrc_noent_q8_d4"}
GENERAL = {"persistence", "auto_arima", "auto_ets", "nhits", "timesfm_2p5_200m", "chronos_bolt_small"}
OURS_LIGHT, COMP_INK = "#84b9f3", "#4a4a4a"


def all_models():
    """All 30 models on the September test month: competitor papers, ours (classical + quantum), general baselines."""
    d = load("supervisor_chart_fa/supervisor_comparison.json")["horizons"]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 4.6))
    for ax, h in zip(axes, ["1", "5", "15"]):
        rows = [a for a in d[h]["all"] if a["model"] in COMP or a["model"] in NICE]
        grp = lambda m: 0 if m in COMP else 2 if m in GENERAL else 1  # noqa: E731
        rows.sort(key=lambda a: (grp(a["model"]), a["mae"]))
        y, ticks, labels, last = 0, [], [], None
        for a in rows:
            m, g = a["model"], grp(a["model"])
            if last is not None and g != last:
                y += 0.8
            last = g
            main = m == "lightgbm_cov"
            if g == 0:
                c, face = COMP_INK, COMP_INK
            elif g == 2:
                c, face = GREY, GREY
            else:
                c = OURS if main else OURS_LIGHT
                face = "white" if m in QUANTUM else c
            ax.scatter(a["mae"], -y, s=34 if main else 14, color=face, edgecolor=c, lw=0.9, zorder=3)
            ticks.append(-y)
            labels.append(COMP.get(m, NICE.get(m, m)))
            y += 1
        ours = d[h]["ours"]["mae"]
        ax.axvline(ours, color=OURS, lw=0.8, ls=(0, (3, 2)))
        ax.set_yticks(ticks, labels, fontsize=5.6)
        for t in ax.get_yticklabels():
            if t.get_text().startswith("LightGBM + scheduler"):
                t.set_fontweight("bold")
        ax.set_title(f"{h}-min horizon", loc="left", fontsize=7)
        ax.set_xlabel("MAE (kW), September test month", fontsize=6.5)
        ax.tick_params(axis="x", labelsize=6)
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "Top group: models of the competitor papers [1]-[3] (dark grey). Middle: our models "
             "(blue; hollow = quantum). Bottom: general baselines (light grey). Dashed line = our main model.",
             fontsize=6.3, color=INK2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_all_models")


# ---------------------------------------------------------------- 2. early ramp detection across sites (headline)
SETTINGS = [  # label, summary json, E1 key, E1 q05, F1 key, F1 q05, E2 key, F2 gain key, split
    ("MIT, 1 s, validation", "early_ramps/early_ramps_summary.json", "E1_best_skill", "E1_skill_q05", None, None,
     "E2_best_auc_continue", None, "val"),
    ("MIT, 1 s, test month", "early_test_dl/early_test/early_test_summary.json", "E1_skill", "E1_q05",
     "F1_skill_vs_best_baseline", "F1_q05", "E2_auc_continue", "F2_gain", "test"),
    ("MIT, 10 s, validation", "early_mit10/mit10_early_summary.json", "E1_best_skill", "E1_q05",
     "F1_skill_vs_best_baseline", "F1_q05", "E2_auc_continue", "F2_gain", "val"),
    ("Summit, 10 s, validation", "summit_early/summit_early_summary.json", "E1_best_skill", "E1_q05",
     "F1_skill_vs_best_baseline", "F1_q05", "E2_auc_continue", "F2_gain", "val"),
]
F1_MIT1S_VAL = "early_baselines/early_baselines_summary.json"   # nb 38b holds F1 / F2 for the 1-s validation run


def early_rows():
    rows = []
    for lab, rel, ek, eq, fk, fq, ak, gk, split in SETTINGS:
        g = load(rel)["gate"] if "gate" in load(rel) else load(rel)
        if fk is None:
            b = load(F1_MIT1S_VAL)
            b = b.get("gate", b)
            f1, f1q, f2, F1p, F2p = b["F1_skill_vs_best"], b["F1_q05"], b["F2_gain"], b["F1"], b["F2"]
        else:
            f1, f1q, f2, F1p, F2p = g[fk], g[fq], g[gk], g["F1"], g["F2"]
        rows.append({"Setting": lab, "E1 skill": g[ek], "E1 q05": g[eq], "E1": bool(g["E1"]),
                     "F1 skill vs best baseline": f1, "F1 q05": f1q, "F1": bool(F1p),
                     "E2 AUC": g[ak], "E2": bool(g["E2"]), "F2 AUC gain": f2, "F2": bool(F2p)})
    return pd.DataFrame(rows)


def early_detection():
    df = early_rows()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 1.9), sharey=True)
    ys = list(range(len(df)))[::-1]
    for ax, (k, q, p, title) in zip(axes, [
            ("E1 skill", "E1 q05", "E1", "E1: skill vs 'no further change'"),
            ("F1 skill vs best baseline", "F1 q05", "F1", "F1: skill vs the best fall-back baseline")]):
        for y, (_, r) in zip(ys, df.iterrows()):
            c, mk = SITE[site_of(r["Setting"])]
            ax.plot([r[q], r[k]], [y, y], color=c, lw=1.5, solid_capstyle="round")
            ax.scatter(r[k], y, s=34, marker=mk, color=c if r[p] else "white", edgecolor=c, linewidth=1.2, zorder=3)
            ax.text(r[k] + 0.025, y, f"{r[k]:.2f}", fontsize=6.5, color=INK, va="center")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-0.12, 0.66)
        ax.set_title(title, loc="left", fontsize=7)
        ax.set_xlabel("skill (1 - MAE / MAE of reference); bar from q05")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, df["Setting"])
    for t in axes[0].get_yticklabels():
        if "test" in t.get_text():
            t.set_fontweight("bold")
    fig.text(0.01, -0.04, "Filled marker = gate passed as pre-registered, hollow = failed. k = 5 s after the trigger (1 s data) "
             "or 10 s (10-s data); forecast window H = 60 s.", fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_early_detection")
    out = df.copy()
    for c in ["E1", "F1", "E2", "F2"]:
        out[c] = out[c].map({True: "pass", False: "fail"})
    write_table("tab_early_detection", out,
                "Early ramp detection: seconds after a site ramp starts, forecast the rest of the minute. E1/F1 skill with "
                "day-block bootstrap q05; E2 = AUC of 'ramp continues'; F2 = AUC gain over the jump size alone. "
                "The MIT test month was opened once (nb 44).",
                {"E1 skill": "{:.3f}", "E1 q05": "{:.3f}", "F1 skill vs best baseline": "{:.3f}", "F1 q05": "{:.3f}",
                 "E2 AUC": "{:.3f}", "F2 AUC gain": "{:.3f}"})


# ---------------------------------------------------------------- 3. skill vs seconds after the trigger
def lead_time():
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    s1 = pd.read_csv(REP / "early_ramps/skill.csv").query("H_s == 60")
    m10 = pd.read_csv(REP / "early_mit10/skill.csv").query("H_s == 60")
    su = pd.read_csv(REP / "summit_early/skill.csv").query("H_s == 60 and series == 'ac'")
    lines = [("MIT 1 s", s1["k_s"], s1["skill_lgb_site"], s1["skill_q05"], "-"),
             ("MIT 10 s", m10["k_s"], m10["skill_lgb"], m10["E_q05"], (0, (4, 2))),
             ("Summit 10 s", su["k_s"], su["skill_lgb"], su["E_q05"], "-")]
    for lab, k, s, q, ls in lines:
        c, mk = SITE[site_of(lab)]
        ax.fill_between(k, q, s, color=c, alpha=0.12, lw=0)
        ax.plot(k, s, ls=ls, marker=mk, ms=4.5, color=c, mec="white", mew=0.6)
        ax.text(k.iloc[-1] * 1.18, s.iloc[-1], lab, color=INK, fontsize=6.5, va="center")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 30, 60], ["1", "5", "10", "30", "60"])
    ax.set_xlim(0.8, 120)
    ax.set_xlabel("seconds after the trigger (k)")
    ax.set_ylabel("E1 skill vs 'no further change'")
    ax.set_title("Validation weeks, H = 60 s; band = q05 to estimate", loc="left", fontsize=7)
    save(fig, "fig_lead_time")


# ---------------------------------------------------------------- 4. gate forest plot (all bootstrap criteria)
def gate_forest():
    g = load("gate_table/gate_table.json")
    rows = [r for r in g["family"] if r["q05"] is not None]
    rows += [{"id": f"nb {c['notebook']}", "site": c["site"], "criterion": c["criterion"], "estimate": c["estimate"],
              "q05": c["q05"], "decision": "pass" if c["pass"] else "fail", "survives_holm": c["pass"],
              "confirm": True} for c in g["confirmation"]]
    fig, ax = plt.subplots(figsize=(DOUBLE, 0.2 * len(rows) + 0.8))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        c, mk = SITE[site_of(r["site"])]
        undec = r["decision"] == "not decidable"
        ax.plot([r["q05"], r["estimate"]], [y, y], color=c, lw=1.4, ls=(0, (2, 1.5)) if undec else "-")
        filled = r["decision"] == "pass"
        ax.scatter(r["estimate"], y, s=26, marker=mk, color=c if filled else "white", edgecolor=c, lw=1.1, zorder=3)
        need = {"T19": "fails: needs >= 0.10", "T20": "fails: needs >= 0.05"}.get(r["id"])
        note = need or "test month" if r.get("confirm") or need else ("not decidable" if undec else
                                                      "pass, not after Holm" if filled and not r["survives_holm"] else "")
        if note:
            ax.text((r["estimate"] if need else max(r["estimate"], 0)) + 0.015, y, note, fontsize=6, color=INK2, va="center")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(ys, [f"{r['id']}  {r['site']}: {r['criterion']}" for r in rows], fontsize=6.5)
    ax.set_xlabel("effect (skill or AUC gain); bar from day-block bootstrap q05 to estimate")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Pre-registered gates with a bootstrap bound. Filled = passed as run; Holm over the family of "
                 f"{g['n_tests']} tests;\ntest-month rows are single confirmations (not in the family).",
                 loc="left", fontsize=7)
    save(fig, "fig_gate_forest")
    fam = pd.DataFrame(g["family"])[["id", "notebook", "site", "criterion", "estimate", "q05", "p_raw", "p_holm",
                                     "decision", "survives_holm"]]
    fam["survives_holm"] = fam["survives_holm"].map({True: "yes", False: "no"})
    fam.columns = ["ID", "nb", "Site", "Criterion", "Estimate", "q05", "p raw", "p Holm", "Decision", "Holm"]
    write_table("tab_gates", fam, "All inferential gates of the ramp-predictability line, corrected together (Holm). "
                "Rules fixed before computing; one-sided tests of effect > 0.",
                {"Estimate": "{:.3f}", "q05": "{:.3f}", "p raw": "{:.2g}", "p Holm": "{:.2g}"})


# ---------------------------------------------------------------- 5. site rule: job-end gain vs ramp concentration
def site_rule():
    u = pd.read_csv(REP / "site_rule_joint/joint_units.csv")
    j = load("site_rule_joint/joint_gate.json")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.4))
    for s, d in u.groupby("site"):
        c, mk = SITE[s]
        ax.scatter(d["X1_top5_down"], d["gain"], s=30, marker=mk, color=c, edgecolor="white", lw=0.6, zorder=3)
        ax.text(d["X1_top5_down"].mean(), d["gain"].min() - 0.008, s, color=INK, fontsize=7, ha="center", va="top")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(u["gain"].min() - 0.025, u["gain"].max() + 0.012)
    ax.set_xlabel("share of down-ramp power from the top-5 jobs")
    ax.set_ylabel("AUC gain from job-end features (h = 15 min)")
    ax.set_title(f"{j['n_units']} site-months. Spearman rho {j['R1_rho_X1_gain']:.2f} across sites\n"
                 f"(permutation p {j['R1_perm_p_one_sided_neg']:.3f}; not after Holm), {j['R2_rho_within_site']:.2f} within sites", loc="left", fontsize=7)
    save(fig, "fig_site_rule")


# ---------------------------------------------------------------- 6. site table (every value from a committed file)
def site_table():
    """Three sites side by side. Sources per row are listed in SITE_NOTES (also written under the .md table)."""
    mit, pm, su = load("../data/processed/model_dataset_meta.json"), load("pm100/pm100_summary.json"), \
        load("summit/summit_summary.json")
    eda = load("eda_full_summary_v2.json")["split_mean_kW"]
    drift = pd.read_csv(REP / "pm100_test/drift.csv").set_index("split")["site_kW_mean"]
    seg = pd.read_csv(REP / "summit_reduction/segments.csv").set_index("segment")
    days = pd.read_csv(REP / "summit_reduction/days.csv")
    su_val = days[(days.day >= 20210801) & (days.day <= 20210816)].site_MW.mean()  # validation days used (nb 39 note)
    sp, pmm, sm = mit["split"], pm["meta"], su["meta"]
    thr = lambda m: m["thresholds"]["5"]["rel_p95"]  # noqa: E731
    rows = [
        ("Operator / system", "MIT Lincoln Laboratory, TX-GAIA (MIT Supercloud)", "CINECA, Marconi100",
         "OLCF / ORNL, Summit (ClusterWise release)"),
        ("Hardware in the series", "448 NVIDIA V100 GPUs",
         "about 980 nodes, 4 V100 each; series = jobs with exclusive nodes (mean 397 nodes)",
         "4,626 nodes, 6 V100 + 2 POWER9 each"),
        ("Power measured", "GPU board power (nvidia-smi), summed over all GPUs",
         "per-job node power (incl. CPU and memory), summed over jobs", "node AC input (2 supplies), summed over nodes"),
        ("Period used", "1 min: 2021-03-04 to 2021-09-30; 1 s: 2021-02-01 to 2021-10-01",
         "2020-05-05 to 2020-10-13", "5 months: 2020-01, 2020-08, 2021-02, 2021-08, 2022-01"),
        ("Resolution used", "1 min (forecasts, ramp atlas); 1 s and 10 s (early detection)",
         "20 s raw, 1 min analysis", "10 s (early detection, swings); 1 min (ramp atlas)"),
        ("Train / validation / test",
         f"train to {sp['val_start']}, validation to {sp['test_start']}, test to 2021-09-30 (70/15/15 by minute)",
         f"train to {pmm['val_start'][:16]}, validation to {pmm['test_start'][:16]}, test to the end",
         f"train 2020-01, 2020-08, 2021-02; validation {sm['val_start'][:10]} to 2021-08-16; test 2022-01 (kept closed)"),
        ("Valid minutes", f"{mit['counts']['valid']:,}", f"{pmm['valid_minutes']:,}",
         f"{sm['valid_minutes']:,} (train + validation)"),
        ("Mean site power, train / val / test",
         f"{eda['train']:.1f} / {eda['val']:.1f} / {eda['test']:.1f} kW",
         f"{drift['train']:.0f} / {drift['val']:.0f} / {drift['test']:.0f} kW",
         f"{seg.loc[202001, 'site_MW']:.2f}, {seg.loc[202008, 'site_MW']:.2f}, {seg.loc[202102, 'site_MW']:.2f} / "
         f"{su_val:.2f} / n/a MW"),
        ("Ramp threshold, h = 5 min (train p95 of abs(dP) / L24)", f"{100 * mit['thresholds']['5']['rel_p95']:.1f} %",
         f"{100 * thr(pmm):.1f} %", f"{100 * thr(sm):.1f} %"),
        ("Jobs", "98,177 GPU jobs in the release", f"{pm['jobs_used']:,} jobs used",
         f"{su['jobs']:,} jobs (train + validation)"),
        ("Job information", "Slurm log: submit, start, end, time limit, state, GPUs, user",
         "job table: submit, start, end, time limit, state, nodes, GPUs, user",
         "allocation id, job begin and end only"),
        ("Licence", "CC BY-NC-ND 4.0", "CC BY 4.0", "CC BY 4.0"),
        ("Source", "Samsi et al., IEEE HPEC 2021, doi:10.1109/HPEC49654.2021.9622850",
         "Antici et al. 2023, Zenodo doi:10.5281/zenodo.8129257",
         "Hugging Face MachaParfait/ClusterWise, doi:10.57967/hf/9384"),
    ]
    df = pd.DataFrame(rows, columns=["Item", "MIT Supercloud", "PM100", "OLCF Summit"])
    write_table("tab_sites", df,
                "The three sites. Times are the file clocks (MIT: New York wall clock). Mean power: MIT = GPU power; "
                "PM100 = node power of exclusive jobs; Summit = node AC power, train given per month segment. "
                "n/a: the Summit test month (2022-01) is still closed.",
                {}, align="p{2.6cm}p{4.2cm}p{4.2cm}p{4.2cm}")
    with open(TAB / "tab_sites.md", "a") as f:
        f.write("\n" + SITE_NOTES)


SITE_NOTES = """Sources (all committed):
- MIT: `data/processed/model_dataset_meta.json` (split, valid minutes, thresholds), `reports/eda_full_summary_v2.json`
  (mean power per split), `reports/second_full/second_full_summary.json` (1-s period 2021-02-01 to 2021-08-30),
  `reports/early_test_dl/early_test/early_test_summary.json` (1-s test month to 2021-10-01), `docs/DATASETS.md`
  (448 V100, job fields, licence), `data/raw/README.md` (98,177 GPU jobs, citation).
- PM100: `reports/pm100/pm100_summary.json` (split, valid minutes, thresholds, jobs used),
  `reports/pm100_test/drift.csv` (mean power per split), `docs/DATASETS.md` (nodes, period, fields, licence).
- Summit: `reports/summit/summit_summary.json` (validation start, valid minutes, thresholds, jobs),
  `reports/summit_reduction/segments.csv` (train segment means), `reports/summit_reduction/days.csv` (validation
  2021-08-01 to 08-16 mean; later August days have only part of the machine reporting),
  `project-archive/03-plans/summit-clusterwise.md` (split, validation cut), `docs/DATASETS.md` (hardware, licence).
n/a: Summit test-month mean power - the test month 2022-01 is reduced but not opened; its value is not read here.
"""


# ---------------------------------------------------------------- 7. full metric table, every model, Sept test month
def all_metrics():
    a = pd.read_csv(REP / "meeting_2026_12/accuracy_by_model.csv")
    grp = lambda m: 0 if m == "lightgbm_cov" else 1 if m == "lightgbm" else 3 if m == "persistence" else 2  # noqa: E731
    a = a.assign(g=a.model.map(grp)).sort_values(["h", "g", "MAE"])
    out = pd.DataFrame({"h (min)": a.h, "Model": a.label, "Seeds": a.seeds, "MAE (kW)": a.MAE, "RMSE (kW)": a.RMSE,
                        "MAPE (%)": a.MAPE_pct, "R2": a.R2, "Ramp MAE (kW)": a.MAE_ramp,
                        "Normal MAE (kW)": a.MAE_normal, "Ramp / normal": a.ramp_to_normal})
    n = a.groupby("h")[["n", "n_ramp"]].first()
    sizes = "; ".join(f"h = {h} min: {r.n:,} minutes, {r.n_ramp:,} ramp minutes" for h, r in n.iterrows())
    write_table("tab_all_metrics", out,
                "All models on the MIT September test month, same minutes for every model (" + sizes + "). "
                "Ramp minutes: |P(t+h) - P(t)| / L24 above the train p95. Multi-seed models: losses averaged over "
                "seeds. [1] Yao et al., arXiv 2611.08929 (their code); [2] Mughees et al., IEEE PES GM 2025, arXiv "
                "2503.07756; [3] AlShaikh Saleh et al., arXiv 2605.04074 (baselines of PI-DLinear).",
                {"MAE (kW)": "{:.3f}", "RMSE (kW)": "{:.3f}", "MAPE (%)": "{:.2f}", "R2": "{:.4f}",
                 "Ramp MAE (kW)": "{:.3f}", "Normal MAE (kW)": "{:.3f}", "Ramp / normal": "{:.2f}"},
                align="rlrrrrrrrr")


# ---------------------------------------------------------------- 8. forecast vs actual + data overview (local files)
PREDS, MIT_DS = REP / "week4/test_predictions.parquet", ROOT / "data/processed/model_dataset.parquet"
WIN_MIN = 360   # 6-hour window
_cache = {}


def truth_sept():
    """Real 1-min power of the test month indexed by the TARGET minute (origin + 60 s; New York wall clock)."""
    if "truth" not in _cache:
        t = pd.read_parquet(PREDS, columns=["model", "seed", "h", "minute_epoch", "y"],
                            filters=[("model", "==", "persistence"), ("seed", "==", 0), ("h", "==", 1)])
        s = pd.Series(t.y.values, index=t.minute_epoch.values + 60).sort_index()
        _cache["truth"] = s.reindex(range(s.index[0], s.index[-1] + 60, 60))
    return _cache["truth"]


def ramp_window():
    """Fixed rule: the 6 h (360 consecutive target minutes, all present) with the largest sum of |P(t) - P(t-1)|."""
    if "win" not in _cache:
        p = truth_sept()
        roll = p.diff().abs().rolling(WIN_MIN, min_periods=WIN_MIN).sum()
        end = int(roll.idxmax())
        _cache["win"] = (end - 60 * (WIN_MIN - 1), end, float(roll.max()))
    return _cache["win"]


def ts(epoch):
    return pd.to_datetime(epoch, unit="s")   # epochs are New York wall clock written as UTC seconds


def forecast_vs_actual():
    acc = pd.read_csv(REP / "meeting_2026_12/accuracy_by_model.csv")
    comp = acc[acc.label.str.contains(r"\[[123]\]")]
    best = comp.loc[comp.groupby("h").MAE.idxmin()].set_index("h")[["model", "label"]]
    t0, t1, tot = ramp_window()
    truth = truth_sept().loc[t0:t1]
    fig, axes = plt.subplots(3, 1, figsize=(DOUBLE, 5.0), sharex=True)
    for ax, h in zip(axes, (1, 5, 15)):
        series = [("lightgbm_cov", "Ours: LightGBM + scheduler", OURS, "-", 1.1),
                  ("lightgbm", "Ours without scheduler", OURS_LIGHT, (0, (3, 1.5)), 1.0),
                  (best.loc[h, "model"], "Best competitor of [1]-[3] (named in each title)", COMP_INK, "-", 0.9)]
        ax.plot(ts(truth.index), truth.values, color=INK, lw=1.6, alpha=0.35, label="Real power", zorder=1)
        maes = []
        for m, lab, c, ls, lw in series:
            src = (REP / f"competitor_repro/preds_sept/{m}.parquet") if m in ("qtcn", "qlgbm_rel") else PREDS
            d = pd.read_parquet(src, columns=["model", "h", "minute_epoch", "yhat"],
                                filters=[("model", "==", m), ("h", "==", h)])
            f = d.groupby("minute_epoch").yhat.mean()   # seed mean
            f.index = f.index + 60 * h                  # origin -> target minute
            f = f.loc[t0:t1]
            ax.plot(ts(f.index), f.values, color=c, ls=ls, lw=lw, label=lab, zorder=3 if m == "lightgbm_cov" else 2)
            e = (f - truth.reindex(f.index)).abs().mean()
            maes.append(f"{'ours' if m == 'lightgbm_cov' else 'ours without scheduler' if m == 'lightgbm' else best.loc[h, 'label']} {e:.2f}")
        ax.set_title(f"{h}-min horizon. MAE in this window (kW): " + ", ".join(maes), loc="left", fontsize=6.8)
        ax.set_ylabel("power (kW)")
    axes[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.22), fontsize=6.8, handlelength=2.2)
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    axes[-1].set_xlabel(f"{ts(t0):%Y-%m-%d}, New York local time. Forecasts drawn at their target minute "
                        "(origin + h); seed means.")
    fig.text(0.01, -0.035, f"Window rule (fixed before plotting): the 6 h of the September test month with the "
             f"largest sum of 1-min |dP| ({tot:.0f} kW), {ts(t0):%Y-%m-%d %H:%M} to {ts(t1):%H:%M}.",
             fontsize=6.5, color=INK2)
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_forecast_vs_actual")


def data_overview():
    """MIT 1-min site power over the whole window with the split, and one day with the h = 5 ramp minutes marked."""
    meta = load("../data/processed/model_dataset_meta.json")["split"]
    d = pd.read_parquet(MIT_DS, columns=["minute_epoch", "P_kW", "valid", "ramp_h5"])
    p = d.P_kW.where(d.valid)
    x = ts(d.minute_epoch)
    fig, (a, b) = plt.subplots(2, 1, figsize=(DOUBLE, 3.9), gridspec_kw={"height_ratios": [1.15, 1]})
    a.plot(x, p, color=OURS, lw=0.25, rasterized=True)
    hourly = pd.Series(p.values, index=x).resample("1D").mean()
    a.plot(hourly.index + pd.Timedelta("12h"), hourly.values, color=INK, lw=0.9, label="daily mean")
    bounds = [x.iloc[0], pd.Timestamp(meta["val_start"]), pd.Timestamp(meta["test_start"]), x.iloc[-1]]
    top = p.max() * 1.07
    for (s, e), lab, shade in zip(zip(bounds[:-1], bounds[1:]), ["train", "validation", "test"],
                                  [None, "#f2f2f2", "#e6e6e6"]):
        if shade:
            a.axvspan(s, e, color=shade, lw=0, zorder=0)
        a.text(s + (e - s) / 2, top, lab, ha="center", va="bottom", fontsize=7, color=INK2)
    a.set_ylim(0, top * 1.08)
    a.set_xlim(bounds[0], bounds[-1])
    a.set_ylabel("GPU power (kW)")
    a.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    a.set_title("MIT Supercloud, 1-min site GPU power (valid minutes), 2021-03-04 to 2021-09-30; gaps = invalid "
                "minutes (outages, maintenance)", loc="left", fontsize=7)
    t0, t1, _ = ramp_window()
    day = ts(t0).normalize()
    m = (x >= day) & (x < day + pd.Timedelta("1D"))
    b.plot(x[m], p[m], color=OURS, lw=0.8)
    r = m & d.ramp_h5.eq(1) & p.notna()
    b.scatter(x[r], p[r], s=5, color=INK, zorder=3, lw=0, label="ramp origin (h = 5 min)")
    b.axvspan(ts(t0), ts(t1), color="#efefef", lw=0, zorder=0)
    b.text(ts(t0) + (ts(t1) - ts(t0)) / 2, p[m].max() * 1.02, "window of Fig. forecast vs actual", ha="center",
           va="bottom", fontsize=6.5, color=INK2)
    b.set_ylim(p[m].min() * 0.95, p[m].max() * 1.09)
    b.set_xlim(day, day + pd.Timedelta("1D"))
    b.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    b.set_ylabel("GPU power (kW)")
    b.set_xlabel(f"{day:%Y-%m-%d} (test month), New York local time")
    b.legend(loc="lower left", handletextpad=0.2)
    b.set_title(f"One day: {int(r.sum())} minutes t with |P(t+5) - P(t)| / L24(t) above the train p95 "
                f"({100 * load('../data/processed/model_dataset_meta.json')['thresholds']['5']['rel_p95']:.1f} %)",
                loc="left", fontsize=7)
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig_data_overview")


# ---------------------------------------------------------------- GenAI node profiles (spec 03-plans/genai-ramps.md)
# One H100 node, controlled benchmark runs (Vercellino et al., arXiv 2604.07345, CC BY 4.0). "GenAI node" gets its
# own colour + marker. Validator (dataviz, light): MIT / PM100 / Summit / GenAI adjacent pairs pass (CVD ΔE 11.8);
# all-pairs GenAI yellow vs PM100 orange is only ΔE 12.4 (normal vision) -> never draw both in one figure.
GENAI = ("#f2a600", "D")
GENAI_TYPES = {"Training": "-", "Inference offline": (0, (1, 1.2)), "Inference online finite": (0, (4, 1.5)),
               "Inference online rate": (0, (6, 1.5, 1, 1.5))}


def genai_resolution():
    r = pd.read_csv(REP / "genai_ramps/resolution_kept.csv")
    c, mk = GENAI
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3))
    panels = [("share_kept", "a  Spec metric: p99 |ΔP| of neighbours\nat step s / p99 at the native step"),
              ("share_kept_same_lag_posthoc", "b  Post hoc: same lag s, block\nmeans / instantaneous samples"),
              ("share_triggers_seen", "c  Native-step triggers still\nseen after averaging (same θ)")]
    dy = {"share_kept": {"Inference offline": 0.5, "Inference online rate": -0.5},   # label nudges (points)
          "share_kept_same_lag_posthoc": {"Inference offline": -2.5, "Inference online finite": 1.2},
          "share_triggers_seen": {}}
    for ax, (col, title) in zip(axes, panels):
        for t, ls in GENAI_TYPES.items():
            d = r[(r.run_type == t) & r[col].notna()]
            if d.empty:
                continue
            ax.plot(d.step_s, d[col], color=c, ls=ls, lw=1.3, marker=mk, ms=3.5, mfc=c, mec="white", mew=0.4)
            lab = t.replace("Inference ", "Inf. ")
            if col == "share_triggers_seen":   # labels at the 1-s point, values at both ends
                ax.annotate(f"{lab}: {d[col].iloc[0]:.2f}", (d.step_s.iloc[0], d[col].iloc[0]), xytext=(5, 0),
                            textcoords="offset points", fontsize=6, va="center")
                continue
            ax.annotate(lab, (d.step_s.iloc[-1], d[col].iloc[-1]), xytext=(4, dy[col].get(t, 0) * 4),
                        textcoords="offset points", fontsize=6, color=INK, va="center")
        ax.set_xscale("log")
        ax.set_xlabel("averaging step s (s)")
        ax.set_title(title, loc="left", fontsize=7)
    for ax in axes[:2]:
        ax.set_xticks([0.1, 1, 10, 60], ["0.1", "1", "10", "60"])
        ax.set_xlim(0.08, 500)
    axes[0].axhline(1, color=INK2, lw=0.8, ls=(0, (3, 2)))
    axes[0].set_ylabel("ratio")
    axes[1].set_ylim(0, 1.08)
    axes[2].set_xticks([1, 10], ["1", "10"])
    axes[2].set_xlim(0.7, 25)
    axes[2].set_ylim(-0.06, 1.12)
    axes[2].annotate("both: 0.00 / 0.01 at 10 s", (10, 0.0), xytext=(-4, 8), textcoords="offset points", fontsize=6,
                     ha="right")
    fig.text(0.01, -0.09, "Single node, controlled benchmark runs, H100 (NLR GenAI profiles, Vercellino et al., arXiv "
             "2604.07345, CC BY 4.0). Native step 0.2 s (training) or\n0.1 s (inference); run edges (10 s) excluded. "
             "Panel c: only training and online-rate runs are long enough for triggers (onset needs 60 s before\n"
             "and 70 s after). Missing points: fewer than 100 pairs (60 s in short runs).", fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_genai_resolution")


def genai_ramps():
    b = pd.read_csv(REP / "genai_ramps/ramps_by_type.csv")
    lc = pd.read_csv(REP / "genai_ramps/load_curve.csv")
    c, mk = GENAI
    mc, mm = SITE["MIT"]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 3.9))
    (a1, a2), (a3, a4) = axes
    rows = [("Training", "GenAI node: training"), ("Inference online rate", "GenAI node: inference online rate"),
            ("Inference offline", "GenAI node: inference offline"),
            ("Inference online finite", "GenAI node: inference online finite"), ("MIT site (1 s)", "MIT site, 1 s (nb 38)")]
    ys = list(range(len(rows)))[::-1]
    for y, (t, lab) in zip(ys, rows):
        mit = t.startswith("MIT")
        d = b[(b.run_type == t) & (b.theta_kind == ("nb38 train q99" if mit else "MIT 0.125"))].iloc[0]
        col, m = (mc, mm) if mit else (c, mk)
        if d.n_triggers == 0:
            for ax in (a1, a2):
                ax.text(0.02, y, "no eligible onset (runs < 130 s)", fontsize=6.5, color=INK2, va="center",
                        transform=ax.get_yaxis_transform())
            continue
        a1.scatter(d.d5_mean, y, s=30, marker=m, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        a1.text(d.d5_mean + 0.012, y, f"{d.d5_mean:.2f}  (n = {int(d.n_triggers)}, {d.rate_per_h:.1f} / h)",
                fontsize=6.5, va="center")
        a2.scatter(d.not_continue_share, y, s=30, marker=m, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        a2.text(d.not_continue_share - 0.02, y + 0.28, f"{d.not_continue_share:.2f}", fontsize=6.5, va="bottom", ha="center")
        if pd.notna(d.revert_share):
            a2.scatter(d.revert_share, y, s=30, marker=m, color="white", edgecolor=col, linewidth=1.1, zorder=3)
            a2.text(d.revert_share, y - 0.3, f"{d.revert_share:.2f}", fontsize=6.5, va="top", ha="center")
    for ax in (a1, a2):
        ax.set_yticks(ys, [lab for _, lab in rows])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.grid(axis="y", visible=False)
    a2.set_yticklabels([])
    a1.set_xlim(0, 0.42)
    a1.set_xlabel("mean jump at the trigger |P(t) - P(t-5 s)| / run mean power")
    a1.set_title("a  Trigger size at θ = 0.125 (MIT: its nb 38 bar, 0.123)", loc="left", fontsize=7)
    a2.set_xlim(0, 1.05)
    a2.set_xlabel("share of triggers within 60 s")
    a2.set_title("b  Filled: not continuing (nb 38 definition)\nHollow: revert (spec; "
                 "not in the MIT aggregates)", loc="left", fontsize=7)
    for ax, t, xl in ((a3, ["Inference offline"], "batch size (offline, Llama-3-70B)"),
                      (a4, ["Inference online finite", "Inference online rate"], "request rate (req/s, vLLM)")):
        for tt in t:
            runs = lc[(lc.run_type == tt) & (lc.row == "run")]
            med = lc[(lc.run_type == tt) & (lc.row == "median")]
            ax.scatter(runs.x, runs.mean_W / 1000, s=3, color=c, alpha=0.25, lw=0, zorder=2)
            groups = med.groupby("max_output_tokens") if tt == "Inference offline" else [(None, med)]
            for tok, g in groups:
                g = g.sort_values("x")
                ls = GENAI_TYPES[tt] if tok is None else ("-" if tok == 1024 else (0, (1, 1.2)))
                name = (f"median, {int(tok)} output tokens" if tok is not None else "median, " + tt.split("online ")[1]
                        + (" (2 runs / rate)" if tt.endswith("rate") else " (54 runs / rate)"))
                ax.plot(g.x, g.mean_W / 1000, color=INK, lw=1.0, ls=ls, label=name, zorder=3)
        ax.set_xlabel(xl)
        ax.set_ylabel("run mean power (kW)")
        ax.legend(loc="lower right", handlelength=2.4)
    a4.set_xscale("log")
    a3.set_title("c  Inference load curve: one dot per run, line = median per setting", loc="left", fontsize=7)
    a4.set_title("d  Online inference: power vs request rate", loc="left", fontsize=7)
    fig.text(0.01, -0.07, "GenAI node: single node, controlled benchmark runs, H100 (NLR GenAI profiles, Vercellino et al., "
             "arXiv 2604.07345, CC BY 4.0), 0.2-s (training) or 0.1-s steps.\nMIT: committed nb 38 aggregates, validation "
             "period, site 1-s series. Revert: R60 against the jump and at least half its size.\nTrigger: first crossing, 60-s refractory; per-run mean and peak power agree with "
             "metadata.csv (max rel. error < 1e-15).", fontsize=6.5, color=INK2)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "fig_genai_ramps")


if __name__ == "__main__":
    import sys
    fns = (forecast_accuracy, all_models, early_detection, lead_time, gate_forest, site_rule,
           site_table, all_metrics, forecast_vs_actual, data_overview, genai_resolution, genai_ramps)
    for f in fns:
        if len(sys.argv) > 1 and f.__name__ not in sys.argv[1:]:   # optional: run only the named figures
            continue
        f()
        print("done", f.__name__)
    print("->", OUT.relative_to(ROOT))
