"""Final paper figures and tables in one English style.

Reads only committed aggregate files in reports/ (no raw or MIT-derived series), so it runs on the Mac in seconds:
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


def write_table(name, df, caption, fmt):
    TAB.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    cell = {c: fmt.get(c, "{}") for c in cols}
    rows = [[cell[c].format(v) if pd.notna(v) else "" for c, v in zip(cols, r)] for r in df.itertuples(index=False)]
    md = [f"<!-- {caption} -->", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n")
    esc = lambda s: str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")  # noqa: E731
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" * 1 + "r" * (len(cols) - 1) + "}", r"\toprule",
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


if __name__ == "__main__":
    for f in (forecast_accuracy, early_detection, lead_time, gate_forest, site_rule):
        f()
        print("done", f.__name__)
    print("->", OUT.relative_to(ROOT))
