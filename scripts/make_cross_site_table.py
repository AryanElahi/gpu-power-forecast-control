"""make_cross_site_table.py: one cross-site summary of the ramp-predictability line (MIT, PM100, Summit).

    python scripts/make_cross_site_table.py

Reads only committed files: reports/gate_table/gate_table.json (decisions, Holm), the per-site summary JSONs that
scripts/gate_table.py points to (paths taken from its FAMILY / THRESH / CONFIRM lists), and the committed ramp-atlas
share tables (reports/ramp_atlas/atlas_shares.csv, reports/pm100/pm100_atlas_shares.csv,
reports/summit/summit_atlas_shares.csv) for the scheduler-knowable share, which has no gate. No data are read.
Writes reports/cross_site/cross_site_summary.{md,csv}.

Status per cell: pass / fail (gate fixed before the run; inferential rows as decided in the gate table, with the Holm
result noted), "not decidable" (Summit bounds disagree), "not testable" (the site's data cannot answer the question),
"not run", or "descriptive" (no gate).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
OUT = REP / "cross_site"
sys.path.insert(0, str(ROOT / "scripts"))
import gate_table as GT  # noqa: E402  (only its source lists are used; nothing is recomputed)

SITES = ("MIT", "PM100", "Summit")
ATLAS = {"MIT": "ramp_atlas/atlas_shares.csv", "PM100": "pm100/pm100_atlas_shares.csv",
         "Summit": "summit/summit_atlas_shares.csv"}


def gate_json():
    return json.loads((REP / "gate_table" / "gate_table.json").read_text())


def src_family(tid):
    return next("reports/" + r[4] for r in GT.FAMILY if r[0] == tid)


def src_thresh(nb, crit):
    return next("reports/" + r[3] for r in GT.THRESH if r[0] == nb and r[2] == crit)


def src_confirm(nb, crit):
    return next("reports/" + r[3] for r in GT.CONFIRM if r[0] == nb and r[2] == crit)


def f3(x):
    return f"{x:.3f}"


def atlas_share(site, h=5):
    rows = list(csv.DictReader((REP / ATLAS[site]).open()))
    r = next(r for r in rows if r["split"] == "train+val" and r["direction"] == "both" and r["group"] == "all_ramps"
             and int(r["h"]) == h)
    return float(r["bucket_knowable_at_t"])


def build():
    G = gate_json()
    fam = {r["id"]: r for r in G["family"]}
    thr = {(r["notebook"], r["criterion"]): r for r in G["thresholds"]}
    con = {(r["notebook"], r["criterion"]): r for r in G["confirmation"]}

    def famcell(tid):
        r = fam[tid]
        val = f"{f3(r['estimate'])} (q05 {f3(r['q05'])})" if r["q05"] is not None else f3(r["estimate"])
        if r["estimate_reuse"] is not None:
            val += f"; reuse bound {f3(r['estimate_reuse'])}"
        note = f"{tid}, Holm p {r['p_holm']:.3g}" + (", survives Holm" if r["survives_holm"] else "")
        return {"value": val, "status": r["decision"], "source": src_family(tid), "note": note}

    def thrcell(nb, crit, bar):
        r = thr[(nb, crit)]
        return {"value": f3(r["value"]), "status": "pass" if r["pass"] else "fail", "source": src_thresh(nb, crit),
                "note": f"nb {nb}, bar {bar}"}

    def na(status, note):
        return {"value": "–", "status": status, "source": "", "note": note}

    rows = []
    # 1 scheduler-knowable share (ramp atlas, h = 5, train + val, all ramps; descriptive, no gate)
    rows.append(("Share of ramp power knowable from the scheduler at t (h = 5 min)",
                 {s: {"value": f3(atlas_share(s)), "status": "descriptive",
                      "source": "reports/" + ATLAS[s], "note": "atlas, train+val, all ramps; minority at every site"}
                  for s in SITES}))
    # 2 concentration
    rows.append(("Ramp concentration: top-5 jobs' share of abs(dP) (G1, bar >= 0.60)",
                 {"MIT": thrcell("30", "G1 top-5 job share of ramps", ">= 0.60"),
                  "PM100": thrcell("30-PM100", "G1 top-5 job share of ramps", ">= 0.60"),
                  "Summit": thrcell("40", "G1 top-5 job share of ramps", ">= 0.60")}))
    # 3 per-job telemetry
    rows.append(("Per-job telemetry: AUC gain over site features (G3)",
                 {"MIT": famcell("T1"), "PM100": famcell("T2"), "Summit": famcell("T10")}))
    # 4 job ends
    rows.append(("Job-end prediction: down-ramp AUC gain at 15 min (P1)",
                 {"MIT": famcell("T4"), "PM100": famcell("T3"), "Summit": famcell("T11")}))
    # 5 second-scale swings
    rows.append(("Second-scale swings hidden by minute data (S1 ratio, bar > 1)",
                 {"MIT": dict(thrcell("37", "S1 swing / minute-change ratio", "> 1 (1-s data, 31 weeks)"), note="nb 37, bar > 1 (1-s data, 31 weeks); swings exist, but their AUC gain at 10 s (T6, S3) fails"),
                  "PM100": na("not testable", "power sampled every 20 s; no 1-s or 10-s series"),
                  "Summit": thrcell("40", "S1 10-s swing ratio", "> 1 (10-s data)")}))
    # 6 early detection
    def early(e_id, f_id, res):
        e, f = fam[e_id], fam[f_id]
        status = "pass" if e["decision"] == "pass" and f["decision"] == "pass" else "fail"
        return {"value": f"E1 {f3(e['estimate'])} / F1 {f3(f['estimate'])}", "status": status,
                "source": src_family(e_id), "note": f"{res}; {e_id} / {f_id}; q05 {f3(e['q05'])} / {f3(f['q05'])}"}
    mit = early("T8", "T9", "1-s data (nb 38 / 38b)")
    mit10 = early("T15", "T16", "10-s data (nb 42b)")
    mit["value"] += f"; at 10 s: {mit10['value']}"
    mit["note"] += f"; also passes at 10 s ({mit10['note']})"
    rows.append(("Early ramp detection: E1 skill vs 'no further change' / F1 skill vs best baseline",
                 {"MIT": mit,
                  "PM100": na("not testable", "power sampled every 20 s: the first seconds of a ramp are not observed"),
                  "Summit": early("T13", "T14", "10-s data (nb 42)")}))
    # 7 test month
    c44e, c44f = con[("44", "E1 early skill vs R = 0")], con[("44", "F1 skill vs best baseline")]
    c35 = con[("35", "P1 job-end AUC gain (h15)")]
    rows.append(("Confirmation on an untouched test month (opened once)",
                 {"MIT": {"value": f"early detection E1 {f3(c44e['estimate'])} / F1 {f3(c44f['estimate'])}",
                          "status": "pass" if c44e["pass"] and c44f["pass"] else "fail",
                          "source": src_confirm("44", "E1 early skill vs R = 0"),
                          "note": f"nb 44, q05 {f3(c44e['q05'])} / {f3(c44f['q05'])}"},
                  "PM100": {"value": f"job-end P1 {f3(c35['estimate'])}", "status": "pass" if c35["pass"] else "fail",
                            "source": src_confirm("35", "P1 job-end AUC gain (h15)"),
                            "note": f"nb 35, q05 {f3(c35['q05'])} (job ends, not early detection)"},
                  "Summit": na("not run", "no test month opened: no inferential gate passed at Summit on validation")}))
    return rows, G


def write(rows, G):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "cross_site_summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["question", "site", "value", "status", "source", "note"])
        for q, cells in rows:
            for s in SITES:
                c = cells[s]
                w.writerow([q, s, c["value"], c["status"], c["source"], c["note"]])
    L = ["# Cross-site summary: what holds at MIT, PM100 and Summit", "",
         "Built by `scripts/make_cross_site_table.py` from committed summary files only (gate table + per-site "
         "summaries; no data). Decisions as fixed before each run (`project-archive/03-plans/gate-table.md`); "
         f"inferential rows use the gate-table decision, Holm over {G['n_tests']} criteria is noted. Validation "
         "months unless stated.", "",
         "**Plain reading: early ramp detection passes only at MIT** (1-s and 10-s data, and on the untouched MIT test "
         "month). It fails at Summit (10-s data) and cannot be tested at PM100 (20-s samples). Job-end prediction "
         "helps only at PM100. At no site is most ramp power knowable from the scheduler, concentrated in a few jobs, "
         "or improved by per-job telemetry.", "",
         "| question | MIT | PM100 | Summit |", "|---|---|---|---|"]
    for q, cells in rows:
        L.append(f"| {q} | " + " | ".join(f"{cells[s]['value']} — **{cells[s]['status']}**" for s in SITES) + " |")
    L += ["", "## Notes and sources", ""]
    for q, cells in rows:
        L.append(f"- **{q}**")
        for s in SITES:
            c = cells[s]
            L.append(f"  - {s}: {c['note']}" + (f" — `{c['source']}`" if c["source"] else ""))
    L += ["", "Sites: MIT Supercloud (~45 kW GPU power, 1-min and 1-s data), PM100 / CINECA Marconi100 (20-s per-job "
          "node power), OLCF Summit via ClusterWise (10-s data; per-job rows are bounded by two job-end rules, "
          "\"not decidable\" when the bounds disagree)."]
    (OUT / "cross_site_summary.md").write_text("\n".join(L) + "\n")
    return OUT / "cross_site_summary.md"


if __name__ == "__main__":
    print(write(*build()))
