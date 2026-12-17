# Cross-site summary: what holds at MIT, PM100 and Summit

Built by `scripts/make_cross_site_table.py` from committed summary files only (gate table + per-site summaries; no data). Decisions as fixed before each run (`project-archive/03-plans/gate-table.md`); inferential rows use the gate-table decision, Holm over 20 criteria is noted. Validation months unless stated.

**Plain reading: early ramp detection passes only at MIT** (1-s and 10-s data, and on the untouched MIT test month). It fails at Summit (10-s data) and cannot be tested at PM100 (20-s samples). Job-end prediction helps only at PM100. At no site is most ramp power knowable from the scheduler, concentrated in a few jobs, or improved by per-job telemetry.

| question | MIT | PM100 | Summit |
|---|---|---|---|
| Share of ramp power knowable from the scheduler at t (h = 5 min) | 0.104 — **descriptive** | 0.115 — **descriptive** | 0.337 — **descriptive** |
| Ramp concentration: top-5 jobs' share of abs(dP) (G1, bar >= 0.60) | 0.327 — **fail** | 0.149 — **fail** | 0.437 — **fail** |
| Per-job telemetry: AUC gain over site features (G3) | -0.029 (q05 -0.050) — **fail** | -0.012 (q05 -0.032) — **fail** | 0.027 (q05 0.010); reuse bound 0.036 — **not decidable** |
| Job-end prediction: down-ramp AUC gain at 15 min (P1) | -0.015 (q05 -0.077) — **fail** | 0.055 (q05 0.030) — **pass** | 0.010 (q05 -0.002); reuse bound 0.041 — **not decidable** |
| Second-scale swings hidden by minute data (S1 ratio, bar > 1) | 4.204 — **pass** | – — **not testable** | 1.716 — **pass** |
| Early ramp detection: E1 skill vs 'no further change' / F1 skill vs best baseline | E1 0.470 / F1 0.270; at 10 s: E1 0.343 / F1 0.334 — **pass** | – — **not testable** | E1 0.008 / F1 0.069 — **fail** |
| Confirmation on an untouched test month (opened once) | early detection E1 0.544 / F1 0.363 — **pass** | job-end P1 0.378 — **pass** | – — **not run** |

## Notes and sources

- **Share of ramp power knowable from the scheduler at t (h = 5 min)**
  - MIT: atlas, train+val, all ramps; minority at every site — `reports/ramp_atlas/atlas_shares.csv`
  - PM100: atlas, train+val, all ramps; minority at every site — `reports/pm100/pm100_atlas_shares.csv`
  - Summit: atlas, train+val, all ramps; minority at every site — `reports/summit/summit_atlas_shares.csv`
- **Ramp concentration: top-5 jobs' share of abs(dP) (G1, bar >= 0.60)**
  - MIT: nb 30, bar >= 0.60 — `reports/job_ramps/job_ramps_summary.json`
  - PM100: nb 30-PM100, bar >= 0.60 — `reports/pm100/pm100_summary.json`
  - Summit: nb 40, bar >= 0.60 — `reports/summit/summit_summary.json`
- **Per-job telemetry: AUC gain over site features (G3)**
  - MIT: T1, Holm p 1 — `reports/job_ramps/job_ramps_summary.json`
  - PM100: T2, Holm p 1 — `reports/pm100/pm100_summary.json`
  - Summit: T10, Holm p 0.0688 — `reports/summit/summit_summary.json`
- **Job-end prediction: down-ramp AUC gain at 15 min (P1)**
  - MIT: T4, Holm p 1 — `reports/mit_job_ends/job_ends_summary.json`
  - PM100: T3, Holm p 0.00302, survives Holm — `reports/pm100_job_ends/job_ends_summary.json`
  - Summit: T11, Holm p 0.735 — `reports/summit_job_ends/job_ends_summary.json`
- **Second-scale swings hidden by minute data (S1 ratio, bar > 1)**
  - MIT: nb 37, bar > 1 (1-s data, 31 weeks); swings exist, but their AUC gain at 10 s (T6, S3) fails — `reports/second_full/second_full_summary.json`
  - PM100: power sampled every 20 s; no 1-s or 10-s series
  - Summit: nb 40, bar > 1 (10-s data) — `reports/summit/summit_summary.json`
- **Early ramp detection: E1 skill vs 'no further change' / F1 skill vs best baseline**
  - MIT: 1-s data (nb 38 / 38b); T8 / T9; q05 0.336 / 0.195; also passes at 10 s (10-s data (nb 42b); T15 / T16; q05 0.137 / 0.168) — `reports/early_ramps/early_ramps_summary.json`
  - PM100: power sampled every 20 s: the first seconds of a ramp are not observed
  - Summit: 10-s data (nb 42); T13 / T14; q05 -0.074 / 0.004 — `reports/summit_early/summit_early_summary.json`
- **Confirmation on an untouched test month (opened once)**
  - MIT: nb 44, q05 0.365 / 0.228 — `reports/early_test_dl/early_test/early_test_summary.json`
  - PM100: nb 35, q05 0.235 (job ends, not early detection) — `reports/pm100_test/test_summary.json`
  - Summit: no test month opened: no inferential gate passed at Summit on validation

Sites: MIT Supercloud (~45 kW GPU power, 1-min and 1-s data), PM100 / CINECA Marconi100 (20-s per-job node power), OLCF Summit via ClusterWise (10-s data; per-job rows are bounded by two job-end rules, "not decidable" when the bounds disagree).
