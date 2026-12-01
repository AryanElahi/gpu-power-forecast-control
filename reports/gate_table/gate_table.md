# Gate table (ramp-predictability line, notebooks 30–46)

Rules: `project-archive/03-plans/gate-table.md` (fixed before computing). One-sided tests of effect > 0; bootstrap p-values are a normal approximation from the estimate and the day-block q05.

**Result: Nominal passes not significant after Holm: T5, T17.** (8 of 18 criteria passed as run; 6 survive Holm, 7 survive BH.)

## Inferential criteria (corrected together)

| id | nb | site | criterion | estimate | q05 | p raw | p Holm | p BH | pass as run | survives Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 30 | MIT | G3 per-job telemetry AUC gain | -0.029 | -0.050 | 0.9882 | 1.0000 | 0.9882 | no | no |
| T2 | 30-PM100 | PM100 | G3 per-job telemetry AUC gain | -0.012 | -0.032 | 0.8386 | 1.0000 | 0.9882 | no | no |
| T3 | 31 | PM100 | P1 job-end AUC gain (h15) | 0.055 | 0.030 | 0.0002 | 0.0027 | 0.0010 | yes | yes |
| T4 | 32 | MIT | P1 job-end AUC gain (h15) | -0.015 | -0.077 | 0.6556 | 1.0000 | 0.8429 | no | no |
| T5 | 33 | MIT 1 week (1 s) | S3 AUC gain at 10 s | 7.8e-04 | 2.1e-05 | 0.0454 | 0.4085 | 0.0817 | yes | no |
| T6 | 37 | MIT 31 weeks (1 s) | S3 AUC gain at 10 s | -4.8e-04 | -0.001 | 0.9094 | 1.0000 | 0.9882 | no | no |
| T7 | 34 | PM100 | two-stage down-ramp gain (h15) | 0.055 | -0.011 | 0.0853 | 0.6531 | 0.1280 | no | no |
| T8 | 38 | MIT (1 s) | E1 early skill vs R = 0 | 0.470 | 0.336 | 4.2e-09 | 7.1e-08 | 3.8e-08 | yes | yes |
| T9 | 38b | MIT (1 s) | F1 skill vs best fall-back | 0.270 | 0.195 | 2.2e-09 | 4.0e-08 | 3.8e-08 | yes | yes |
| T10 | 40 | Summit | G3 per-job telemetry AUC gain | 0.027 | 0.010 | 0.0053 | 0.0635 | 0.0136 | no | no |
| T11 | 41 | Summit | P1 job-end AUC gain (h15) | 0.010 | -0.002 | 0.0816 | 0.6531 | 0.1280 | no | no |
| T12 | 41b | PM100 | L1 job-end gain, Summit-like features | 0.072 | 0.032 | 0.0017 | 0.0234 | 0.0060 | yes | yes |
| T13 | 42 | Summit (10 s) | E1 early skill vs R = 0 | 0.008 | -0.074 | 0.4353 | 1.0000 | 0.6027 | no | no |
| T14 | 42 | Summit (10 s) | F1 skill vs best baseline | 0.069 | 0.004 | 0.0404 | 0.4037 | 0.0807 | no | no |
| T15 | 42b | MIT (10 s) | E1 early skill vs R = 0 | 0.343 | 0.137 | 0.0030 | 0.0396 | 0.0091 | yes | yes |
| T16 | 42b | MIT (10 s) | F1 skill vs best baseline | 0.334 | 0.168 | 0.0005 | 0.0072 | 0.0022 | yes | yes |
| T17 | 43 | 3 sites (14 site-months) | R1 rho(top-5 down share, job-end gain) < 0 | -0.662 |  | 0.0079 | 0.0869 | 0.0178 | yes | no |
| T18 | 46 | Summit sub-sites (39) | S1 rho(log nodes, F1) < 0 | 0.289 |  | 0.9634 | 1.0000 | 0.9882 | no | no |

## Threshold criteria (no test, not corrected)

| nb | site | criterion | value | pass |
|---|---|---|---|---|
| 30 | MIT | G1 top-5 job share of ramps | 0.327 | no |
| 30 | MIT | G2 carrier power known in advance | 0.865 | yes |
| 30-PM100 | PM100 | G1 top-5 job share of ramps | 0.149 | no |
| 30-PM100 | PM100 | G2 carrier power known in advance | 0.703 | yes |
| 31 | PM100 | P2 R2 of end drop by expected drop | 0.350 | yes |
| 32 | MIT | P2 R2 of end drop by expected drop | 0.077 | no |
| 33 | MIT 1 week | S1 swing / minute-change ratio | 3.577 | yes |
| 33 | MIT 1 week | S2 top-5 share at 10 s | 0.994 | yes |
| 37 | MIT 31 weeks | S1 swing / minute-change ratio | 4.204 | yes |
| 37 | MIT 31 weeks | S2 top-5 share at 10 s | 0.510 | no |
| 37 | MIT 31 weeks | C1 share of top job | 0.099 | yes |
| 37 | MIT 31 weeks | C2 rest top-5 share | 0.487 | no |
| 38 | MIT (1 s) | E2 continuation AUC | 0.794 | yes |
| 38b | MIT (1 s) | F2 AUC gain over size only | 0.255 | yes |
| 40 | Summit | G1 top-5 job share of ramps | 0.437 | no |
| 40 | Summit | G2 carrier power known in advance | 0.383 | no |
| 40 | Summit | S1 10-s swing ratio | 1.716 | yes |
| 41 | Summit | P2 R2 of end drop by expected drop | 0.071 | no |
| 42 | Summit (10 s) | E2 continuation AUC | 0.627 | no |
| 42 | Summit (10 s) | F2 AUC gain over size only | 0.135 | yes |
| 42b | MIT (10 s) | E2 continuation AUC | 0.842 | yes |
| 42b | MIT (10 s) | F2 AUC gain over size only | 0.284 | yes |
| 43 | 3 sites | R2 within-site rho | -0.055 | no |
| 46 | Summit sub-sites | S2 median F1 of 72-node groups | 0.059 | no |

## Confirmation on a test month (single pre-specified test, not in the family)

| nb | site | criterion | estimate | q05 | p raw | pass |
|---|---|---|---|---|---|---|
| 35 | PM100 test month | P1 job-end AUC gain (h15) | 0.378 | 0.235 | 6.7e-06 | yes |
