<!-- All inferential gates of the ramp-predictability line, corrected together (Holm). Rules fixed before computing; one-sided tests of effect > 0. -->
| ID | nb | Site | Criterion | Estimate | q05 | p raw | p Holm | Decision | Holm |
|---|---|---|---|---|---|---|---|---|---|
| T1 | 30 | MIT | G3 per-job telemetry AUC gain | -0.029 | -0.050 | 0.99 | 1 | fail | no |
| T2 | 30-PM100 | PM100 | G3 per-job telemetry AUC gain | -0.012 | -0.032 | 0.84 | 1 | fail | no |
| T3 | 31 | PM100 | P1 job-end AUC gain (h15) | 0.055 | 0.030 | 0.00017 | 0.003 | pass | yes |
| T4 | 32 | MIT | P1 job-end AUC gain (h15) | -0.015 | -0.077 | 0.66 | 1 | fail | no |
| T5 | 33 | MIT 1 week (1 s) | S3 AUC gain at 10 s | 0.001 | 0.000 | 0.045 | 0.45 | pass | no |
| T6 | 37 | MIT 31 weeks (1 s) | S3 AUC gain at 10 s | -0.000 | -0.001 | 0.91 | 1 | fail | no |
| T7 | 34 | PM100 | two-stage down-ramp gain (h15) | 0.055 | -0.011 | 0.085 | 0.73 | fail | no |
| T8 | 38 | MIT (1 s) | E1 early skill vs R = 0 | 0.470 | 0.336 | 4.2e-09 | 7.9e-08 | pass | yes |
| T9 | 38b | MIT (1 s) | F1 skill vs best fall-back | 0.270 | 0.195 | 2.2e-09 | 4.5e-08 | pass | yes |
| T10 | 40 | Summit | G3 per-job telemetry AUC gain | 0.027 | 0.010 | 0.0053 | 0.069 | not decidable | no |
| T11 | 41 | Summit | P1 job-end AUC gain (h15) | 0.010 | -0.002 | 0.082 | 0.73 | not decidable | no |
| T12 | 41b | PM100 | L1 job-end gain, Summit-like features | 0.072 | 0.032 | 0.0017 | 0.025 | pass | yes |
| T13 | 42 | Summit (10 s) | E1 early skill vs R = 0 | 0.008 | -0.074 | 0.44 | 1 | fail | no |
| T14 | 42 | Summit (10 s) | F1 skill vs best baseline | 0.069 | 0.004 | 0.04 | 0.44 | fail | no |
| T15 | 42b | MIT (10 s) | E1 early skill vs R = 0 | 0.343 | 0.137 | 0.003 | 0.043 | pass | yes |
| T16 | 42b | MIT (10 s) | F1 skill vs best baseline | 0.334 | 0.168 | 0.00048 | 0.0077 | pass | yes |
| T17 | 43 | 3 sites (14 site-months) | R1 rho(top-5 down share, job-end gain) < 0 | -0.662 |  | 0.0098 | 0.12 | pass | no |
| T18 | 46 | Summit sub-sites (39) | S1 rho(log nodes, F1) < 0 | 0.289 |  | 0.96 | 1 | fail | no |
| T19 | 48 | Summit job classes | M1 F1 of small jobs (C5, 1-45 nodes) >= 0.10 | 0.021 | 0.011 | 0.00025 | 0.0043 | fail | no |
| T20 | 48 | Summit job classes | M2 F1(C5) - median F1(random equal-size job sets) >= 0.05 | -0.152 | -0.207 | 1 | 1 | fail | no |
