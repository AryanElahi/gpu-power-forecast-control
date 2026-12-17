# Power-capping replay, limit on smoothed power (notebook 53, v2) — ILLUSTRATION

Scored on the MIT validation month (2021-07-29 16:48 .. 2021-08-30 08:24); test month not loaded. Spec: `project-archive/03-plans/capping-replay-v2.md`.

## Headline and verdict

Base case (L = train_p99 = 1.47 kW per 60 s on the 60-s mean, 6.5 % of mean power; d = 10 s): of 1068 validation minutes with an up-violation, reactive avoids -0 %, early warning 26 %, early + reactive 36 %; armed time 3 % / 6 % / 7 %. In this replay the early warning adds practical value (S1 and S3 hold).

Criteria (fixed before the run): {"S1_gain_pp": 36.51685393258426, "S1": true, "S2": true, "S3": true, "verdict": "In this replay the early warning adds practical value (S1 and S3 hold)."}

## Base case, all limits (d = 10 s)

| policy | d_s | L_name | L_pct_mean | up_viol_min | avoided_min_share | avoided_excess_share | up_max_excess_kW | down_viol_min | held_kWh | held_share | cap_events | armed_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 none |  | train_p95 | 3.329 | 4771 | 0.0 | 0.0 | 29.725 | 4856 | 0.0 | 0.0 | 0 | 0.0 |
| 1 reactive | 10 | train_p95 | 3.329 | 4173 | 0.125 | 0.831 | 29.725 | 5208 | 160.918 | 0.007 | 3095 | 0.131 |
| 2 early warning | 10 | train_p95 | 3.329 | 4083 | 0.144 | 0.587 | 26.316 | 4978 | 140.093 | 0.007 | 1861 | 0.088 |
| 3 early + reactive | 10 | train_p95 | 3.329 | 3342 | 0.3 | 0.864 | 26.316 | 5017 | 167.812 | 0.008 | 3945 | 0.164 |
| 4 early, trigger only | 10 | train_p95 | 3.329 | 4084 | 0.144 | 0.589 | 26.316 | 4982 | 140.43 | 0.007 | 1858 | 0.088 |
| 5 always armed |  | train_p95 | 3.329 | 328 | 0.931 | 0.921 | 26.316 | 4712 | 172.063 | 0.008 | 1 | 1.0 |
| 0 none |  | train_p99 | 6.463 | 1068 | 0.0 | 0.0 | 29.01 | 1042 | 0.0 | 0.0 | 0 | 0.0 |
| 1 reactive | 10 | train_p99 | 6.463 | 1069 | -0.001 | 0.849 | 29.01 | 1136 | 68.362 | 0.003 | 677 | 0.033 |
| 2 early warning | 10 | train_p99 | 6.463 | 791 | 0.259 | 0.781 | 25.601 | 1092 | 67.288 | 0.003 | 1970 | 0.062 |
| 3 early + reactive | 10 | train_p99 | 6.463 | 679 | 0.364 | 0.907 | 25.601 | 1114 | 73.16 | 0.003 | 2358 | 0.075 |
| 4 early, trigger only | 10 | train_p99 | 6.463 | 776 | 0.273 | 0.789 | 25.601 | 1095 | 67.819 | 0.003 | 2057 | 0.065 |
| 5 always armed |  | train_p99 | 6.463 | 143 | 0.866 | 0.931 | 25.601 | 1095 | 74.253 | 0.003 | 1 | 1.0 |
| 0 none |  | train_p99.9 | 20.622 | 139 | 0.0 | 0.0 | 25.781 | 93 | 0.0 | 0.0 | 0 | 0.0 |
| 1 reactive | 10 | train_p99.9 | 20.622 | 160 | -0.151 | 0.809 | 25.781 | 101 | 12.239 | 0.001 | 76 | 0.004 |
| 2 early warning | 10 | train_p99.9 | 20.622 | 102 | 0.266 | 0.639 | 22.372 | 99 | 10.252 | 0.0 | 51 | 0.003 |
| 3 early + reactive | 10 | train_p99.9 | 20.622 | 96 | 0.309 | 0.886 | 22.372 | 102 | 13.258 | 0.001 | 103 | 0.005 |
| 4 early, trigger only | 10 | train_p99.9 | 20.622 | 32 | 0.77 | 0.914 | 22.372 | 100 | 13.189 | 0.001 | 2165 | 0.053 |
| 5 always armed |  | train_p99.9 | 20.622 | 28 | 0.799 | 0.932 | 22.372 | 101 | 13.57 | 0.001 | 1 | 1.0 |

## Violation minutes avoided by actuation delay

| L_name | policy | 1 | 10 | 30 | 60 |
|---|---|---|---|---|---|
| train_p95 | 1 reactive | 0.263 | 0.125 | 0.028 | 0.047 |
| train_p95 | 2 early warning | 0.167 | 0.144 | 0.115 | 0.054 |
| train_p95 | 3 early + reactive | 0.406 | 0.3 | 0.197 | 0.147 |
| train_p95 | 4 early, trigger only | 0.167 | 0.144 | 0.114 | 0.054 |
| train_p99 | 1 reactive | 0.222 | -0.001 | -0.176 | -0.104 |
| train_p99 | 2 early warning | 0.285 | 0.259 | 0.06 | -0.06 |
| train_p99 | 3 early + reactive | 0.45 | 0.364 | 0.092 | -0.016 |
| train_p99 | 4 early, trigger only | 0.3 | 0.273 | 0.073 | -0.06 |
| train_p99.9 | 1 reactive | 0.18 | -0.151 | -0.137 | -0.072 |
| train_p99.9 | 2 early warning | 0.259 | 0.266 | 0.043 | -0.151 |
| train_p99.9 | 3 early + reactive | 0.453 | 0.309 | 0.065 | -0.137 |
| train_p99.9 | 4 early, trigger only | 0.741 | 0.77 | 0.518 | -0.079 |

## Early-warning alarms

| L_name | up_alarms | alarms_armed | precision_armed | precision_all_up | lead_s_median |
|---|---|---|---|---|---|
| train_p95 | 2267 | 2263 | 0.327 | 0.328 | 31.0 |
| train_p99 | 2267 | 2159 | 0.125 | 0.128 | 28.5 |
| train_p99.9 | 2267 | 65 | 0.431 | 0.037 | 30.0 |

## Limits of this replay

- ILLUSTRATION ONLY. Counterfactual replay of recorded power; jobs do not react to the cap.
- The limit is on the trailing 60-s mean of site power; the cap acts d seconds after the decision (base 10 s, an assumption, not a measured actuator delay) and is exact.
- Once armed, the cap stays armed until it has not bound for 60 s (no echo violations); armed time includes this hold.
- Energy held back is deferred work assumed not to return as a later ramp; no job slow-down model (proxy for the cost only).
- A cap only limits power upward: down-ramps cannot be capped and are counted separately.
- 'Always armed' is an upper bound, not a competitor: with an exact cap that binds only when needed, arming costs nothing by itself here.
- L is a chosen value (train quantiles of |dM|), not a grid-code limit.
- MIT is a small (~45 kW) site: read shares, not kW or kWh. No cost model, no storage, no compliance claim.
- Scored on the MIT validation month only; the test month was not loaded.

Figure: `capping_smoothed_example.png`.