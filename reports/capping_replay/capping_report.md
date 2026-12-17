# Power-capping replay with an early ramp warning (notebook 52) — ILLUSTRATION

Scored on the MIT validation month (2021-07-29 16:48 .. 2021-08-30 08:24); test month not loaded. Spec: `project-archive/03-plans/capping-replay.md`.

## Headline (descriptive)

Base case (L = train_p99 = 3.6 kW per 60 s, 15.7 % of mean power; d = 1 s): of 3562 validation minutes with an up-ramp violation, the reactive cap avoids 28 %, the early-warning cap 13 %, early + reactive 31 %, always armed 100 %; armed time 8 % / 1 % / 9 % / 100 %; energy held back 28.71 / 22.14 / 28.72 / 29.27 kWh. Down-ramp violation minutes (not cappable): 3515.

## Base case, all limits (d = 1 s)

| policy | d_s | L_name | L_pct_mean | up_viol_min | avoided_min_share | avoided_excess_share | up_max_excess_kW | down_viol_min | held_kWh | held_share | cap_events | armed_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 none |  | 5pct_mean | 5.0 | 26942 | 0.0 | 0.0 | 38.016 | 27034 | 0.0 | 0.0 | 0 | 0.0 |
| 1 reactive | 1 | 5pct_mean | 5.0 | 8150 | 0.697 | 0.99 | 36.723 | 25539 | 157.762 | 0.007 | 8150 | 0.627 |
| 2 early warning | 1 | 5pct_mean | 5.0 | 18137 | 0.327 | 0.695 | 36.723 | 26208 | 126.721 | 0.006 | 771 | 0.22 |
| 3 early + reactive | 1 | 5pct_mean | 5.0 | 7879 | 0.708 | 0.99 | 36.723 | 25538 | 157.808 | 0.007 | 7980 | 0.629 |
| 4 early, trigger only | 1 | 5pct_mean | 5.0 | 18122 | 0.327 | 0.699 | 36.723 | 26205 | 127.846 | 0.006 | 772 | 0.221 |
| 5 always armed |  | 5pct_mean | 5.0 | 0 | 1.0 | 1.0 | 0.0 | 25416 | 159.385 | 0.007 | 1 | 1.0 |
| 0 none |  | train_p95 | 9.13 | 12108 | 0.0 | 0.0 | 37.074 | 12231 | 0.0 | 0.0 | 0 | 0.0 |
| 1 reactive | 1 | train_p95 | 9.13 | 6417 | 0.47 | 0.976 | 35.781 | 11797 | 67.993 | 0.003 | 6417 | 0.288 |
| 2 early warning | 1 | train_p95 | 9.13 | 8719 | 0.28 | 0.673 | 35.781 | 11965 | 54.997 | 0.003 | 1159 | 0.102 |
| 3 early + reactive | 1 | train_p95 | 9.13 | 5586 | 0.539 | 0.979 | 35.781 | 11795 | 68.097 | 0.003 | 6086 | 0.298 |
| 4 early, trigger only | 1 | train_p95 | 9.13 | 8070 | 0.333 | 0.723 | 35.781 | 11938 | 57.148 | 0.003 | 1361 | 0.121 |
| 5 always armed |  | train_p95 | 9.13 | 0 | 1.0 | 1.0 | 0.0 | 11764 | 69.21 | 0.003 | 1 | 1.0 |
| 0 none |  | 10pct_mean | 10.0 | 10395 | 0.0 | 0.0 | 36.876 | 10550 | 0.0 | 0.0 | 0 | 0.0 |
| 1 reactive | 1 | 10pct_mean | 10.0 | 5907 | 0.432 | 0.974 | 35.582 | 10183 | 59.135 | 0.003 | 5907 | 0.247 |
| 2 early warning | 1 | 10pct_mean | 10.0 | 7788 | 0.251 | 0.66 | 35.582 | 10341 | 47.065 | 0.002 | 1063 | 0.082 |
| 3 early + reactive | 1 | 10pct_mean | 10.0 | 5128 | 0.507 | 0.977 | 35.582 | 10180 | 59.231 | 0.003 | 5662 | 0.258 |
| 4 early, trigger only | 1 | 10pct_mean | 10.0 | 6818 | 0.344 | 0.742 | 35.582 | 10294 | 50.425 | 0.002 | 1438 | 0.111 |
| 5 always armed |  | 10pct_mean | 10.0 | 0 | 1.0 | 1.0 | 0.0 | 10158 | 60.257 | 0.003 | 1 | 1.0 |
| 0 none |  | train_p99 | 15.698 | 3562 | 0.0 | 0.0 | 35.576 | 3515 | 0.0 | 0.0 | 0 | 0.0 |
| 1 reactive | 1 | train_p99 | 15.698 | 2571 | 0.278 | 0.974 | 34.283 | 3425 | 28.706 | 0.001 | 2571 | 0.083 |
| 2 early warning | 1 | train_p99 | 15.698 | 3115 | 0.125 | 0.654 | 34.283 | 3456 | 22.139 | 0.001 | 172 | 0.014 |
| 3 early + reactive | 1 | train_p99 | 15.698 | 2466 | 0.308 | 0.975 | 34.283 | 3425 | 28.724 | 0.001 | 2573 | 0.085 |
| 4 early, trigger only | 1 | train_p99 | 15.698 | 2208 | 0.38 | 0.855 | 34.283 | 3438 | 26.113 | 0.001 | 1886 | 0.071 |
| 5 always armed |  | train_p99 | 15.698 | 0 | 1.0 | 1.0 | 0.0 | 3416 | 29.267 | 0.001 | 1 | 1.0 |

## Violation minutes avoided by actuation delay

| L_name | policy | 1 | 5 | 10 |
|---|---|---|---|---|
| 10pct_mean | 1 reactive | 0.432 | 0.424 | 0.426 |
| 10pct_mean | 2 early warning | 0.251 | 0.245 | 0.242 |
| 10pct_mean | 3 early + reactive | 0.507 | 0.496 | 0.496 |
| 10pct_mean | 4 early, trigger only | 0.344 | 0.337 | 0.334 |
| 5pct_mean | 1 reactive | 0.697 | 0.692 | 0.691 |
| 5pct_mean | 2 early warning | 0.327 | 0.324 | 0.323 |
| 5pct_mean | 3 early + reactive | 0.708 | 0.702 | 0.701 |
| 5pct_mean | 4 early, trigger only | 0.327 | 0.325 | 0.323 |
| train_p95 | 1 reactive | 0.47 | 0.46 | 0.462 |
| train_p95 | 2 early warning | 0.28 | 0.276 | 0.272 |
| train_p95 | 3 early + reactive | 0.539 | 0.527 | 0.527 |
| train_p95 | 4 early, trigger only | 0.333 | 0.328 | 0.325 |
| train_p99 | 1 reactive | 0.278 | 0.273 | 0.271 |
| train_p99 | 2 early warning | 0.125 | 0.122 | 0.12 |
| train_p99 | 3 early + reactive | 0.308 | 0.3 | 0.298 |
| train_p99 | 4 early, trigger only | 0.38 | 0.366 | 0.361 |

## Early-warning alarms

| L_name | up_alarms | alarms_armed | precision_armed | precision_all_up |
|---|---|---|---|---|
| 5pct_mean | 2267 | 2247 | 0.994 | 0.994 |
| train_p95 | 2267 | 1667 | 0.937 | 0.941 |
| 10pct_mean | 2267 | 1421 | 0.908 | 0.911 |
| train_p99 | 2267 | 232 | 0.884 | 0.455 |

## Limits of this replay

- ILLUSTRATION ONLY. Counterfactual replay of recorded power; jobs do not react to the cap.
- The cap acts within d seconds (base 1 s) and is exact; one site-level cap, no per-GPU allocation, no measurement noise.
- Once armed, the cap stays armed until it has not bound for 60 s (otherwise held-back power would echo as a new up-change 60 s later); armed time includes this hold.
- Energy held back is deferred work that is assumed not to come back as a later ramp; there is no job slow-down model, so it is only a proxy for the performance cost.
- A cap only limits power upward: down-ramps (job ends) cannot be capped and are counted separately.
- With an exact cap that binds only when needed, being armed costs nothing by itself, so 'always armed' is an upper bound that no forecast can beat; the early warning is worth something only if arming has a cost (operations, coordination, a limit on how often a site may cap) or the actuator is slow. Read violations avoided together with armed time.
- L is a chosen value, not a grid-code limit; results depend on it (grid of four values).
- MIT is a small (~45 kW) site: read shares, not kW or kWh. No cost model, no storage, no claim of grid-code compliance.
- Scored on the MIT validation month only (train for thresholds, limits and the model); the test month was not loaded.

Figure: `capping_example.png`.