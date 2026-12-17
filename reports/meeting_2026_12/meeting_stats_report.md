# Supervisor's points 1–4: scheduler, ramp errors, delay and significance (2026-12-17)

Source: `scripts/meeting_stats.py`, run on predictions already saved for the MIT September test month (no test data
opened again). Every model is scored on the same origin minutes per horizon (n = 42,561 / 42,557 / 42,547). The
overall MAEs agree with the supervisor chart to 5 decimals. Tables: `accuracy_by_model.csv`, `significance.csv`,
`delay.csv`, `daily_wins.csv`, `meeting_stats_summary.json`.

Models: ours = LightGBM with scheduler features (3 seeds); ours without scheduler = the same LightGBM on power +
calendar features only (3 seeds). Competitors:
- [1] Yao et al., arXiv 2611.08929: TCN and LightGBM, run with the authors' code (1 seed).
- [2] Mughees et al., arXiv 2503.07756: LSTM and GRU, trained by us in week 4 (3 seeds).
- [3] AlShaikh Saleh et al., arXiv 2605.04074: DLinear, NLinear, PatchTST, trained by us in week 4 (3 seeds).

Ramp minutes: label `ramp_h{h}` of the modelling dataset (|P(t+h) − P(t)| / L24 above the train p95).

## 1. Same input information: the scheduler is where our gain comes from
| horizon | ours | ours without scheduler | best competitor | scheduler lowers our MAE by | without scheduler vs best competitor |
|---|---|---|---|---|---|
| 1 min | 0.213 kW | 0.225 | GRU [2] 0.227 | 5.4 % [4.5, 6.4] | −0.9 % [−1.4, −0.4], significant |
| 5 min | 0.364 | 0.382 | GRU [2] 0.383 | 4.7 % [3.8, 5.7] | −0.4 % [−1.2, +0.3], not significant |
| 15 min | 0.584 | 0.601 | TCN [1] 0.599 | 2.9 % [2.2, 3.6] | +0.4 % [−0.2, +1.0], not significant |

(Brackets: 95 % day-block bootstrap interval of the relative MAE difference.) With the same input information as
the competitors (power history + calendar), our LightGBM is as good as the best of them, not better. The gain comes
from knowing which jobs run on the machine (scheduler features), not from the model type.

## 2–3. Ramp minutes and the delay
| horizon | ramp minutes | ours: MAE normal / ramp (kW) | ramp error ÷ normal error | ramps flagged in advance (recall, ours) | median share of the real ramp change the forecast predicted: ours / best competitor |
|---|---|---|---|---|---|
| 1 min | 1,657 | 0.180 / 1.005 | 5.6× | 14 % | 18 % / 9 % (GRU) |
| 5 min | 2,967 | 0.271 / 1.590 | 5.9× | 11 % | 7 % / 4 % (GRU) |
| 15 min | 3,705 | 0.423 / 2.267 | 5.4× | 7 % | 4 % / 3 % (TCN) |

- Every model, ours and the competitors, makes errors 4.7–6.3 times larger on ramp minutes than on normal minutes.
- Delay: for every model and horizon, the forecast matches the real series best when the real series is shifted by
  the full horizon h (lag h on all minutes; h or h + 1 on ramp minutes). In plain words, all minute-ahead models
  mostly repeat the present level and react to a ramp only after it has happened. This is the "apparent delay" the
  supervisor saw; it is shared by all models, not special to ours.
- Why: the ramp atlas (nb 28) showed that 50–93 % of ramp power comes from changes inside jobs that are already
  running, which no input known in advance describes. The gates of notebooks 29–48 confirm this across 3 sites.
- What does work: detecting a ramp in its first seconds and predicting the rest of it (nb 38, confirmed on the test
  month in nb 44: skill 0.54 vs "no further change", 0.36 vs the best fall-back baseline).
- On ramp minutes ours is still the best model at every horizon (1.5–13 % lower ramp MAE than each competitor,
  all significant), and the scheduler matters MORE there: without it, ramp MAE is 10 / 5.5 / 4 % higher.

## 4. Significance (ours vs each competitor, all minutes)
| horizon | lowest gain vs a competitor | its 95 % interval | DM p (Holm over 7 competitors) | days ours better than the best competitor |
|---|---|---|---|---|
| 1 min | −6.2 % vs GRU [2] | [−7.4, −5.2] % | < 1e-4 | 30 of 30 |
| 5 min | −5.1 % vs GRU [2] | [−6.5, −3.8] % | < 1e-4 | 29 of 30 |
| 15 min | −2.5 % vs TCN [1] | [−3.4, −1.6] % | < 1e-4 | 27 of 30 |

- The gains are small but very consistent: the intervals exclude zero and ours wins on almost every day.
- Without the scheduler, the wins on days drop to 22 / 16 / 12 of 30 against the best competitor.
- Diebold–Mariano: absolute-error loss differences, Bartlett HAC variance with 60 lags. Bootstrap: 2,000 draws of
  whole days (30 days). Both agree.

## Caveats
- One month only (September 2021, MIT). A wider period needs a rolling backtest over earlier months and / or PM100.
- Competitors [2] and [3] were trained by us with standard implementations, not with the authors' code; [1] used the
  authors' code with a single seed.
- Delay is measured in whole minutes; the captured-share and recall numbers use seed 0 of each model.
