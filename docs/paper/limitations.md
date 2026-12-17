# Paper draft — Limitations (draft of 17 December 2026)

Sources: session-6 list of what was not tested (project archive, 2026-12-06), the dead-ends log
(`project-archive/dead-ends.md`), the caveats of `reports/meeting_2026_12/meeting_stats_report.md`, the gate table
(`reports/gate_table/gate_table.md`) and the cross-site summary (`reports/cross_site/cross_site_summary.md`).
Numbers are copied from those files; wording is deliberately cautious. Section text below is paper-ready.

---

## Limitations

**Sites and scale.** All three sites are academic or research clusters (MIT Supercloud, CINECA Marconi100 / PM100,
OLCF Summit). None is a commercial data centre that trains or serves large language models, where job mix, power
management and scheduling may differ. The sites also differ by about two orders of magnitude in power (about 45 kW
of GPU power at MIT, several MW at Summit). Our positive early-detection result comes from the smallest site; we do
not know whether it holds for the MW-scale loads that matter most to a grid operator.

**Early detection holds at one site only.** Detecting a ramp in its first seconds and predicting the rest of it
passed every pre-specified gate at MIT, at 1-s and 10-s resolution, and was confirmed on an untouched MIT test month
(E1 skill 0.54, day-block bootstrap q05 0.36; F1 skill over the best baseline 0.36, q05 0.23; 2,636 triggers over
31 days). It did not replicate at Summit with 10-s data (E1 0.01, F1 0.07; both fail), and MIT averaged to 10 s
still passes, which points to a difference between sites rather than resolution. Sub-site scale (Summit node groups)
and job size did not explain the Summit failure (gates S1, M1 and M2 fail). At PM100 the question cannot be asked,
because power is sampled every 20 s. The result should therefore be read as "possible at one site", not as a general
property of GPU clusters.

**One test month per site.** Each model group was evaluated once on a single held-out month (MIT: September 2021;
PM100: 19 September – 13 October 2020). One month covers one season and one mix of users; we cannot exclude that another month
behaves differently. A rolling evaluation over earlier months reduces but does not remove this concern, because those
months were used for development.

**Minute-scale forecasts do not anticipate ramps.** On ramp minutes every model, ours and the competitors', makes
errors 4.7–6.3 times larger than on normal minutes, and the forecasts match the observed series best when it is
shifted by the full horizon: all minute-ahead models mostly repeat the present level and react to a ramp after it
has happened. Our gain over the competitors (2.5–6.2 % lower MAE, significant) comes from scheduler features; with
the same inputs as the competitors (power history and calendar) our model is as good as the best competitor, not
better. The ramp decomposition explains why: at MIT only about 10 % of ramp power at 5 min is knowable from the
scheduler at the forecast origin (PM100 about 11 %, Summit about 34 %). At MIT most ramp power comes from changes
inside jobs that are already running; at PM100 many ramps come from jobs that were not yet submitted at the origin.

**Negative results within the ramp line.** Several mechanisms that could have made ramps foreseeable did not work and
are reported as such: ramps are not carried by a few jobs (top-5 share 0.15–0.44 against a bar of 0.60 at all
sites); per-job telemetry adds no information beyond the site series (MIT and PM100 fail, Summit not decidable);
predicted job ends help at PM100 (also on its test month) but not at MIT or Summit; a separate down-ramp model
(two-stage) did not reach its bar; second-scale swings exist (4.2 times the minute changes at MIT, 1.7 times at
Summit) but a 10-s model did not detect them better than the site series over 31 weeks. The early claim that
second-scale ramps are single-job events came from one atypical week and was withdrawn.

**Multiple testing.** The ramp line comprises 20 inferential criteria. After Holm correction, 6 of the 8 nominal
passes remain; two (the one-week second-scale gain and the cross-site rule linking ramp concentration to job-end gain)
do not, and we treat them as hypotheses. Bootstrap p-values are a normal approximation derived from the estimate and
the day-block 5 % quantile. Gates were fixed before each run, but they were set by the authors and some thresholds are
judgement calls.

**Data quality and alignment.** Scheduler times (UTC) and GPU telemetry timestamps (local wall clock) had to be
aligned; residuals are up to about 2 s at job start and 9 s at job end. A 4-hour alignment error in one comparison
was found and corrected during the work; all reported numbers use the corrected alignment. PM100 sample times are
reconstructed from the job start (samples assumed every 20 s), and minutes with incomplete jobs are excluded. The
Summit data (ClusterWise) cut every running job at midnight; job-level Summit results are reported as two bounds
(cut at midnight / carried until the nodes are reused) and called "not decidable" when the bounds disagree.

**Competitor comparison.** Yao et al. [1] were run with the authors' code and settings, but the TCN with a single
seed and with training origins thinned to every 10th minute for compute reasons. The models of Mughees et al. [2] and
AlShaikh Saleh et al. [3] were re-implemented with standard libraries and trained by us, not with the authors' code.
All competitors were scored on our target (metered GPU power) and our test minutes, which is not the setting of their
papers. Foundation models (Chronos-Bolt, TimesFM) were used zero-shot; their pre-training corpora are not fully
documented, so leakage of public data cannot be excluded.

**No operational test.** We did not use the forecasts or early warnings in a live system: there is no on-line
deployment, no power-capping or ramp-smoothing experiment, and no grid-side evaluation. The measured model latency
(`reports/runtime/runtime.md`) is small, but an operational warning would also need 1-s telemetry collection,
which not every site has, and its value depends on tariffs and ramp-rate rules we did not have.

**Quantum models.** The hybrid quantum models (2–8 qubits) were simulated exactly on a laptop and are classically
simulable; they showed no advantage over matched classical controls. We make no claim of quantum advantage, and we did
not run the models on quantum hardware.

---

Notes for the authors (not for the paper):
- Storage (battery / supercapacitor) is paused; it is not mentioned above as future work on purpose.
- Fill the paper's reference numbers for [1]–[3] (Yao et al., arXiv 2611.08929; Mughees et al., arXiv 2503.07756;
  AlShaikh Saleh et al., arXiv 2605.04074).
- If the rolling backtest and the two extra TCN seeds finish before submission, update the "one test month" and
  "single seed" sentences with their results.
