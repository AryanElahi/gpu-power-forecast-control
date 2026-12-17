# GenAI node power profiles: what averaging hides and what LLM ramps look like (parts A + B)

Created 2026-12-18 00:14 by `scripts/genai_ramps.py` (spec `project-archive/03-plans/genai-ramps.md`, fixed 2026-12-16 before any analysis). Data: NLR GenAI Workload Power Profiles, measured power of one H100 node (sum over its GPUs), controlled benchmark runs. Cite: Vercellino et al., "Measurement of Generative AI Workload Power Profiles for Whole-Facility Data Center Infrastructure Planning", arXiv 2604.07345 (2026), CC BY 4.0. Only aggregates are stored here. MIT numbers come only from committed aggregates (`reports/second_full/`, `reports/early_ramps/`).

Files: `genai_ramps_summary.json`, `resolution_kept.csv`, `ramps_by_type.csv`, `load_curve.csv`; figures `reports/paper/figures/fig_genai_resolution` and `fig_genai_ramps` (from `scripts/make_paper_figures.py`).

## Checks

- Self-test (`python -m src.analysis.genai_ramps --self-test`) passed: synthetic step, pulse, ramp, sawtooth, spike and start/end series with known answers.
- Metadata check (per-run mean and peak power from the parquet vs `metadata.csv`, at the native step, must agree within 1 %): Inference offline: 1200 runs, all ok = True, max error mean 2.2e-16 / peak 2.2e-16; Inference online finite: 1026 runs, all ok = True, max error mean 2.2e-16 / peak 2.2e-16; Inference online rate: 200 runs, all ok = True, max error mean 4.4e-16 / peak 2.2e-16. Training has no power columns in its metadata (no check possible).

## Part A: what averaging hides (single node, controlled benchmark runs, H100)

Fixed metric (spec): p99 of |ΔP| / P̄ between neighbouring samples after block-averaging to step s, divided by the p99 at the native step (`share_kept`). Run edges (10 s) excluded; `_with_edges` columns keep them.

| run type | native step (s) | share kept 1 s | share kept 10 s | share kept 60 s | post hoc same lag 1 s | post hoc same lag 10 s | post hoc same lag 60 s | native triggers | seen at 1 s | seen at 10 s |
|---|---|---|---|---|---|---|---|---|---|---|
| Training | 0.2 | 3.39 | 4.74 | 3.60 | 0.80 | 0.73 | 0.67 | 112 | 100 % | 1 % |
| Inference offline | 0.1 | 3.78 | 1.36 |  | 0.76 | 0.26 |  | 0 |  |  |
| Inference online finite | 0.1 | 9.60 | 7.32 |  | 0.92 | 0.38 |  | 0 |  |  |
| Inference online rate | 0.1 | 4.28 | 2.09 | 0.83 | 0.78 | 0.30 | 0.11 | 51 | 75 % | 0 % |

Reading (only the sentences the spec allows, plus the post hoc column marked as such):

- The fixed metric is ABOVE 1 at 1 s and 10 s for every run type (10 s: 1.36 to 7.32) (single node, controlled benchmark runs, H100). This does not mean averaging adds change: at a coarser step, neighbouring samples are further apart in time, so the largest step changes grow with the lag faster than averaging shrinks them. The fixed metric therefore mixes two effects and does not answer "what averaging hides" on its own. In the allowed form: "the share kept at 10 s is 136–732 % in single-node LLM runs" (values above 100 % for the reason just given).
- POST HOC (added 2026-12-18 after seeing the fixed metric above 1; not in the spec): comparing block means with instantaneous samples at the SAME lag s isolates what averaging removes. At 10 s a node keeps 0.26–0.38 of its largest 10-s changes in inference runs and 0.73 in training runs (single node, controlled benchmark runs, H100).
- Triggers (spec, θ of the native step): at 1 s, 100 % of the training triggers and 75 % of the online-rate triggers are still seen; at 10 s, 1 % and 0 % (single node, controlled benchmark runs, H100). Offline and online-finite runs are too short for triggers (see part B).
- Per the spec, nothing is said here about the MIT–Summit difference; that argument stays with nb 42b.

## Part B: what LLM ramps look like (single node, controlled benchmark runs, H100)

Trigger: d_5 = |P(t) - P(t-5 s)| / P̄ ≥ θ, first crossing, 60-s refractory, onset t in [60, T - 70] s (60 s before and 60 s after inside the run, the 5-s jump and the 60 s after outside the 10-s edges). θ = pooled q99 of d_5 per run type (`type q99`) and the MIT bar θ = 0.125 (`MIT 0.125`).

| run type | θ kind | θ | step (s) | runs | runs with onset time | eligible h | triggers | per h | d_5 median | d_5 p90 | d_5 mean | rise median (s) | revert share (spec) | not-continue share (nb 38) | up share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Training | type q99 | 1.041 | 0.2 | 41 | 41 | 53.3 | 112 | 2.1 | 1.048 | 1.094 | 1.069 | 0.8 | 6 % | 58 % | 100 % |
| Training | MIT 0.125 | 0.125 | 0.2 | 41 | 41 | 53.3 | 2232 | 41.9 | 0.202 | 0.279 | 0.241 | 0.4 | 65 % | 80 % | 30 % |
| Training: llama2_70b_lora | type q99 | 1.041 | 0.2 | 21 | 21 | 18.3 | 0 | 0.0 |  |  |  |  |  |  |  |
| Training: stable_diffusion | type q99 | 1.041 | 0.2 | 20 | 20 | 35.0 | 112 | 3.2 | 1.048 | 1.094 | 1.069 | 0.8 | 6 % | 58 % | 100 % |
| Inference offline | type q99 | 0.375 | 0.1 | 1200 | 0 | 0.0 | 0 |  |  |  |  |  |  |  |  |
| Inference offline | MIT 0.125 | 0.125 | 0.1 | 1200 | 0 | 0.0 | 0 |  |  |  |  |  |  |  |  |
| Inference online finite | type q99 | 0.263 | 0.1 | 1026 | 0 | 0.0 | 0 |  |  |  |  |  |  |  |  |
| Inference online finite | MIT 0.125 | 0.125 | 0.1 | 1026 | 0 | 0.0 | 0 |  |  |  |  |  |  |  |  |
| Inference online rate | type q99 | 0.241 | 0.1 | 200 | 200 | 2.8 | 51 | 18.5 | 0.275 | 0.313 | 0.281 | 0.4 | 86 % | 94 % | 14 % |
| Inference online rate | MIT 0.125 | 0.125 | 0.1 | 200 | 200 | 2.8 | 53 | 19.2 | 0.164 | 0.207 | 0.176 | 1.1 | 89 % | 96 % | 11 % |
| MIT site (1 s) | nb38 train q99 | 0.123 | 1.0 |  |  |  | 5167 | 6.8 |  |  | 0.149 |  |  | 84 % | 43 % |

Start / end steps (first and last 10 s; level change relative to P̄, signed; 10 → 90 % time; runs ≥ 40 s):

| run type | runs measured | start size median | start rise median (s) | end size median | end fall median (s) |
|---|---|---|---|---|---|
| Training | 41 | 0.026 | 0.6 | -0.151 | 5.2 |
| Training: llama2_70b_lora | 21 | 0.016 | 0.6 | -0.416 | 3.0 |
| Training: stable_diffusion | 20 | 0.038 | 0.5 | -0.124 | 6.3 |
| Inference offline | 520 | 0.558 | 0.5 | 0.008 | 1.1 |
| Inference online finite | 356 | 0.643 | 6.3 | -0.243 | 6.7 |
| Inference online rate | 200 | 0.001 | 0.7 | 0.003 | 0.1 |

Reading (single node, controlled benchmark runs, H100):

- Offline and online-finite inference runs give NO trigger: no run is long enough (onsets need runs ≥ 130 s; the longest runs last 96 s and 123 s, column `max_run_s`). Only training (53.3 eligible h) and online-rate runs (2.8 eligible h, 53 triggers at θ = 0.125) carry ramp numbers; the online-rate numbers rest on few triggers.
- At the MIT bar θ = 0.125: training 41.9 triggers per hour, mean size 0.24 of run mean power, 80 % do not continue within 60 s (nb 38 definition), 65 % revert by the spec definition, 30 % go up. Online-rate inference 19.2 per hour, mean size 0.18, 96 % not continuing, 89 % revert, 11 % up.
- MIT site (1-s series, nb 38 validation period, its own bar θ = 0.123 of mean power): 6.8 triggers per hour, mean size 0.15, 84 % not continuing, 43 % up. Not in the committed MIT aggregates, so left empty: d5_median, d5_p90, rise time, revert share by the spec definition, start/end steps. Note: the MIT "84 % revert" is the nb 38 not-continue share (any move against the jump, or none); the spec's revert definition (against the jump AND at least half its size) is stricter, so only the not-continue column compares like with like.
- At the type q99 bar, training triggers are rare and large (θ = 1.04, 2.1 per hour, median size 1.05, rise 0.8 s, 100 % up, 6 % revert): all come from Stable Diffusion runs (Llama-2-70B LoRA: 0): all are upward jumps of about one run mean power within 5 s (their cause is not in the data).
- Start step: offline and online-finite runs start from a lower level and rise within the first 10 s (table above); online-rate runs start already loaded; training runs barely change in their first 10 s, so the job's load-up (if any) lies outside the 10-s window.

Choices the spec left open (θ samples, onset window, start/end windows, 'seen after averaging', the 100-pair guard) are listed as [impl] in the docstring of `src/analysis/genai_ramps.py`; they were set before the first run. The post hoc column of part A is the only addition made after seeing results.

### Inference load curve (single node, controlled benchmark runs, H100)

Run mean power vs batch size (offline) or request rate (online); one row per setting in `load_curve.csv` (`row = median`), per-run points with `row = run`. Plain medians, no fitted model.

| run type | lowest setting | median mean power there (W) | highest median mean power (W) | at setting | highest setting | median mean power there (W) |
|---|---|---|---|---|---|---|
| Inference offline (1024 output tokens) | 25 | 2064 | 2821 | 525 | 1000 | 2728 |
| Inference online finite | 10 | 2250 | 2545 | 50 | 1000 | 2505 |
| Inference online rate | 1 | 2066 | 2841 | 35 | 100 | 2770 |

Power rises with load and then flattens (a plateau near 2.5–2.8 kW per node); see `fig_genai_ramps` panels c–d and `load_curve.csv` for every setting.

## What this does NOT show

- Single node: one H100 node, not a site. Sums or mixes of runs were never built (no synthetic site).
- Controlled benchmark runs: one job alone on the node, no queueing, no other jobs, no scheduler, no cooling or facility load.
- Online-rate runs were resampled by the dataset authors to 0.001 s (smooth); here they are block-averaged to 0.1 s.
- Short inference runs (offline, online finite) give no trigger statistics at all under the fixed definitions.
- Online-rate ramp numbers rest on about 50 triggers in under 3 eligible hours.
- The MIT comparison uses different periods, a different bar for MIT (0.123 vs 0.125) and a site series that sums many jobs; it shows that the units match, not that a node behaves like a site.
- Descriptive only: no p-values, no prediction claims. Early detection inside LLM jobs (part C) was not run.
- The 10-s Summit / MIT argument is not touched here (it rests on nb 42b).
