# GenAI node profiles, part C: early ramp detection inside single LLM jobs

Created 2026-12-18 00:33 by `scripts/genai_early.py`. Method of nb 38 / 38b; every choice fixed in `project-archive/03-plans/genai-ramps.md (Part C run notes)` on 2026-12-18 before any model was fitted. Data: NLR GenAI Workload Power Profiles (Vercellino et al., arXiv 2604.07345, CC BY 4.0). Job-level evidence only: it can neither confirm nor overturn the site result.

Bars (nb 38 / 38b): E1 skill vs R = 0 ≥ 0.1 and q05 > 0; E2 continuation AUC ≥ 0.65; F1 skill vs best baseline ≥ 0.1 and q05 > 0; F2 AUC gain over size only ≥ 0.05. Guard: < 100 evaluation or < 200 fit triggers -> GATE NOT COMPUTED. Split by run (first 70 % of runs fit, last 30 % evaluate); q05 from a bootstrap over evaluation runs (300 reps). Holm within the family "GenAI node level" over the computed E1 and F1 cells (family size 2).

## Gate table (single node, controlled benchmark runs, H100)

| family | group | θ | fit runs / triggers | eval runs / triggers | eval runs are | E1 skill (q05) | E1 | E2 AUC | E2 | F1 skill vs best (q05), best | F1 | F2 gain (size-only AUC) | F2 | Holm p E1 / F1 | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GenAI node level | Training | type q99 | 29 / 60 | 12 / 52 | stable_diffusion |  () |  |  |  |  (),  |  |  () |  |  /  | GATE NOT COMPUTED |
| GenAI node level | Training | MIT 0.125 | 29 / 1943 | 12 / 289 | stable_diffusion | 0.125 (-0.186) | fail | 0.858 | pass | 0.019 (-0.245), B2_constant | fail | 0.493 (0.365) | pass | 0.508 / 0.508 | computed |
| GenAI node level | Inference offline | type q99 | 840 / 0 | 360 / 0 | Inference offline |  () |  |  |  |  (),  |  |  () |  |  /  | GATE NOT COMPUTED |
| GenAI node level | Inference offline | MIT 0.125 | 840 / 0 | 360 / 0 | Inference offline |  () |  |  |  |  (),  |  |  () |  |  /  | GATE NOT COMPUTED |
| GenAI node level | Inference online (finite + rate) | type q99 | 858 / 0 | 368 / 51 | Inference online finite, Inference online rate |  () |  |  |  |  (),  |  |  () |  |  /  | GATE NOT COMPUTED |
| GenAI node level | Inference online (finite + rate) | MIT 0.125 | 858 / 0 | 368 / 53 | Inference online finite, Inference online rate |  () |  |  |  |  (),  |  |  () |  |  /  | GATE NOT COMPUTED |
| secondary (not gated) | Training | type q99 | 29 / 100 | 12 / 12 | llama2_70b_lora, stable_diffusion |  () |  |  |  |  (),  |  |  () |  |  /  | GATE NOT COMPUTED |
| secondary (not gated) | Training | MIT 0.125 | 29 / 1951 | 12 / 281 | llama2_70b_lora, stable_diffusion | 0.258 (0.208) | pass | 0.688 | pass | -0.074 (-0.169), B1_fixed_share | fail | 0.267 (0.421) | pass |  /  | computed |

## Reading (single node, controlled benchmark runs, H100)

- Only one gated cell can be computed: Training at θ = MIT 0.125 (289 evaluation triggers in 12 runs, all stable_diffusion; fit on 29 runs, mostly Llama-2 LoRA). Every other cell has too few triggers (short inference runs, or the high type-q99 bar).
- E1 fail: skill 0.125 vs R = 0, but q05 -0.186 (Holm p 0.508). F1 fail: 0.019 vs the best fall-back (B2_constant), q05 -0.245. So the first 5 s of a ramp inside a training job do not predict the size of the rest of the minute in this test.
- E2 pass (AUC 0.858) and F2 pass (gain 0.493): whether the ramp continues is told from the first 5 s, beyond its size. Caution: the size-only AUC is 0.365, below chance (fit mostly on LoRA, evaluated on SD), so part of the F2 gain comes from the size-only model being worse than chance; the model's own margin above 0.5 is 0.358.
- No E1 / F1 cell survives Holm.
- Secondary, NOT gated (70 / 30 inside each training model, θ = 0.125, 281 evaluation triggers): E1 skill 0.258 (q05 0.208, ridge), F1 -0.074 (q05 -0.169, best B1_fixed_share), E2 AUC 0.688, F2 gain 0.267. When fit and evaluation share the workload, part of the remaining change is predictable, but not beyond the fall-back (F1 0.019 in the gated split, -0.074 here; neither passes).
- Compared with MIT (nb 38 / 38b / 44: E1, E2, F1, F2 all pass at the site): inside one training job the direction result repeats, the size result does not. This is job-level and says nothing about sites.

## What this does NOT show

- Single node, controlled benchmark runs, no queueing, no other jobs, no cooling; not a site.
- One computable gated cell, 12 evaluation runs of one model (Stable Diffusion); the run-bootstrap has 12 units.
- Inference: no gate (offline and online-finite runs are too short for the fixed trigger window; online-rate has about 50 triggers).
- The trigger bar uses the run's mean power (known only after the run); the features do not.
- The family is kept here, not yet merged into `scripts/gate_table.py` (spec note 7).
