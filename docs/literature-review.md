# Literature review: predictability of power ramps in GPU / HPC data centers

Written 2026-12-01 for the current paper direction: what job / scheduler information can and cannot predict about
site power ramps, across three sites (MIT Supercloud TX-Gaia, CINECA Marconi100 / PM100, OLCF Summit / ClusterWise).
Earlier per-paper notes (dataset papers, quantum ML, conformal inference) are in `docs/literature.md`; this file does
not repeat them.

**How it was made.** Web searches (Nov–Dec 2026) plus full-text reads of the closest works. Status marks:
- **[read]**: full text or the HTML version read; numbers quoted from the paper.
- **[abstract]**: only the abstract or a search summary was seen. Check the paper before citing any number from these.

Many arXiv works below are 2026 preprints without peer review. Check their status again before submission.

---

## 1. Why ramps matter: AI / HPC load and the grid

| Work | Status | What it says | Relation to us |
|---|---|---|---|
| Choukse et al., "Power Stabilization for AI Training Datacenters", arXiv 2508.14318 (Microsoft / OpenAI / NVIDIA) | [read earlier, `docs/papers/20_*`] | Synchronous training swings whole-site power; grid concern band ~0.1–20 Hz; mitigations are software (power floors / dummy work), GPU firmware (GB200 power smoothing) and on-site storage. The software floor costs energy (about 10 % at a high floor setting). | Mitigation costs energy. That is why *knowing ahead* when a ramp comes has value. |
| Mughees, Li, Chen, Li, "AI Data Centers Meet Electrical Grids: A Review…", arXiv 2610.09060 (U. Alberta) | [read: §I–III-B; rest from a summary] | "These scheduler-generated transitions have temporal structure that the facility operator can anticipate" (§II-A). Storage helps most when "pre-positioned ahead of a load transition rather than dispatched after one" (§II-B). Inference load is called stochastic, not scheduler-induced. Research needs (abstract): dynamic load models, high-bandwidth telemetry, grid-aware scheduling, valuing flexible demand. | States as an assumption what we test empirically: whether scheduler transitions are anticipable, and at which scale. |
| Chaudhary, Abdelkader, Pei, Benidris, Mitra, "Spatial Load Correlation in AI Data-Center-Dominated Power Systems", arXiv 2606.13853, IEEE PES GM 2026 (Michigan State) | [read] | Var(sum) = N σ² [1 + (N−1) ρ₀]. Correlation stops the smoothing by aggregation (N = 10, ρ₀ = 0.3 → 3.7× the independent variance). RTDS simulation, IEEE 39-bus, 3 sites with ρ ≈ 0.4 *imposed*, no measured traces. Future work: empirical validation with measured data. | Same diversification algebra as our site rule, at the multi-site level. We bring measured data at the job / node-group level. |
| NERC, Incident Review "Considering Simultaneous Voltage-Sensitive Load Reductions" (July 2024, ~1,500 MW of data-center load lost in N. Virginia) and later events (~1,800 MW, Feb 2025); NERC Large Loads Task Force | [abstract] | Large loads tripping or swinging together are now a reliability topic. | Motivation only. Our ramps are minute- and second-scale job effects, not fault ride-through. |
| Bates et al., "Electrical Grid and Supercomputing Centers…" (2015, EE HPC WG); "Grid Accommodation of Dynamic HPC Demand" (ICPP Workshops 2019) | [abstract] | Intra-hour swings of large HPC sites can exceed 8 MW. Summit peak 13 MW. Next systems ≥ 30 MW with up to 20 MW dynamic change between 15 ms and seconds. Some utilities set ramp-rate limits. | Older HPC-side motivation: the problem predates AI training. |
| Other 2026 grid papers: EasyRider (arXiv 2604.15522), hybrid storage with predictive control (arXiv 2606.04869), Bayesian hybrid storage (arXiv 2611.03436), storage review (arXiv 2603.00415), grid-aware specifications (arXiv 2609.18888), forced oscillations (TechRxiv 2025), Zhu et al. wide-area oscillations (IEEE TPWRS 2026) | [abstract] | Mostly *control / storage* answers to swings. Several assume a load forecast or a short preview. | Our results bound what such a preview can contain at each scale. |

**Gap 1.** The grid literature *assumes* that scheduler events make AI / HPC ramps anticipable. None of it measures how
much of a ramp is anticipable from job information, or how this changes with site size.

---

## 2. Measured power dynamics of large HPC systems (Summit, Frontier, Marconi100)

| Work | Status | Key content |
|---|---|---|
| Shin, Oles, Karimi, Ellis, Wang, "Revealing Power, Energy and Thermal Dynamics of a 200PF Pre-Exascale Supercomputer", SC'21 (doi 10.1145/3458817.3476188; OSTI 1833956) | [read] | All 4,626 Summit nodes, >100 metrics at 1 Hz, all of 2020; >840k jobs. System idle ~2.5 MW, peak ~13 MW. "Large power swings that range from 4MW to 7MW do happen in a few tens of seconds" but are rare and come from the larger job classes. 96.9 % of jobs have no rising or falling edge (edge = >868 W per node). Key quote: "power prediction is most likely improbable with the power consumption history alone"; they propose job / user fingerprints from the queue to make it "more feasible". |
| Li, Karimi, Shin, Qi, Wang, "The Challenge of Disproportionate Importance of Temporal Features in Predicting HPC Power Consumption" (ORNL / UTK work-in-progress, ~2021; OSTI 1820790) | [read] | LSTM on one year (2020) of Summit cluster power. Good overall RMSE / MAPE but "it would fail at predicting the power swings"; predictions lag at swings. Swings (>3 MW class) are <2 % of samples. Future work they name: (1) identify swings "at an early stage", (2) "correlate the power consumption with job features from job scheduler allocation". |
| Karimi, Sattar, Shin, Wang, job power-profile clustering / open-set classification on Summit (arXiv 2402.00729; OSTI 2439873, "Power Profile Monitoring and Tracking Evolution of System-Wide HPC Workloads") | [abstract] | >60k Summit jobs (2021), GAN-based features, clusters of job power shapes; unknown profiles identified with >85 % accuracy. Job-level shapes, not site ramps. |
| Frontier energy-efficiency analyses (OSTI 2538585) | [abstract] | Exascale successor; same kind of facility-level analysis. |
| Borghesi et al., M100 dataset, *Scientific Data* 2023; Antici et al., PM100, SC-W 2023 (Zenodo 10127767: 231,116 jobs, May–Oct 2020) | [read earlier] | Our PM100 source. |
| ClusterWise (Hugging Face) from the ORNL Summit dataset, DOI 10.13139/OLCF/1861393, CC BY 4.0 | [read earlier] | Our Summit source (10-s node power). |

**Gap 2. This is our strongest positioning.** The ORNL group stated two hypotheses for Summit in 2021:
- swings may be detectable early;
- job-scheduler information should make them predictable.

We found no later paper that tested either on Summit. Our notebooks test both, under fixed gates:
- Job ends do not help at Summit (nb 41), but they do at PM100 (nb 31 / 41b, without wall-time limits).
- Early detection fails at Summit at 10 s (nb 42), but passes at MIT at the same 10 s (nb 42b). So the difference is not the resolution.

This answers an open question that the data owners themselves posed. The answer is mostly negative at Summit's scale
and positive at small sites.

---

## 3. Short-term forecasting of AI data-center / GPU-cluster power (mostly MIT Supercloud)

| Work | Status | Data / setting | Main finding | Difference from us |
|---|---|---|---|---|
| Yao, Lin, Zhao, Yue, Wang, "Grid-Oriented Probabilistic Load Forecasting for AI Data Centers", arXiv 2611.08929 (SMU / UT Arlington / BNL), 6 Nov 2026, code on GitHub | [read, HTML] | MIT TX-Gaia, 448 GPUs, 1-min GPU IT power (idle GPUs set to 40 W). Train Mar–Jun, val Jul, test Aug–Sep 2021. Tasks: 5-min → 1 h, 15-min → 4 h, 1-h → 24 h. | Persistence has the lowest MAE at 5- and 15-min resolution (e.g. 0.738 vs TCN 0.747 kW). The TCN has the lowest CRPS (0.438 / 0.741 / 1.462 kW). Ramps are scored only as distribution statistics of 200 scenarios (PIT / KS), with no threshold events. Changes in allocated GPUs "explain only 31% of the variance of 5-min power changes". Reserve cost −7.4 to −10.6 % with Schaake-shuffle scenarios. | **Closest competitor.** Single site. Job information only as aggregates (allocated / queued GPU fraction). No per-job end prediction, no early detection after onset, no sub-minute data, no multi-site scale analysis. Their 31 % agrees with our decomposition (most change comes from within running jobs). Cite as consistent evidence. |
| "Short-Term Load Forecasting for AI-Data Center", arXiv 2503.07756 (U. Alberta, IEEE PES GM 2025) | [read earlier, `docs/literature.md` §2] | MIT, 1 s, 300-step lookback, 90-s horizon; LSTM / GRU / CNN. | R² ≈ 0.96, but no persistence baseline. All models lag at spikes. | Shows the "no fair baseline" problem that our B1–B3 baselines address. |
| Physics-aware GPU power forecasting (PI-DLinear), arXiv 2605.04074 | [read earlier, `docs/literature.md` §7] | MIT GPU power. | — | Earlier closest work; single site. |
| Knowledge distillation (arXiv 2605.00681); regime-adaptive ensemble (arXiv 2604.27207); federated TCN sub-second forecasting (MDPI 2026); GPR ensemble | [abstract] | Mostly MIT Supercloud. | Accuracy gains over deep baselines. | Single site, usually without a persistence or fair baseline, and without event-level ramp metrics. |
| Chaudhary et al., "A Hierarchical Semi-Markov Load Model for AI Data Centers…", arXiv 2607.12222, CIGRE Grid of the Future 2026 (Sandia-affiliated) | [read, HTML; parts from a summary] | Generative simulator: FIFO scheduling sets busy nodes (minute scale); a within-job semi-Markov chain sets node power (sub-minute). Reference is a *simulated* 10 MW, 2,840-node facility. | Var[N_busy] = E[J] Var[B] + Var[J] E[B]²; concurrency variance dominates. Second-scale σ falls like √(busy nodes) when nodes are independent; synchronous nodes do not average out. Facility mean R² = 0.9997, σ R² = 0.92. | Theory side of our diversification story, and it predicts the √N smoothing. No measured multi-site data and no forecasting. We supply the measured test. |
| LLM-PowerTrace (arXiv 2610.38315); compositional LLM-inference power traces (arXiv 2603.18383) | [abstract] | Synthetic and measured inference traces. | — | Inference workloads, outside our scope. Discuss as a limitation. |

**Gap 3.** All published short-term forecasting work on AI / GPU clusters uses **one site** (almost always MIT
Supercloud). None reports how predictability changes with site size, and none separates job starts, job ends and
within-job changes. The new competitor (2611.08929) even finds persistence best in MAE at short resolutions, which
agrees with our finding that most short-horizon gains need event information.

---

## 4. HPC power prediction from scheduler / job data (job level)

| Work | Status | Content |
|---|---|---|
| Online job-power prediction at CINECA (Unibo group), *FGCS* 2025 | [abstract] | Per-job power from submission features, online learning. Target is job level, not site ramps. |
| Saillant et al. (SLURM job features → energy / power) | [abstract] | Job-level prediction from scheduler fields. |
| Antici et al., NLP + ML on job scripts (Fugaku / M100) | [abstract] | Job power or energy from job-script text. |
| TARDIS (GNN-based power-aware scheduler); S-RAPS digital twin (arXiv 2508.20016); Perlmutter VASP power (arXiv 2604.02158) | [abstract] | Scheduling or simulation that uses predicted job power. |
| Runtime prediction: Hou et al. survey (*Frontiers of Computer Science* 2022); NREL PEARC'23; wall-time policies (arXiv 2610.27755) | [abstract] | User wall-time requests are poor runtime predictors. ML improves on them only partly. |

**Relation.** These papers predict *each job's* power or runtime. We ask the site-level question: does knowing jobs
help predict *site* ramps? Our nb 41b ablation shows the PM100 gain survives without wall-time limits and users. So
the gain is not a runtime-prediction effect.

---

## 5. Aggregation, diversification and predictability (theory we rely on)

| Work | Status | Content |
|---|---|---|
| Sevlian & Rajagopal, scaling law for load-forecast error vs. aggregation level, arXiv 1404.0058 | [abstract] | Relative forecast error falls with the number of aggregated customers, following a scaling law. |
| Predictability of load at aggregation levels, arXiv 1903.10679 | [abstract] | Larger aggregates are smoother and easier to forecast in relative terms. |
| Chaudhary et al. 2026 (§1) and Chaudhary et al. 2026 (§3) | [read] | Correlation, or synchronous jobs, stops the smoothing. |

**Our contribution here.** Classic aggregation results say that larger aggregates are *easier* to forecast in
*relative level* terms. We look at a different target: ramp *events* and the *gain over fair baselines*. There we
expect the opposite: in a large site, many independent jobs make each ramp the sum of many small causes, so no single
job event explains it. The cross-site site rule gave ρ = −0.66 (p = 0.008); within a site it was not shown. The
sub-site test (nb 45 / 46, gate S1 / S2 fixed in `project-archive/03-plans/subsite-scale.md`) is the direct test.
Whatever S1 / S2 gives, write the result against these papers.

---

## 6. Ramp forecasting and early detection (methods side)

| Work | Status | Content |
|---|---|---|
| Wind / solar ramp forecasting reviews: Gallego-Castillo et al. (*RSER* 2015); Energies 2025 review (doi 10.3390/en18133290); wind ramp early warning (arXiv 2603.22326) | [abstract] | Ramps as threshold events. Scoring by event metrics (POD, false alarms, timing). Most effort is on generation. |
| Online change-point detection: CUSUM / BOCPD; PMU-based early warning (Jonckheere et al.); slow load-ramp detection (NSF PAR 10356518) | [abstract] | Detection with a fixed false-alarm rate. Ramps are rarely the target on the load side. |

**Relation.** Our early-detection design is a trigger at the train q99 of |ΔP| with a refractory period, then
predicting the remaining change. It is closer to "nowcasting the rest of a ramp after onset" than to classic
change-point detection. We found no prior work on this for data-center load. Say so carefully ("we are not aware
of …").

---

## 7. Evaluation practice

| Work | Status | Use |
|---|---|---|
| Hofman, Chatzimparmpas, Sharma, Watts, Hullman, "Pre-registration for Predictive Modeling", arXiv 2311.18807 (2023) | [abstract] | Template: fix the question, splits, metrics and baselines before touching the test set. Supports our "gate fixed before each run" practice. Cite it in the methods. |
| Meyer et al., foundation-model leakage (arXiv 2510.13654); Bowles et al. QML benchmarking (arXiv 2403.07059) | [read earlier, `docs/literature.md`] | Fair baselines, leakage. |
| Day-block bootstrap; multiple-testing control (Holm / Benjamini–Hochberg) | — | Still to do: a table of all gates with a correction across them (open item in `project-archive/03-plans/paper-strength.md`). |

---

## 8. Summary: where our paper sits

1. **Open question from the data owners.** Shin et al. (SC'21) and Li et al. (ORNL) said Summit swings are not
   predictable from power history alone. They proposed early detection and job-scheduler features. We test both,
   under fixed gates, and find they do not help at Summit. They do help at small sites.
2. **Multi-site with measured data.** Every AI / GPU-cluster forecasting paper we found uses one site. We use three
   sites spanning about 30 kW to 5 MW.
3. **Decomposition.** Site changes are split into job starts, job ends and within-job changes. This matches the
   competitor's 31 % finding (2611.08929) and extends it across sites.
4. **Scale / diversification.** Theory papers predict that correlation stops smoothing (2606.13853) or that
   independent nodes average out (2607.12222). We give a measured, gated test (site rule; sub-sites in nb 46).
5. **Fair baselines and pre-set gates.** Many competitors lack a persistence or fair baseline (2503.07756), and
   persistence wins in MAE in the newest one (2611.08929).

**Risks found in the search.**
- 2611.08929 (Nov 2026) is close and recent. Cite it, and stress the differences: multi-site, event-level, job ends,
  early detection.
- The positive results are only at small sites. The paper must be framed as "where and why predictability exists",
  not as a forecasting win.
- Inference workloads (LLM serving) are not covered by any of our sites. State this as a limitation.

## Sources (main)
- https://arxiv.org/abs/2611.08929
- https://arxiv.org/abs/2607.12222
- https://arxiv.org/abs/2606.13853
- https://arxiv.org/abs/2610.09060
- https://arxiv.org/abs/2508.14318
- https://arxiv.org/abs/2503.07756
- https://www.osti.gov/servlets/purl/1833956 (Shin et al., SC'21)
- https://www.osti.gov/servlets/purl/1820790 (Li et al., ORNL)
- https://arxiv.org/abs/2402.00729
- https://www.osti.gov/biblio/2439873
- https://datacenters.lbl.gov/sites/default/files/Grid%20Accommodation%20of%20Dynamic%20HPC%20Demand%20%281%29.pdf
- https://datacenters.lbl.gov/sites/default/files/Bates2015_Article_ElectricalGridAndSupercomputin.pdf
- https://arxiv.org/abs/1404.0058
- https://arxiv.org/abs/1903.10679
- https://arxiv.org/abs/2311.18807
- https://arxiv.org/abs/2108.02037
- https://zenodo.org/records/10127767
- https://doi.org/10.13139/OLCF/1861393
