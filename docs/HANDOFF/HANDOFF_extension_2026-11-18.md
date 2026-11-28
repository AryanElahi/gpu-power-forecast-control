# HANDOFF — extension phase, 18 November 2026 (supervisor-meeting preparation)

Continues `claude/HANDOFF_week8_delivery.md` (claude.ai Project), `claude/NOTE_extension_session1_2026-11-14.md`,
`claude/NOTE_ramp_atlas_results_2026-11-16.md` and the repo archive `project-archive/` (on the Mac, git-ignored).
Later files override earlier ones. **Read `project-archive/00-start-here.md` first in a new chat; this file is
the long version of what happened up to 18 Nov 2026 11:40 London.**

## 0. One-paragraph state

Bachelor project of Aryan (EE / control): minute-level forecasting of the GPU power of the MIT Supercloud
cluster (448 V100, ~25–45 kW, 2021) with classical, foundation and hybrid-quantum models, conformal intervals
and battery MPC. The 8-week project was delivered on 14 Oct 2026. The extension (from 14 Nov) aims at ramps
(sudden load changes). The ramp atlas (notebook 28, Colab) finished on 16 Nov: only 5–10 % of ramp power was
knowable from the Slurm scheduler; 50–93 % comes from changes inside jobs already running. On 18 Nov the
assistant prepared a supervisor meeting (slides + Persian study document + Persian model-comparison doc).
**Changes of direction on 18 Nov (student):** (1) battery / supercapacitor work is paused ("leave it for now");
(2) the student now plans to **run the trained model on a real quantum computer** (reverses the 14 Nov
"no real-hardware run" recommendation); (3) the student wants to **use several data sources**. The outcome of
today's supervisor meeting is not known yet. Next technical step is still notebook 29 (job-level ramp diagnosis).

## 1. Documents and artifacts (all private until the student shares them)

| What | Link / id | Notes |
|---|---|---|
| Slide deck, 14 slides, English (Slides type) | https://claude.ai/artifact/9G5vYFe5PXgRhFCSBaJVaF — slug `42e44cbe-e51c-46c4-9ce9-11e080ef0130`, live version `1795001114-d83b` | Files `project/deck.json`, `project/deck.css`, `project/slides/<id>.html`. **Speaker notes were removed on purpose (student, 11:23);** the spoken text lives in the study document. Order: cover, week, problem, compare, allmodels, quantum, qhw, atlas, bigdata, compute, sources, next, ask, refs. A text copy of every slide is in `project-archive/05-meeting-2026-11-18/slides_text.md` |
| Study document "متن آمادگی ارائه — جلسه‌ی ۱۸ نوامبر" (Persian, Claude Doc) | https://claude.ai/artifact/UBxCDYccqGAKTn7MgpAQVf — doc `dc2e3216-3571-48cb-ad14-487c62d9be72`, body node `2a6a633b-d8cb`, rev 10 | **Shortened at 11:46 on the student's request ("too long; say what to say on each slide; 2–3 pages")**: 3 key messages; per slide 1–6 short bullet sentences to say; short Q&A (6 items). The long version (glossary, long scripts, detailed multi-source section) is gone from the doc; the long scripts are in `project-archive/05-meeting-2026-11-18/spoken_script_fa.md` and the multi-source detail in `project-archive/03-plans/multi-source-data.md` |
| Model-comparison doc, Persian, simple language (18 Nov) | https://claude.ai/artifact/LuDBqCjnZYiF3LbjXhi3iF — doc `a127d228-4266-4e2c-80ba-6ad66efde9c8` | Comparison with paper models + improvement ideas. Its chart label "GRU" is actually `gru_uni` |
| Comprehensive comparison report (12 Nov) | https://claude.ai/artifact/MUNFXBJBEc2wsyTjE6t9bY | see `claude/NOTE_model_comparison_report_2026-11-12.md` |
| Earlier delivery documents | see `claude/HANDOFF_week8_delivery.md` | final report, EE results report, 24-slide delivery deck |

Editing notes: the deck is edited by changing the slide files and republishing with `publish_files`
(`mode: "patch"`, `base_version` = live version). The assistant's working copy of the deck was only in its own
workspace and is gone in a new chat: read the files back with the artifact tools (`list_files` / `read_file`)
before editing. Slide fit was checked by rendering each slide at 1920×1080 with Playwright + Chrome and keeping
content above the `.source` line (~950–980 px). The Docs tool edits the study document by block id; read it
first (`read` with `sinceRev` 10).

## 2. Numbers used in the meeting (all from frozen files; test month = September 2021)

Skill = % lower MAE than persistence, test split, 3 seeds (`reports/week6/benchmark_test_all.csv`):

| Model | h1 | h5 | h15 |
|---|---|---|---|
| LightGBM + scheduler covariates (`lightgbm_cov`, ours, best) | 11.4 | 9.0 | 6.2 |
| LightGBM without scheduler info | 6.4 | 4.6 | 3.3 |
| GRU [1] (computed from 12 Nov report percentages; ±0.1) | 5.5 | 4.1 | 3.1 |
| PatchTST [2] | 4.8 | 3.9 | 2.9 |
| LSTM [1] (Alberta paper model) | 4.3 | 3.7 | 2.8 |
| Hybrid quantum QNN (ours, 287 parameters, 4 qubits) | 2.0 | 3.4 | 2.9 |
| Quantum reservoir QRC (ours) | 1.6 | 2.2 | 1.5 |
| NLinear [2] (computed, ±0.1) | 1.0 | 0.0 | 1.2 |
| DLinear [2] (base of PI-DLinear) | 0.3 | 0.4 | 1.2 |

- Persistence R² = 0.9957 → R² is not informative here; papers [1], [2] report neither persistence nor tests.
- Quantum: gap to a matched classical control (same model, classical layer with the same parameter count) ≤ 1.1 %, mostly not significant; entanglement ablation no stable effect; QRC ≈ random-features control. Quantum papers' 40–62 % gains are against larger untuned rivals or tiny data (e.g. 15 h, 128 samples).
- Qubit sweep: accuracy falls beyond 4 qubits; gradient variance shrinks ~1000× from 2 to 8 qubits (barren plateau).
- Rigetti Cepheus-1-108Q gate error ≈ 3× the noise we simulated.
- Ramp atlas (train + val only): knowable at t 5 / 10 / 10 %; running older jobs 93 / 68 / 50 % (severe p99 94 / 79 / 68 %); telemetry gaps 0 %; 109,946 files, 86.9 M stream-minutes, identity error ≤ 4e-11 W.
- Big data: modelling data ~300k minutes / 48 MB; raw 2.3 TB read once; PatchTST (75k params) did not beat LightGBM.
- Compute: HPC centre not possible (student asked); free Colab 12.7 GB RAM / 107 GB disk; atlas ran with 0 failures; rerun ~10 min; Colab Pro ~$10/month not needed.

References on the slides: [1] Short-Term Load Forecasting for AI-Data Center, IEEE PES GM 2025, arXiv:2503.07756;
[2] A Physics-Aware Framework for Short-Term GPU Power Forecasting (PI-DLinear), arXiv:2605.04074;
[3] WISER + E.ON, Hybrid Quantum-Classical ML for Multi-Output Forecasting at Utility Scale, arXiv:2605.24252;
[4] Kaseb et al., Quantum neural networks for power flow analysis, EPSR 2024, doi:10.1016/j.epsr.2024.110677;
[5] Photovoltaic power forecasting using quantum machine learning, Solar Energy 2025, arXiv:2312.16379;
[6] Bowles, Ahmed, Schuld, Better than classical?, arXiv:2403.07059; [7] McClean et al., Nat. Commun. 9, 4812 (2018);
[8] Cerezo et al., Nat. Commun. 16, 7907 (2025); [9] Rigetti Cepheus-1-108Q release (Quantum Computing Report, 2026);
[10] Samsi et al., The MIT Supercloud Dataset, IEEE HPEC 2021, arXiv:2108.02037; [11] Antici et al., PM100, Zenodo 8129258;
[12] Clark, NLR HPC Eagle Node Power Data, NREL/OEDI 8615 (2026); [13] NLR HPC Facility PUE Data, NREL (2026);
[14] Vercellino et al., Measurement of Generative AI Workload Power Profiles…, arXiv:2604.07345 (2026).

## 3. Decisions of 18 Nov

1. **Battery / supercapacitor paused** (student: "کلا بحث باتری و خازنه اینا رو ول کن فعلا"). Removed from slides (problem, next steps 4–5, question 2, reference Ko et al. arXiv:2512.08076) and from the study doc. Earlier MPC results stay valid; only the next-phase storage work is on hold.
2. **Real-quantum-hardware run planned** (student: "بگو که برنامه داریم برنامه رو روی کامپیوتر کوانتومی واقعی هم اجرا کنیم"). Purpose: measure the real-hardware drop and validate the noise model — NOT to show advantage. Plan: `project-archive/03-plans/real-quantum-hardware-run.md`.
3. **Several data sources** (student, 11:23). Purpose: new information (second site, whole-building power, modern AI loads), not more of the same. Plan: `project-archive/03-plans/multi-source-data.md`.
4. Slides: English; speaker notes removed; spoken text in the Persian study doc. Paper names and sources are written wherever a paper is cited.
5. Wording kept on the quantum slide: "Its real strength is small size (287 parameters), not being quantum: a classical network of the same size does the same." The shortened study doc (rev 10) says the same for slide 6: small (287 parameters), but a same-size classical network does the same.

## 4. Explanations given (for reuse)

- **Parameters:** tunable numbers of a model (like filter coefficients). QNN 287 vs PatchTST ~75k; at h15 similar skill. A classical net with the same 287 parameters matches it (≤1.1 %), so small size is a property of the problem (information-limited), not a quantum advantage.
- **Real QPU run:** inference only, with weights trained in simulation; 100–200 validation points (not the test month); ~1000 shots per point; compare ideal simulator vs our noisy simulator vs hardware; measure output agreement and skill drop; optional readout-error mitigation.
- **Access/cost (checked 18 Nov, may change):** IBM Quantum Open Plan free, 10 min QPU time per 28 days; 2026 promotion: users who use 20 min in 12 months can get 180 min for the next 12 months; Pay-As-You-Go $96/min ($1.60/s). One 1024-shot circuit ≈ 100–200 ms QPU time (informal estimate) → 200 points ≈ 20–40 s. Amazon Braket Rigetti Cepheus: $0.30 per task + $0.000425 per shot → 200 points × 1000 shots ≈ $145 (assistant's arithmetic).
- **Training on hardware:** full training impossible in practice: parameter-shift needs 2 circuit runs per circuit angle; with 24 circuit angles (3 × 4 qubits × 2 layers: `circuit_param_count()` in `src/models/quantum.py`, StronglyEntanglingLayers, defaults n_qubits=4, n_layers=2, data re-uploading; checked 18 Nov) ≈ 50 circuits per sample × ~200k samples × ~20 epochs ≈ 2×10⁸ circuits → hundreds of days, millions of dollars. Feasible: (a) noise-aware training in simulation using the device's published noise model (free, recommended); (b) small fine-tuning on hardware (e.g. 50 samples × 50 circuits × 10 steps ≈ 25k circuits ≈ 1 h, fits the 180-min promotion); (c) SPSA optimiser (2 runs per step regardless of parameter count). The other 263 of the 287 parameters are the classical layers before/after the circuit. Matched control = `MLPBlock` with `matched_hidden()` (same file).

## 5. Data-source facts (checked 18 Nov)

- PM100 (CINECA Marconi100, Italy): 231,116 jobs, May–Oct 2020, per-job power at node, CPU and memory level, Parquet; Zenodo DOI 10.5281/zenodo.8129257 (records 8129258, v3 10127767); paper Antici et al. 2023, doi 10.1145/3624062.3624263; code github.com/francescoantici/PM100-data. Marconi100 nodes have V100 GPUs (assistant's knowledge, verify on the dataset card).
- NLR (formerly NREL) HPC Eagle Node Power Data: iLO power of all Eagle nodes (2,000-node, 8 PF system, operated 2019–2024), 1-min snapshots, Hive/Parquet, CC BY 4.0; OEDI 8615 / data.nrel.gov/submissions/288. Job information alongside: NOT checked.
- NLR HPC Eagle GPU Node Metrics: 6 representative GPU nodes (2 CPU + 2 GPU each), Ganglia metrics incl. per-GPU power and iLO power; OEDI 8617.
- NLR HPC Facility PUE Data (ESIF data centre): it_power_kw, hvac_kw, pump_kw, plug_and_light_kw, pue, energy reuse. Time resolution not checked.
- Dataset of Generative AI Workload Power Profiles (OEDI 8651, CC BY 4.0, arXiv 2604.07345): H100 on Kestrel, 5/10 Hz, controlled runs; facility profiles are model output. Zip 1022.8 MB on data.nlr.gov — server was down (503) on 14 and 15 Nov; still not downloaded.
- Also candidate (14 Nov): ClusterWise (OLCF Summit, V100, CC BY 4.0, 240 GB).
- Size warning: Eagle all nodes ≈ 2,000 × ~5 years × 1-min ≈ 5×10⁹ rows → process in chunks on Colab, start with the cluster total or one year.

## 6. What the student still has to do

1. Present today; afterwards write down the supervisor's answers to the 4 questions (main direction = ramps?; which quantum computer is accessible: university / IBM Quantum / Amazon Braket?; PM100 first or hardware run first?; final output paper or thesis chapters?) and bring them to the next chat.
2. Share the slides / study doc from their Share menus if needed (private now).
3. Delete the empty folders `reports atlas /figures` and `reports 2/…` at the repo root (left from 16 Nov).
4. Optionally create an IBM Quantum account (Open Plan) once the supervisor agrees.

## 7. Next steps for the assistant (in order, unless the supervisor's answers change it)

1. Notebook 29 — job-level ramp diagnosis (Colab, reuses `atlas_work/batches/`), gate as in `00-start-here.md`.
2. Depending on the gate: job-level telemetry features and/or second-scale pilot (10 s / 1 s).
3. Real-QPU run (plan file), after the supervisor's answer and the student's IBM account.
4. Multi-source data: dataset registry + adapter for PM100 first (plan file).
5. Housekeeping: `docs/CODE_MAP.md` + README for `src/analysis/` and notebooks 28–29; NREL GenAI zip retry.
