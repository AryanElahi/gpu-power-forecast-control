# Dataset registry

One row per data source used or planned. Facts were checked on the dataset card or on the file itself on the date shown.
Raw data never goes into Git (`data/*` and `*.parquet` are ignored).

| Source | Site / hardware | What is measured | Resolution | Job log | Period | Size | Licence | Location | Status | Role |
|---|---|---|---|---|---|---|---|---|---|---|
| MIT Supercloud (Samsi et al. 2021) | MIT Lincoln Lab TX-GAIA, 448 V100 GPUs | per-GPU power (nvidia-smi), summed to cluster GPU power | ~100 ms → 1 min | Slurm log (submit/start/end, time limit, state, GPUs, user) | 2021 (Feb–Oct used) | 2,269.5 GiB raw; 1-min streams ~2 GB | CC BY-NC-ND 4.0 | raw on Google Drive; `data/processed/model_dataset.parquet` | in use (main site) | forecasting benchmark, ramp atlas (nb 28), job-level ramps (nb 29) |
| PM100 (Antici et al. 2023, Zenodo 10.5281/zenodo.8129257, v3 record 10127767) | CINECA Marconi100, ~980 IBM Power9 nodes with 4 V100 each | per-job node power (summed over the job's nodes, W), plus CPU and memory power | 20 s | in the same table: submit/start/end (UTC), time limit (min, ≤ 1,440), state, nodes, GPUs, user | 2020-05-05 → 2020-10-13 | `job_table.parquet` 287.2 MB, 231,238 jobs, 477 users | CC BY 4.0 | `data/raw/pm100/job_table.parquet` (md5 cf85f171a5ed5ff1d951d93f9bcbc6ef) | adapter `src/analysis/pm100.py`, notebook `30_pm100_ramps.ipynb` (2026-11-26) | second site: does the ramp result hold elsewhere? |
| ClusterWise (Hugging Face MachaParfait/ClusterWise, doi:10.57967/hf/9384; data from OLCF Summit) | ORNL Summit, ~4,600 nodes (4,626 hosts seen), 6 V100 + 2 Power9 per node | per-GPU and per-CPU DC power (W), per-node AC input power of 2 supplies (W), GPU/CPU temperatures, GPU failure labels (xid) | 10 s (checked on 2021-08-01; ORNL's release states 10 s / 1 min means of 1 Hz measurements) | per row: allocation_id, job_begin_time, job_end_time only (no submit time, time limit, end state, user) | 5 month segments: 2020-01 (28 days), 2020-08 (31), 2021-02 (28), 2021-08 (24), 2022-01 (31) | 206 GiB, one parquet per day (~1.0–1.7 GiB) | CC BY 4.0 | HF direct download, no login | third site, started 2026-11-30: notebooks 39 (download + reduce on Colab) and 40 (ramp atlas) written; reduced days on Drive `dcpower/summit/days/` | third site: ramp atlas, job-end test (weaker features), 10-s ramps |
| NLR (ex-NREL) Eagle node power (OEDI 8615) | NREL Eagle, ~2,000 nodes | iLO node power | 1 min | not checked | 2019–2024 | very large (≈ 5×10⁹ rows) | CC BY 4.0 | — | planned | many ramps over years |
| NLR HPC facility PUE | NREL ESIF data centre | IT, HVAC, pump, plug/light kW, PUE | not checked | no | not checked | small | not checked | — | planned | whole-building power |
| NLR GenAI workload power profiles (OEDI 8651) | NREL Kestrel, H100 | per-GPU power of controlled LLM runs | 5–10 Hz | no (benchmark runs) | 2025–26 | zip 1022.8 MB | CC BY 4.0 | — | planned (zip download still 503 on 2026-11-30: "Data Catalog is offline for maintenance"; OEDI page OK) | modern job shapes; not a forecasting benchmark |

## PM100 notes (checked on the file, 2026-11-26)
- Only jobs that ran **exclusively** on their nodes are included. They occupy on average 397 of ~980 nodes (median 386, p95 784, max 918), so the summed series is the power of exclusive jobs (~40 % of the machine), not whole-machine power.
- The v3 Zenodo page states 231,116 jobs; the file with the v3 checksum has 231,238 rows (the v1 count). `job_id` is unique.
- `node_power_consumption` grows linearly with `num_nodes_alloc` (≈ 690–720 W per node): values are summed over the job's nodes; unit W (inference).
- Samples are 20 s apart (median run_time / samples = 19.9 s). The adapter assumes sample k is at `start_time + 20 k` (timestamps are not stored). About 5 % of jobs longer than 10 min have up to ~180 fewer samples than run_time / 20; minutes where such jobs carry > 2 % of the power are marked invalid.
- Six stretches of ≥ 30 min without any running job (2020-05-14 5:41 UTC 110 h, 06-11 13 h, 07-16 15 h, 08-01 69 h, 08-09 51 h, 09-29 9 h): treated as data holes (invalid minutes).
- States: COMPLETED 180,310; FAILED 29,840; CANCELLED 11,218; TIMEOUT 8,689; OUT_OF_MEMORY 1,011; NODE_FAIL 170. 20,665 jobs use no GPU (included: the series is node power).

## ClusterWise notes (checked 2026-11-28, Hugging Face API file list + remote schema read of 202108/20210801.parquet)
- Columns: timestamp (ms), hostname, node_state, p{0,1}_gpu{0,1,2}_power, p{0,1}_power, gpu0–5 core/mem temp, ps{0,1}_input_power, yymmdd, job_begin_time, job_end_time, allocation_id, label, xid, CPU temp min/mean/max.
- One row per node per 10 s (first 20,000 rows: 4,626 hosts × 5 timestamps 00:00:00–00:00:40, step 10 s). allocation_id 0 = no job.
- Months are the same five segments as ORNL's "Long Term Per-Component Power and Thermal Measurements of the OLCF Summit System" (DOI 10.13139/OLCF/1861393, 10 s / 1 min means of 1 Hz data, ~643 GB via Globus); the README does not say ClusterWise is derived from it.
- Job fields are only begin / end / allocation id: the strongest features of the PM100 job-end model (time left to the limit, limit, user's history) are not available. No public Summit scheduler log with requested walltime was found (one with job info was withdrawn for sensitive data).
- Size statements in the README disagree (240 GB / 450 GB); the file list sums to 206 GiB in 142 daily files.

## GenAI workload power profiles notes (checked 2026-11-28, OEDI submission 8651 page)
- 5 / 10 Hz power of GenAI jobs on NLR Kestrel (H100): training vs inference, LLM vs image generation, several
  datasets and node counts; raw/instantaneous and aggregated files with per-profile metadata; plus modelled
  whole-facility profiles (bottom-up, event-driven model).
- Paper: Vercellino et al., "Measurement of Generative AI Workload Power Profiles for Whole-Facility Data Center
  Infrastructure Planning", arXiv:2604.07345 (2026).
- Download link `https://data.nlr.gov/system/files/312/1775845072-dataset.zip` returned 503 again on 2026-11-28. The
  "Dataset repository" link is `https://data.nlr.gov/submissions/312` (same host, whole site 503 on 2026-11-28); the
  Azure CLI field on the OEDI page is empty; not in the public OEDI S3 data lake (`oedi-data-lake`); the arXiv page
  links no mirror. Only source: data.nlr.gov → retry later, or ask the authors (Vercellino et al.).
- Retried 2026-11-30: zip and `data.nlr.gov/submissions/312` both 503 ("Data Catalog is offline for maintenance");
  OEDI page 8651 lists only data.nlr.gov links; data.gov catalog entries point back to the same zip; web search found
  no third-party mirror. Possible alternative seen in the search, not checked: "LLM-PowerTrace: A Dataset of
  Time-Resolved GPU Power Traces for AI Compute" (arXiv 2610.38315).

## LLM-PowerTrace notes (checked 2026-11-30, arXiv 2610.38315 v1 page and HTML; PDF not read)
- Wang et al. (NYU, MIT, U. Alberta), preprint 28 Oct 2026, "In Submission"; not peer reviewed.
- Controlled benchmark runs, not a production cluster: 1,788 fine-tuning runs (L40S / A100 / H100 / H200, 1 node × 4 GPUs,
  Gemma / Llama / Qwen / DeepSeek / Mistral, full FT, LoRA, QLoRA) and 405 vLLM serving runs (A100 / H100 / H200,
  600–4,800 s windows, closed-loop, Poisson, BurstGPT replay).
- Power: nvidia-smi power.draw.instant (fine-tuning) and DCGM field 155 (serving, smoothed) at ~100 ms; node = sum of
  GPUs. The authors note that on-board sensors may average, so sub-100 ms dynamics are not resolved.
- No scheduler / job log, no site or rack power; serving logs only (running requests every 10 s).
- Not downloadable: the stated explorer https://systems-power-review.github.io/training-power-trace-explorer/ returns
  404; the paper says "The complete dataset will be released upon acceptance". Format, size and licence not stated.
- Fit for this project: weak (job-shape illustration at sub-second scale, like the GenAI profiles; no site series to
  forecast). Status: not available; recheck after the paper is accepted.
