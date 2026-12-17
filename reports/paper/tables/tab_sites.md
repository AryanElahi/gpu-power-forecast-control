<!-- The three sites. Times are the file clocks (MIT: New York wall clock). Mean power: MIT = GPU power; PM100 = node power of exclusive jobs; Summit = node AC power, train given per month segment. n/a: the Summit test month (2022-01) is still closed. -->
| Item | MIT Supercloud | PM100 | OLCF Summit |
|---|---|---|---|
| Operator / system | MIT Lincoln Laboratory, TX-GAIA (MIT Supercloud) | CINECA, Marconi100 | OLCF / ORNL, Summit (ClusterWise release) |
| Hardware in the series | 448 NVIDIA V100 GPUs | about 980 nodes, 4 V100 each; series = jobs with exclusive nodes (mean 397 nodes) | 4,626 nodes, 6 V100 + 2 POWER9 each |
| Power measured | GPU board power (nvidia-smi), summed over all GPUs | per-job node power (incl. CPU and memory), summed over jobs | node AC input (2 supplies), summed over nodes |
| Period used | 1 min: 2021-03-04 to 2021-09-30; 1 s: 2021-02-01 to 2021-10-01 | 2020-05-05 to 2020-10-13 | 5 months: 2020-01, 2020-08, 2021-02, 2021-08, 2022-01 |
| Resolution used | 1 min (forecasts, ramp atlas); 1 s and 10 s (early detection) | 20 s raw, 1 min analysis | 10 s (early detection, swings); 1 min (ramp atlas) |
| Train / validation / test | train to 2021-07-29 16:48, validation to 2021-08-30 08:24, test to 2021-09-30 (70/15/15 by minute) | train to 2020-08-26 03:39, validation to 2020-09-19 04:24, test to the end | train 2020-01, 2020-08, 2021-02; validation 2021-08-01 to 2021-08-16; test 2022-01 (kept closed) |
| Valid minutes | 282,452 | 200,809 | 143,385 (train + validation) |
| Mean site power, train / val / test | 26.3 / 29.5 / 27.6 kW | 277 / 352 / 519 kW | 4.40, 4.76, 5.58 / 5.29 / n/a MW |
| Ramp threshold, h = 5 min (train p95 of abs(dP) / L24) | 4.0 % | 26.4 % | 9.6 % |
| Jobs | 98,177 GPU jobs in the release | 216,394 jobs used | 235,987 jobs (train + validation) |
| Job information | Slurm log: submit, start, end, time limit, state, GPUs, user | job table: submit, start, end, time limit, state, nodes, GPUs, user | allocation id, job begin and end only |
| Licence | CC BY-NC-ND 4.0 | CC BY 4.0 | CC BY 4.0 |
| Source | Samsi et al., IEEE HPEC 2021, doi:10.1109/HPEC49654.2021.9622850 | Antici et al. 2023, Zenodo doi:10.5281/zenodo.8129257 | Hugging Face MachaParfait/ClusterWise, doi:10.57967/hf/9384 |

Sources (all committed):
- MIT: `data/processed/model_dataset_meta.json` (split, valid minutes, thresholds), `reports/eda_full_summary_v2.json`
  (mean power per split), `reports/second_full/second_full_summary.json` (1-s period 2021-02-01 to 2021-08-30),
  `reports/early_test_dl/early_test/early_test_summary.json` (1-s test month to 2021-10-01), `docs/DATASETS.md`
  (448 V100, job fields, licence), `data/raw/README.md` (98,177 GPU jobs, citation).
- PM100: `reports/pm100/pm100_summary.json` (split, valid minutes, thresholds, jobs used),
  `reports/pm100_test/drift.csv` (mean power per split), `docs/DATASETS.md` (nodes, period, fields, licence).
- Summit: `reports/summit/summit_summary.json` (validation start, valid minutes, thresholds, jobs),
  `reports/summit_reduction/segments.csv` (train segment means), `reports/summit_reduction/days.csv` (validation
  2021-08-01 to 08-16 mean; later August days have only part of the machine reporting),
  `project-archive/03-plans/summit-clusterwise.md` (split, validation cut), `docs/DATASETS.md` (hardware, licence).
n/a: Summit test-month mean power - the test month 2022-01 is reduced but not opened; its value is not read here.
