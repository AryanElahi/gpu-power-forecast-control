# Reproducing the results

Three levels, from cheapest to most expensive:

1. **From committed files only (any Mac / Linux machine, minutes).** Every table and figure that is built from the
   aggregate summaries in `reports/` (no data needed).
2. **With the local processed MIT files (Mac, `data/processed/`, git-ignored).** The minute benchmark notebooks
   06–27, the meeting statistics and two paper figures.
3. **With Google Colab + Google Drive data (hours to days).** The ramp line, notebooks 28–50, which read the
   per-GPU MIT streams, the 1-s MIT series, PM100 and the Summit (ClusterWise) data.

The raw MIT Supercloud data is the root of levels 2 and 3. It is licensed **CC BY-NC-ND 4.0**: it is never
committed to this repository, neither raw nor derived series (`.gitignore` excludes `data/*`, `*.parquet` and every
per-job table that holds MIT job or user ids). Obtain it from the dataset page (https://dcc.mit.edu/data, Samsi et
al. 2021) and keep any copy (including the Google Drive folder) private.

## 0. Environment

```bash
conda create -n dcpower python=3.11 -y
conda activate dcpower
pip install -r requirements.txt
```

`requirements.txt` pins (`==`) every third-party package imported by `src/`, `scripts/` and `notebooks/`, with the
versions of the environment the results were produced in (Apple M1, 8 GB, macOS, Python 3.11.16). `google.colab`
exists only on Colab; the competitor code `dcgridbench` (Yao et al., arXiv 2611.08929) is cloned to
`data/external/dcgridbench` (commit 6df034f) and is not a pip package. Note: `README.md` still mentions a
`requirements.lock`, which does not exist; `requirements.txt` is now the pinned file.

## 1. From committed files only

Run from the repository root (`python` = the `dcpower` environment):

| command | writes | reads |
|---|---|---|
| `python scripts/gate_table.py` | `reports/gate_table/gate_table.{csv,md,json}` (20 criteria, Holm / BH) | committed summary JSONs of notebooks 30–48, 35, 44 |
| `python scripts/make_cross_site_table.py` | `reports/cross_site/cross_site_summary.{md,csv}` | `gate_table.json`, site summaries, committed atlas share CSVs |
| `python scripts/make_paper_figures.py` | `reports/paper/figures/*`, `reports/paper/tables/*` | committed aggregates; **two figures** (`fig_data_overview`, `fig_forecast_vs_actual`) also need the level-2 local files |
| `python scripts/verify_freeze.py` | nothing (check) | freeze records `reports/**/*freeze*.json` vs current inputs |
| `python scripts/verify_quantum_containment.py [out_json]` | numerical checks of the no-quantum-advantage note (optional JSON) | nothing (pure numpy) |

## 2. With the local processed MIT files

Needs `data/processed/model_dataset.parquet` + `model_dataset_meta.json` (built by notebook 06 from the minute
series of the data pipeline, `docs/data_pipeline.md`) and, for some scripts, the saved forecasts
`reports/week4/test_predictions.parquet` and `reports/competitor_repro/preds_sept/*.parquet` (all git-ignored
because they hold the MIT-derived power series).

| command | what |
|---|---|
| `python scripts/reproduce.py` then `--run` | notebooks 06–27 (benchmark, quantum, conformal, SHAP, MPC) on validation; test-split notebooks 16, 23, 24, 26, 27 are skipped unless `--include-test` (they would write a second freeze record) |
| `python scripts/meeting_stats.py` | supervisor points 1–4 (`reports/meeting_2026_12/`): scheduler ablation, ramp errors, delay, significance |
| `python scripts/measure_runtime.py` | runtime table `reports/runtime/runtime.{md,json}` (minute LightGBM on the real dataset; early-detection LightGBM on a synthetic table of the real size) |
| `python scripts/competitor_repro.py` / `competitor_sept.py` | Yao et al. models with their code (the TCN needs a GPU: notebook 50, section 5) |

### What `scripts/reproduce.py` does not cover

- Notebooks **00–05** (environment checks, raw download from S3 with `awscli`, EDA, the per-GPU minute streams):
  historical, documented in `docs/data_pipeline.md`; the Week 2 stream pass ran on Colab (~17 h).
- Notebooks **28–50** (the whole ramp line, early detection, PM100, Summit, competitor TCN): not in its list; most
  are Colab notebooks that need `google.colab` and Drive, so `nbclient` cannot run them on the Mac (section 3).
- Every script outside the notebook chain: `gate_table.py`, `make_cross_site_table.py`, `make_paper_figures.py`,
  `meeting_stats.py`, `measure_runtime.py`, `competitor_repro.py`, `competitor_sept.py`, the rolling backtest
  (`backtest_rolling.py`) and the chart scripts.
- No environment check (package versions) and no data check before running: it only stops when
  `model_dataset.parquet` is missing.
- It assumes a Jupyter kernel named `dcpower` (pass `--kernel` otherwise).

## 3. With Google Colab + Drive data (the ramp line)

All notebooks follow the same pattern: upload the named `src/analysis/*.py` files to `MyDrive/dcpower/atlas_inputs/`
(each notebook's first markdown cell lists them), run all cells, download the `..._outputs/reports/<name>/` folder and
copy it into `reports/<name>/`. Validation months only, except the two test notebooks (35, 44), each opened once.
Do **not** rerun 35 or 44: their test months are spent (freeze rule, `src/evaluation/frozen.py`).

| order | notebooks | where | data needed |
|---|---|---|---|
| 1 | 28 ramp atlas, 29 job-level ramps, 32 MIT job ends | Colab | MIT per-GPU minute streams on Drive (`MyDrive/dcpower/streams_full/`, ~110k files, ~2 GB) + Slurm log + `model_dataset.parquet` |
| 2 | 33 → 36 → 37 second-scale | Colab | raw MIT per-GPU telemetry (~100 ms) → 1-s site series per week (`MyDrive/dcpower/second_full/weeks/`) |
| 3 | 38 → 38b early detection, 42b MIT at 10 s | Colab | output of 37 |
| 4 | 30, 31, 34, 41b, 43a (PM100) | Mac | PM100 `job_table.parquet` (Zenodo 10.5281/zenodo.8129257, CC BY 4.0) in `data/raw/pm100/` |
| 5 | 39 → 40 → 41 → 42 → 43c → 45 → 46 → 47 → 48 → 49 → 40r → 41r → 43cr (Summit; 49 carries jobs across midnight, the `r` notebooks re-run 40 / 41 / 43c on its tables) | Colab | ClusterWise (Hugging Face `MachaParfait/ClusterWise`, CC BY 4.0, 206 GiB, read day by day) |
| 6 | 43b (MIT site rule) | Colab | as row 1 |
| 7 | 35 PM100 test month, 44 MIT test month | Mac / Colab | **already run once; do not rerun** |
| 8 | 50 competitor TCN | Colab **GPU** | `tcn_sept_bundle.zip` (MIT-derived, git-ignored) |

## 4. Licences

- MIT Supercloud: CC BY-NC-ND 4.0 — no data and no derived series in git; only aggregates and figures.
- PM100 (CINECA Marconi100): CC BY 4.0. ClusterWise / OLCF Summit: CC BY 4.0.
- Competitor papers are not redistributed (`docs/papers/README.md`). Code: MIT licence (`LICENSE`).

## 5. Student steps: two more seeds of the Yao et al. TCN (notebook 50)

Status: the TCN in the comparison has **one seed (0)**. The seed is **not a parameter** of
`scripts/competitor_sept.py`: it is hard-coded in the call `tcn_mod.QuantileTCN(seed=0, ...)` (their class seeds
`torch` and `numpy` from it). The change needed in `scripts/competitor_sept.py` (not made yet):

```python
    ap.add_argument("--seed", type=int, default=0)          # new line, after the --smoke argument
    ... tcn_mod.QuantileTCN(seed=a.seed, ...)               # was seed=0
```

So that the zip bundle on Drive does not have to be rebuilt, the same change can be applied inside Colab after
unpacking. Steps (about 7 min of T4 GPU per seed, ~20 min in total):

1. Open `notebooks/50_competitor_tcn_sept_colab.ipynb` in Colab. `MyDrive/dcpower/tcn_sept_bundle.zip` must be
   there (it was uploaded for the first run). Menu **Runtime → Change runtime type → T4 GPU → Save**.
2. Run **cell 1** (Drive, GPU check, unpack).
3. Add a new code cell after cell 1 and run it once (patches the unpacked copy only):

   ```python
   p = W / "scripts/competitor_sept.py"; s = p.read_text()
   s = s.replace('ap.add_argument("--smoke", action="store_true")',
                 'ap.add_argument("--smoke", action="store_true")\n    ap.add_argument("--seed", type=int, default=0)')
   s = s.replace("QuantileTCN(seed=0,", "QuantileTCN(seed=a.seed,")
   p.write_text(s); assert "seed=a.seed" in s and '"--seed"' in s; print("patched")
   ```

4. Seed 1: add a code cell and run it:

   ```python
   !cd /content/tcn && python -u scripts/competitor_sept.py --dcgb data/external/dcgridbench --models qtcn --tcn-stride 10 --seed 1
   ```

   then save under a seed name (cell 3 would overwrite the seed-0 files):

   ```python
   OUT.mkdir(parents=True, exist_ok=True)
   shutil.copy(W / "reports/competitor_repro/preds_sept/qtcn.parquet", OUT / "qtcn_seed1.parquet")
   shutil.copy(W / "reports/competitor_repro/sept_summary.json", OUT / "sept_summary_tcn_seed1.json")
   ```

5. Seed 2: the same two cells with `--seed 2` and `seed2` in the file names.
6. Check each file as cell 3 does (`CHECK PASSED` = more than 120,000 rows, no missing forecast), download
   `MyDrive/dcpower/tcn_sept_outputs/qtcn_seed1.parquet`, `qtcn_seed2.parquet` and the two summaries to Downloads,
   and send the assistant the last 3 lines of each run.

Same settings as seed 0 (stride 10, 40 epochs, patience 6). Even with a fixed seed, GPU training is not bit-exact.
Afterwards (assistant): copy the files to `reports/competitor_repro/preds_sept/` (git-ignored) and let
`scripts/meeting_stats.py` and the chart scripts average the TCN over seeds 0–2; they read only `qtcn.parquet` today.
