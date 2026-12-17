# Runtime of the two LightGBM models (measured on the student's Mac)

Hardware: MacBookAir10,1, Apple M1, 8 cores, 8.0 GB RAM; macOS-27.2.1-arm64-arm-64bit; Python 3.11.16, LightGBM 4.7.0. Threads limited to 2 (other jobs ran at the same time; load average at start [27.66, 28.83, 22.99]). Wall-clock times; median of repeats where repeated. Created by `scripts/measure_runtime.py` on 2026-12-17 22:58.

| model | rows fitted | features | trees | train (s) | predict, batch (µs / sample) | predict, one call (ms, median / p95) |
|---|---|---|---|---|---|---|
| minute forecaster `lightgbm_cov`, h = 5 min, seed 0 | 196,668 | 92 | 491 | 230.3 | 152.0 | 0.11 / 0.47 |
| early detection, regressor (nb 44 settings) | 41,889 | 12 | 300 | 15.39 | 48.7 | 0.67 / 9.75 |
| early detection, continuation classifier | 41,889 | 12 | 300 | 13.11 | 54.4 | – |

Notes
- Minute forecaster: frozen tuned parameters (`reports/classical/classical_summary.json`, key `5|gbm_cov`), refit on the real train origins; batch prediction on 42,567 validation origins. Loading the dataset and building the features took 2.9 s (not included in train). The paper's model uses 3 seeds and 3 horizons: total training is about 9 times the single fit above (all threads would be faster).
- Early detection: the trigger table is synthetic (real size, real feature function, 12 features); only the time is meaningful. Building the features of one trigger takes 0.563 ms. One prediction is far below the 5-s trigger window, so the model is not the bottleneck of an on-line warning; data collection at 1 s is.
- Times on a loaded 8 GB M1 with 2 threads are upper bounds for a dedicated machine.
