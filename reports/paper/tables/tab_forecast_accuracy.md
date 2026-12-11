<!-- Site-level GPU power forecasts on the MIT September test month (same minutes for every model). Accuracy = 100 - WAPE. [1] Yao et al., arXiv 2611.08929 (their code); [2] Mughees et al., IEEE PES GM 2025, arXiv 2503.07756; [3] AlShaikh Saleh et al., arXiv 2605.04074 (baselines of PI-DLinear). -->
| Horizon (min) | Ours MAE (kW) | Ours accuracy (%) | Best competitor | Best competitor MAE (kW) | Persistence MAE (kW) | Our MAE lower by (%) | Test minutes |
|---|---|---|---|---|---|---|---|
| 1 | 0.213 | 99.23 | GRU [2] | 0.227 | 0.241 | 6.2 | 42,561 |
| 5 | 0.364 | 98.68 | GRU [2] | 0.383 | 0.400 | 5.1 | 42,557 |
| 15 | 0.584 | 97.88 | TCN [1] | 0.599 | 0.622 | 2.5 | 42,547 |
