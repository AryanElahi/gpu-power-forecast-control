# Early ramp detection: fair baselines (notebook 38b)

## Gate (k = 5 s, H = 60 s, validation)
```
{
 "k_s": 5,
 "H_s": 60,
 "F0_skill_vs_R0": 0.46982230746016806,
 "F0_nb38": 0.47,
 "best_baseline": "B3_size_only",
 "beta": 0.5784509639480685,
 "F1_skill_vs_best": 0.27033674439984556,
 "F1_q05": 0.19451961898415615,
 "F2_auc_model": 0.793616527467318,
 "F2_auc_size_only": 0.5388976311420273,
 "F2_gain": 0.25471889632529077,
 "F0": true,
 "F1": true,
 "F2": true,
 "F1_text": "The first 5 s predict the rest of the ramp beyond a fixed fall-back: the notebook 38 size result stands.",
 "F2_text": "Whether a ramp continues is told by more than its size: the notebook 38 direction result stands.",
 "conclusion": "The first 5 s predict the rest of the ramp beyond a fixed fall-back: the notebook 38 size result stands. Whether a ramp continues is told by more than its size: the notebook 38 direction result stands."
}
```
## Model vs baselines
shape: (9, 16)
| k_s | H_s | n_val | beta  | skill_model_vs_R0 | skill_B1_fixed_share_vs_R0 | skill_B2_constant_vs_R0 | skill_B3_size_only_vs_R0 | best_baseline  | skill_model_vs_best | q05   | q50   | q95   | auc_model | auc_size_only | auc_gain |
|-----|-----|-------|-------|-------------------|----------------------------|-------------------------|--------------------------|----------------|---------------------|-------|-------|-------|-----------|---------------|----------|
| 1   | 30  | 4463  | 0.451 | 0.285             | -0.037                     | -0.038                  | -0.049                   | B1_fixed_share | 0.311               | 0.165 | 0.317 | 0.464 | 0.812     | 0.503         | 0.309    |
| 1   | 60  | 4463  | 0.444 | 0.280             | -0.022                     | -0.024                  | -0.028                   | B1_fixed_share | 0.296               | 0.147 | 0.306 | 0.457 | 0.821     | 0.500         | 0.321    |
| 1   | 300 | 4463  | 0.443 | 0.187             | -0.030                     | -0.023                  | -0.027                   | B2_constant    | 0.205               | 0.092 | 0.211 | 0.347 | 0.779     | 0.495         | 0.285    |
| 5   | 30  | 5167  | 0.567 | 0.517             | 0.332                      | 0.320                   | 0.340                    | B3_size_only   | 0.268               | 0.199 | 0.266 | 0.372 | 0.807     | 0.532         | 0.276    |
| 5   | 60  | 5167  | 0.578 | 0.470             | 0.273                      | 0.264                   | 0.273                    | B3_size_only   | 0.270               | 0.195 | 0.272 | 0.394 | 0.794     | 0.539         | 0.255    |
| 5   | 300 | 5167  | 0.533 | 0.358             | 0.259                      | 0.250                   | 0.260                    | B3_size_only   | 0.133               | 0.083 | 0.134 | 0.205 | 0.706     | 0.539         | 0.167    |
| 10  | 30  | 5150  | 0.663 | 0.533             | 0.381                      | 0.362                   | 0.372                    | B1_fixed_share | 0.246               | 0.156 | 0.247 | 0.356 | 0.782     | 0.541         | 0.241    |
| 10  | 60  | 5150  | 0.669 | 0.526             | 0.360                      | 0.353                   | 0.360                    | B3_size_only   | 0.259               | 0.180 | 0.258 | 0.374 | 0.786     | 0.535         | 0.250    |
| 10  | 300 | 5150  | 0.555 | 0.356             | 0.272                      | 0.261                   | 0.270                    | B1_fixed_share | 0.115               | 0.068 | 0.117 | 0.176 | 0.639     | 0.530         | 0.109    |

## By direction / size (k = 5, H = 60)
shape: (4, 7)
| by        | group        | n    | continue_rate | skill_model_vs_R0 | skill_best_baseline_vs_R0 | skill_model_vs_best |
|-----------|--------------|------|---------------|-------------------|---------------------------|---------------------|
| direction | down         | 2922 | 0.064         | 0.614             | 0.482                     | 0.256               |
| direction | up           | 2245 | 0.292         | 0.118             | -0.234                    | 0.285               |
| size      | larger half  | 2584 | 0.157         | 0.474             | 0.274                     | 0.276               |
| size      | smaller half | 2583 | 0.169         | 0.463             | 0.272                     | 0.263               |