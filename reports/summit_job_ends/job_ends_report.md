# Summit: predicted job ends and ramps (validation)

## Checks
```
{
 "max_abs_diff_kW_h1": 3.637978807091713e-12,
 "share_minutes_diff_gt_1kW_h1": 0.0,
 "corr_jobs_atlas_h1": 1.0,
 "max_abs_diff_kW_h5": 5.4569682106375694e-12,
 "share_minutes_diff_gt_1kW_h5": 0.0,
 "corr_jobs_atlas_h5": 1.0,
 "max_abs_diff_kW_h15": 5.4569682106375694e-12,
 "share_minutes_diff_gt_1kW_h15": 0.0,
 "corr_jobs_atlas_h15": 0.9999999999999999
}
```
## Gate (h = 15)
```
{
 "P1_auc_gain_down": 0.010320273289861848,
 "P1_gain_q05": -0.0018561802629172785,
 "P2_r2_E_by_D": 0.0713645038096975,
 "h5_auc_gain_down": -0.0008697214080407578,
 "h5_gain_q05": -0.005882302190459205,
 "check_passed": true,
 "P1": false,
 "P2": false,
 "P1_text": "At Summit, predicted job ends do not improve down-ramp detection: with elapsed time, size and power alone it does not work; the PM100 result needs scheduler information.",
 "P2_text": "Summit end drops are not predictable from elapsed time, size and power.",
 "conclusion": "At Summit, predicted job ends do not improve down-ramp detection: with elapsed time, size and power alone it does not work; the PM100 result needs scheduler information. Summit end drops are not predictable from elapsed time, size and power."
}
```
## Job-level models
shape: (3, 6)
| h  | model | val_auc | val_rate | val_brier | val_brier_base |
|----|-------|---------|----------|-----------|----------------|
| 1  | job   | 0.986   | 0.041    | 0.012     | 0.040          |
| 5  | job   | 0.881   | 0.125    | 0.063     | 0.111          |
| 15 | job   | 0.799   | 0.235    | 0.128     | 0.182          |

## Site level
shape: (3, 12)
| h  | n_val | r2_E_by_D | r2_E_by_const | corr_E_D | mae_persistence | mae_P_plus_D | mae_P_plus_E_oracle | skill_P_plus_D | skill_oracle | down_ramps | down_share_of_E_anticipated |
|----|-------|-----------|---------------|----------|-----------------|--------------|---------------------|----------------|--------------|------------|-----------------------------|
| 1  | 22060 | 0.135     | -0.181        | 0.376    | 59.001          | 65.194       | 73.603              | -0.105         | -0.247       | 444        | 0.521                       |
| 5  | 22060 | 0.072     | -0.194        | 0.282    | 116.056         | 194.930      | 230.476             | -0.680         | -0.986       | 349        | 0.157                       |
| 15 | 22060 | 0.071     | -0.196        | 0.298    | 176.778         | 485.432      | 542.072             | -1.746         | -2.066       | 259        | 0.260                       |

## Ramp probe
shape: (6, 11)
| h  | target | n_val | rate  | auc_site | auc_site+ends | gain   | gain_q05 | gain_q50 | gain_q95 | auc_D_alone |
|----|--------|-------|-------|----------|---------------|--------|----------|----------|----------|-------------|
| 1  | down   | 22060 | 0.020 | 0.780    | 0.786         | 0.006  | -0.000   | 0.007    | 0.012    | 0.506       |
| 1  | any    | 22060 | 0.038 | 0.818    | 0.818         | 0.000  | -0.000   | 0.000    | 0.000    | 0.579       |
| 5  | down   | 22060 | 0.016 | 0.616    | 0.615         | -0.001 | -0.006   | -0.001   | 0.003    | 0.539       |
| 5  | any    | 22060 | 0.032 | 0.709    | 0.703         | -0.005 | -0.014   | -0.005   | 0.009    | 0.633       |
| 15 | down   | 22060 | 0.012 | 0.575    | 0.585         | 0.010  | -0.002   | 0.010    | 0.031    | 0.642       |
| 15 | any    | 22060 | 0.026 | 0.707    | 0.719         | 0.012  | 0.000    | 0.012    | 0.033    | 0.653       |

## Features by gain, h = 15
- elapsed_min: 678566
- p_per_node_kW: 476420
- n_nodes: 273399
- log_elapsed: 249826
- p_kW: 181853
- p_rel5: 136555
- dp5_kW: 40840