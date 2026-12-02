# Summit: predicted job ends and ramps (validation)

## Checks
```
{
 "max_abs_diff_kW_h1": 4.547473508864641e-13,
 "share_minutes_diff_gt_1kW_h1": 0.0,
 "corr_jobs_atlas_h1": 1.0,
 "max_abs_diff_kW_h5": 1.3642420526593924e-12,
 "share_minutes_diff_gt_1kW_h5": 0.0,
 "corr_jobs_atlas_h5": 1.0,
 "max_abs_diff_kW_h15": 2.7284841053187847e-12,
 "share_minutes_diff_gt_1kW_h15": 0.0,
 "corr_jobs_atlas_h15": 0.9999999999999998
}
```
## Gate (h = 15)
```
{
 "P1_auc_gain_down": 0.04064653617426428,
 "P1_gain_q05": 0.014473978665569785,
 "P2_r2_E_by_D": 0.11442459676615846,
 "h5_auc_gain_down": -0.0013099931253736097,
 "h5_gain_q05": -0.003901148150524897,
 "check_passed": true,
 "P1": true,
 "P2": false,
 "P1_text": "At Summit too, predicted job ends make down-ramps more foreseeable, even without time limits or users.",
 "P2_text": "Summit end drops are not predictable from elapsed time, size and power.",
 "conclusion": "At Summit too, predicted job ends make down-ramps more foreseeable, even without time limits or users. Summit end drops are not predictable from elapsed time, size and power."
}
```
## Job-level models
shape: (3, 6)
| h  | model | val_auc | val_rate | val_brier | val_brier_base |
|----|-------|---------|----------|-----------|----------------|
| 1  | job   | 0.995   | 0.038    | 0.011     | 0.037          |
| 5  | job   | 0.894   | 0.117    | 0.059     | 0.105          |
| 15 | job   | 0.816   | 0.221    | 0.118     | 0.175          |

## Site level
shape: (3, 12)
| h  | n_val | r2_E_by_D | r2_E_by_const | corr_E_D | mae_persistence | mae_P_plus_D | mae_P_plus_E_oracle | skill_P_plus_D | skill_oracle | down_ramps | down_share_of_E_anticipated |
|----|-------|-----------|---------------|----------|-----------------|--------------|---------------------|----------------|--------------|------------|-----------------------------|
| 1  | 22060 | 0.416     | -0.689        | 0.662    | 59.001          | 65.163       | 71.386              | -0.104         | -0.210       | 444        | 0.506                       |
| 5  | 22060 | 0.136     | -0.499        | 0.379    | 116.056         | 199.604      | 221.910             | -0.720         | -0.912       | 349        | 0.161                       |
| 15 | 22060 | 0.114     | -0.486        | 0.369    | 176.778         | 478.262      | 527.791             | -1.705         | -1.986       | 259        | 0.287                       |

## Ramp probe
shape: (6, 11)
| h  | target | n_val | rate  | auc_site | auc_site+ends | gain   | gain_q05 | gain_q50 | gain_q95 | auc_D_alone |
|----|--------|-------|-------|----------|---------------|--------|----------|----------|----------|-------------|
| 1  | down   | 22060 | 0.020 | 0.780    | 0.785         | 0.005  | -0.004   | 0.005    | 0.012    | 0.504       |
| 1  | any    | 22060 | 0.038 | 0.818    | 0.818         | 0.000  | -0.000   | 0.000    | 0.000    | 0.571       |
| 5  | down   | 22060 | 0.016 | 0.616    | 0.614         | -0.001 | -0.004   | -0.001   | 0.001    | 0.553       |
| 5  | any    | 22060 | 0.032 | 0.709    | 0.705         | -0.004 | -0.019   | -0.002   | 0.017    | 0.638       |
| 15 | down   | 22060 | 0.012 | 0.575    | 0.615         | 0.041  | 0.014    | 0.039    | 0.084    | 0.718       |
| 15 | any    | 22060 | 0.026 | 0.707    | 0.744         | 0.037  | 0.010    | 0.036    | 0.077    | 0.684       |

## Features by gain, h = 15
- elapsed_min: 866965
- p_per_node_kW: 398660
- log_elapsed: 331718
- n_nodes: 311131
- p_rel5: 209723
- p_kW: 201439
- dp5_kW: 42286