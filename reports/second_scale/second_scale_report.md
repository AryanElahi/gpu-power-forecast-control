# Second-scale pilot (MIT, one validation week)

## Gate
```
{
 "S1_swing_over_minute_change_p99": 3.577015558633086,
 "S2_top5_wmean_10s": 0.9939198278782031,
 "S3_skill_site_10s": 0.10282640141012422,
 "S3_skill_site_periodic_10s": 0.1815600929525989,
 "S3_auc_gain_10s": 0.0007821077555987266,
 "S3_gain_q05_10s": 2.1494851156433903e-05,
 "S1": true,
 "S2": true,
 "S3": true,
 "decision": "second-scale section in the paper; supercapacitor / fast-battery work relevant again",
 "clock_note": "no clock problem seen (or too few synchronised pairs)"
}
```
## Q1 sizes
```
{
 "swing_p50_W": 1364.7249507904053,
 "swing_p95_W": 5065.7869029998765,
 "swing_p99_W": 12672.601224975597,
 "minute_change_p50_W": 89.61880780855972,
 "minute_change_p95_W": 461.0500285943349,
 "minute_change_p99_W": 3542.7861627245147,
 "S1_ratio_p99": 3.577015558633086,
 "absdP_1s_p50_W": 188.71746349334717,
 "absdP_1s_p95_W": 1108.8839019775387,
 "absdP_1s_p99_W": 3873.8387015151957,
 "absdP_5s_p50_W": 256.3206949234009,
 "absdP_5s_p95_W": 1826.5198513984678,
 "absdP_5s_p99_W": 4844.2355642700295,
 "absdP_10s_p50_W": 289.60390281677246,
 "absdP_10s_p95_W": 1819.5295818328834,
 "absdP_10s_p99_W": 4874.986542739872,
 "absdP_30s_p50_W": 327.871129989624,
 "absdP_30s_p95_W": 1871.0050128936762,
 "absdP_30s_p99_W": 5625.400732727068,
 "absdP_60s_p50_W": 325.7046527862549,
 "absdP_60s_p95_W": 1997.584883880614,
 "absdP_60s_p99_W": 7430.85521667482,
 "spectral_share_below_60s": 0.06251459715410429,
 "complete_hours": 142,
 "valid_share": 0.9215757275132275,
 "mean_power_kW": 20.66078422150725,
 "skew_pairs": 77,
 "skew_pairs_synchronised": 41,
 "skew_abs_lag_median_s": 0.0,
 "skew_share_lag0": 0.975609756097561
}
```
## Q2 concentration
shape: (4, 6)
| h  | n_events | top1_wmean | top5_wmean | jobs_moving_median | share_one_job_half |
|----|----------|------------|------------|--------------------|--------------------|
| 1  | 5574     | 0.932      | 1.000      | 2.000              | 0.971              |
| 5  | 5573     | 0.958      | 0.998      | 2.000              | 0.980              |
| 10 | 5572     | 0.970      | 0.994      | 2.000              | 0.982              |
| 30 | 5569     | 0.964      | 0.983      | 2.000              | 0.966              |

## Q3 predictability
shape: (4, 14)
| h_s | n_train | n_eval | mae_persistence_W | periodic_nonzero_share | skill_site | skill_site+periodic | ramp_rate_eval | auc_site | auc_site+periodic | auc_gain | gain_q05 | gain_q50 | gain_q95 |
|-----|---------|--------|-------------------|------------------------|------------|---------------------|----------------|----------|-------------------|----------|----------|----------|----------|
| 1   | 84645   | 302399 | 215.218           | 1.000                  | 0.039      | 0.128               | 0.000          | 0.867    | 0.767             | -0.100   | -0.109   | -0.099   | -0.090   |
| 5   | 84625   | 302395 | 296.229           | 1.000                  | 0.058      | 0.113               | 0.000          | 0.999    | 1.000             | 0.001    | 0.000    | 0.001    | 0.002    |
| 10  | 84594   | 302390 | 346.508           | 1.000                  | 0.103      | 0.182               | 0.000          | 0.998    | 0.999             | 0.001    | 0.000    | 0.001    | 0.002    |
| 30  | 84478   | 302370 | 386.639           | 1.000                  | 0.066      | 0.108               | 0.000          | 0.999    | 0.999             | 0.000    | 0.000    | 0.000    | 0.000    |

## Clock check (pairs of nodes of one job)
shape: (19, 2)
| lag_s | len |
|-------|-----|
| -10   | 3   |
| -9    | 2   |
| -7    | 2   |
| -6    | 3   |
| -5    | 2   |
| -4    | 1   |
| -3    | 1   |
| -2    | 2   |
| -1    | 1   |
| 0     | 47  |
| 1     | 2   |
| 2     | 1   |
| 3     | 1   |
| 4     | 2   |
| 5     | 2   |
| 6     | 1   |
| 7     | 2   |
| 8     | 1   |
| 9     | 1   |