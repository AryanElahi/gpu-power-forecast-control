# PM100 job ends without time limits / users (notebook 41b, validation)

## Gate (h = 15)
```
{
 "F0_gain": 0.05465197014525136,
 "F0_nb31_gain": 0.0547,
 "F0_r2": 0.35046801534502947,
 "F0_nb31_r2": 0.35,
 "L1_gain_summit_like": 0.07213670443861231,
 "L1_q05": 0.03169217878300524,
 "r2_summit_like": 0.38393452256989724,
 "gain_job+user": 0.056240589900404925,
 "q05_job+user": 0.0315329970488651,
 "r2_job+user": 0.35046801534502947,
 "gain_job": 0.0698034955883674,
 "q05_job": 0.0406231768283729,
 "r2_job": 0.3953937096856125,
 "gain_no_limit": 0.05725062820035087,
 "q05_no_limit": 0.017485604583955566,
 "r2_no_limit": 0.27783885073809333,
 "gain_summit_like": 0.07213670443861231,
 "q05_summit_like": 0.03169217878300524,
 "F0": true,
 "L1": true,
 "L1_text": "Without time limits and users PM100 still gains: the job-end result comes from the site (whole-node jobs, ramps mostly starts / ends), not from scheduler information. Summit's failure is a site difference.",
 "conclusion": "Without time limits and users PM100 still gains: the job-end result comes from the site (whole-node jobs, ramps mostly starts / ends), not from scheduler information. Summit's failure is a site difference."
}
```
## Down-ramp probe
shape: (15, 10)
| h  | variant                   | n_val | rate  | auc_site | auc_site+ends | gain   | gain_q05 | gain_q50 | gain_q95 |
|----|---------------------------|-------|-------|----------|---------------|--------|----------|----------|----------|
| 1  | job+user+deadline (nb 31) | 28266 | 0.008 | 0.882    | 0.900         | 0.018  | 0.004    | 0.018    | 0.031    |
| 1  | job+user                  | 28266 | 0.008 | 0.882    | 0.908         | 0.026  | 0.018    | 0.026    | 0.036    |
| 1  | job                       | 28266 | 0.008 | 0.882    | 0.898         | 0.016  | 0.011    | 0.016    | 0.022    |
| 1  | no_limit                  | 28266 | 0.008 | 0.882    | 0.910         | 0.028  | 0.020    | 0.028    | 0.038    |
| 1  | summit_like               | 28266 | 0.008 | 0.882    | 0.872         | -0.010 | -0.014   | -0.010   | -0.008   |
| 5  | job+user+deadline (nb 31) | 28262 | 0.014 | 0.805    | 0.866         | 0.060  | 0.042    | 0.060    | 0.082    |
| 5  | job+user                  | 28262 | 0.014 | 0.805    | 0.870         | 0.064  | 0.046    | 0.064    | 0.088    |
| 5  | job                       | 28262 | 0.014 | 0.805    | 0.863         | 0.058  | 0.041    | 0.057    | 0.077    |
| 5  | no_limit                  | 28262 | 0.014 | 0.805    | 0.864         | 0.059  | 0.031    | 0.058    | 0.090    |
| 5  | summit_like               | 28262 | 0.014 | 0.805    | 0.860         | 0.055  | 0.034    | 0.052    | 0.085    |
| 15 | job+user+deadline (nb 31) | 28252 | 0.009 | 0.874    | 0.928         | 0.055  | 0.030    | 0.053    | 0.085    |
| 15 | job+user                  | 28252 | 0.009 | 0.874    | 0.930         | 0.056  | 0.032    | 0.055    | 0.084    |
| 15 | job                       | 28252 | 0.009 | 0.874    | 0.943         | 0.070  | 0.041    | 0.069    | 0.102    |
| 15 | no_limit                  | 28252 | 0.009 | 0.874    | 0.931         | 0.057  | 0.017    | 0.056    | 0.092    |
| 15 | summit_like               | 28252 | 0.009 | 0.874    | 0.946         | 0.072  | 0.032    | 0.072    | 0.102    |

## Site level
shape: (15, 4)
| h  | model       | r2_E_by_D | corr_E_D |
|----|-------------|-----------|----------|
| 1  | job+user    | -0.525    | 0.358    |
| 1  | job         | -0.738    | 0.250    |
| 1  | no_limit    | 0.363     | 0.603    |
| 1  | summit_like | 0.331     | 0.578    |
| 1  | deadline    | -1.648    | 0.004    |
| 5  | job+user    | 0.203     | 0.561    |
| 5  | job         | 0.192     | 0.519    |
| 5  | no_limit    | 0.212     | 0.488    |
| 5  | summit_like | 0.272     | 0.523    |
| 5  | deadline    | -0.312    | 0.084    |
| 15 | job+user    | 0.350     | 0.663    |
| 15 | job         | 0.395     | 0.650    |
| 15 | no_limit    | 0.278     | 0.624    |
| 15 | summit_like | 0.384     | 0.622    |
| 15 | deadline    | -0.311    | 0.204    |

## Job level
shape: (12, 6)
| h  | model       | val_auc | val_rate | val_brier | val_brier_base |
|----|-------------|---------|----------|-----------|----------------|
| 1  | job+user    | 0.971   | 0.011    | 0.007     | 0.011          |
| 1  | job         | 0.959   | 0.011    | 0.008     | 0.011          |
| 1  | no_limit    | 0.966   | 0.011    | 0.005     | 0.011          |
| 1  | summit_like | 0.953   | 0.011    | 0.005     | 0.011          |
| 5  | job+user    | 0.922   | 0.041    | 0.028     | 0.039          |
| 5  | job         | 0.901   | 0.041    | 0.031     | 0.039          |
| 5  | no_limit    | 0.885   | 0.041    | 0.030     | 0.039          |
| 5  | summit_like | 0.874   | 0.041    | 0.031     | 0.039          |
| 15 | job+user    | 0.907   | 0.090    | 0.053     | 0.082          |
| 15 | job         | 0.876   | 0.090    | 0.062     | 0.082          |
| 15 | no_limit    | 0.880   | 0.090    | 0.061     | 0.082          |
| 15 | summit_like | 0.840   | 0.090    | 0.067     | 0.082          |