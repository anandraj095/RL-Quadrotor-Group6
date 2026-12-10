# Version A at thrust_scale 1.0 vs deploy/ours at 1.22 (sim, 2026-12-08)
Method: eval_robust.py +thrust_scale=s reproduces fly.py exactly: sent ratio = min(s * r, 0.9)  <=>  KF x s and policy cap 0.9/s.
Files: results/thrust_scale/robust_*_x1.22.csv (full grid), results/fast_sweep/robust_*.csv (fast fig-8, kf 0.76–0.86),
logs/thrust_scale_eval.log, logs/fast_sweep.log, logs/vA_ts_eval.log. GPU: jobs 7127–7129, ~0.15 GPU-h.

Mean error [m] (* = at least one of 16 runs crashed)
| policy x scale | slow .75 | norm .75 | fast .75 | slow .82 | norm .82 | fast .82 | slow .90 | norm .90 | fast .90 | slow 1.0 | norm 1.0 | fast 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deploy x1.0   | 0.256 | 0.421* | 0.569* | 0.155 | 0.169 | 0.263 | 0.094 | 0.105 | 0.130 | 0.020 | 0.043 | 0.065 |
| deploy x1.22  | 0.082 | 0.111 | 0.498* | 0.020 | 0.043 | 0.087 | 0.155 | 0.151 | 0.136 | 0.490 | 0.380 | 0.257 |
| ours x1.22    | 0.065 | 0.149* | 0.500* | 0.023 | 0.031 | 0.087 | 0.107 | 0.108 | 0.098 | 0.216 | 0.216 | 0.168 |
| versionA x1.0 | 0.057 | 0.152 | 0.512* | 0.036 | 0.062 | 0.230* | 0.027 | 0.052 | 0.090 | 0.021 | 0.046 | 0.077 |
| versionA x1.22| 0.025 | 0.067 | 0.464* | 0.020 | 0.046 | 0.328* | 0.026 | 0.051 | 0.081 | 0.031 | 0.053 | 0.083 |

Fast fig-8 crash rate vs true kf (16 runs each)
| policy x scale | 0.76 | 0.78 | 0.80 | 0.82 | 0.84 | 0.86 |
|---|---|---|---|---|---|---|
| deploy x1.0    | 1.00 | 1.00 | 0.19 | 0 | 0 | 0 |
| deploy x1.22   | 1.00 | 0.88 | 0 | 0 | 0 | 0 |
| ours x1.22     | 1.00 | 1.00 | 0.06 | 0 | 0 | 0 |
| ours x1.271    | 1.00 | 1.00 | 0 | 0 | 0 | 0 |
| versionA x1.0  | 1.00 | 1.00 | 1.00 | 0 (0.06 in the main grid) | 0 | 0 |
| versionA x1.22 | 1.00 | 1.00 | 1.00 | 0.19 | 0 | 0 |
Real flights: our policy was flown with thrust_scale 1.271 (slow, fast) and 1.721 (normal — probably a typo for 1.271;
explains that flight's ~31 cm z error). Hover PWM 52.6k vs sim 41.5k -> real kf ≈ 0.79, i.e. at/below the sim's fast-fig-8 limit.
