# Fast figure-eight on our drone: options (sim, 2026-12-08)
Grid: fast lemniscate (T = 3.5 s) and slower variants T = 4.0 / 4.5 s, true kf 0.76–0.86 (our drone ≈ 0.79–0.82), 16 runs each.
Files: results/fast_fix/robust_*.csv, results/fast_sweep/robust_*.csv, logs/fast_fixes.log (gpurun job 7130, ~0.25 GPU-h).
Cells: mean error [m] / crash rate.

| config (T = 3.5 s) | 0.76 | 0.78 | 0.80 | 0.82 | 0.84 | 0.86 |
|---|---|---|---|---|---|---|
| deploy x1.22, cap 0.9 | 0.50/1.00 | 0.47/0.88 | 0.14/0 | 0.09/0 | 0.08/0 | 0.09/0 |
| ours x1.22, cap 0.9 | 0.51/1.00 | 0.52/1.00 | 0.15/0.06 | 0.09/0 | 0.08/0 | 0.08/0 |
| versionA x1.0, cap 0.9 | 0.52/1.00 | 0.48/1.00 | 0.50/1.00 | 0.18/0 | 0.12/0 | 0.10/0 |
| versionB K10 x1.0 | 0.45/1.00 | 0.42/1.00 | 0.42/1.00 | 0.45/1.00 | 0.43/1.00 | 0.14/0.19 |
| versionB K10 x1.22 | 0.43/1.00 | 0.40/1.00 | 0.41/1.00 | 0.44/1.00 | 0.40/1.00 | 0.09/0 |
| versionB K1 x1.0 | 0.44/1.00 | 0.42/1.00 | 0.46/1.00 | 0.46/1.00 | 0.39/1.00 | 0.12/0.06 |
| **deploy x1.22, cap 1.0** | **0.11/0** | **0.08/0** | **0.07/0** | **0.07/0** | 0.08/0 | 0.10/0 |
| **ours x1.22, cap 1.0** | **0.12/0** | **0.10/0** | **0.09/0** | **0.08/0** | 0.07/0 | 0.08/0 |
| versionA x1.0, cap 1.0 | 0.52/1.00 | 0.50/1.00 | 0.55/1.00 | 0.16/0 | 0.12/0 | 0.10/0 |
| versionB K10 x1.0, cap 1.0 | 0.45/1.00 | 0.43/1.00 | 0.43/1.00 | 0.47/1.00 | 0.34/0.94 | 0.09/0 |

| slower figure-eight, cap 0.9 | 0.76 | 0.78 | 0.80 | 0.82 |
|---|---|---|---|---|
| deploy x1.22, T 4.0 | 0.51/0.88 | 0.09/0 | 0.06/0 | 0.06/0 |
| ours x1.22, T 4.0 | 0.53/0.94 | 0.16/0.06 | 0.07/0 | 0.06/0 |
| versionA x1.0, T 4.0 | 0.50/1.00 | 0.56/0.88 | 0.12/0 | 0.09/0 |
| deploy x1.22, T 4.5 | 0.15/0 | 0.07/0 | 0.05/0 | 0.06/0 |
| ours x1.22, T 4.5 | 0.28/0.25 | 0.08/0 | 0.05/0 | 0.05/0 |
| versionA x1.0, T 4.5 | 0.55/0.81 | 0.12/0 | 0.09/0 | 0.08/0 |

Findings
- Version B (history, K=10 and K=1) is WORSE than Version A on the fast figure-eight (crashes up to kf 0.84).
  Pending: the A_cont control (Version A + same extra 2,000 iterations, no history) tells whether that is the history or
  just the extra training.
- Raising the physical thrust cap 0.9 -> 1.0 fixes the fast figure-eight for the *calibrated* policies (deploy/ours x S):
  0 crashes down to kf 0.76, 7–12 cm. It does not help Version A / B.
- A slower "fast" figure-eight (T 4.0–4.5 s instead of 3.5 s) also works with the original cap.

Laptop changes (sf_deploy_ours):
- thrust cap: sfdeploy/backends/base.py line 19  MAX_THRUST_RATIO = 0.9  ->  1.0
- slower figure-eight: sfdeploy/trajectories.py line 23  FIG8_PERIOD = {... "fig8_fast": 3.5}  -> add e.g. "fig8_fast45": 4.5
  (and add the name to NAMES / DEFAULT_DURATION).
