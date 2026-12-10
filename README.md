# RL Quadrotor Project (Group 6): reproducing and extending SimpleFlight

We reproduce **SimpleFlight** (Chen et al., "What Matters in Learning A Zero-Shot Sim-to-Real RL Policy for
Quadrotor Control?", RA-L 2025, [arXiv 2412.11764](https://arxiv.org/abs/2412.11764)) on a Crazyflie 2.1, train
the same policy without Isaac Sim, run five ablations, and extend the method for our own drone.

**Full report: [`report/report.pdf`](report/report.pdf)**

| Folder | What it contains |
|---|---|
| [`01_reproduce_authors_policy`](01_reproduce_authors_policy) | The authors' pretrained `deploy.pt`: our flight kit, simulation evaluation, 7 real flights |
| [`02_pytorch_training`](02_pytorch_training) | PyTorch replacement for Isaac Sim, our 15,000-iteration policy, its flight kit, real flights |
| [`03_ablations`](03_ablations) | Ablations A1–A5: scripts, logs, checkpoints, results |
| [`04_extension`](04_extension) | Versions A, B and C: code changes, checkpoints, results, Version A real flights |
| [`report`](report) | Final report (PDF, LaTeX source, figures) and analysis scripts |

## Main results

Mean 3D position error in simulation (m):

| Policy | Fig-8 slow | Fig-8 normal | Fig-8 fast | Polynomial | Zigzag | Pentagram |
|---|---|---|---|---|---|---|
| Authors' `deploy.pt` | 0.019 | 0.042 | 0.064 | 0.052 | 0.043 | 0.036 |
| Ours, 15,000 iterations | 0.022 | 0.029 | 0.078 | 0.043 | 0.039 | 0.033 |

- **Real flights:** the authors' policy, ours and Version A have similar errors, 7–20 cm, measured with UWB
  positioning. The paper reports 2–5 cm with motion capture.
- **Reliability:** our policy crashed in 4 of 9 logged flights. Version A completed 8 of 8.
- **Simulation only:** Versions B, C1 and C2, the landing fix and the ablation policies have no logged real flights.
- One training seed per policy, so small differences are not significant.

## Paths

Scripts are kept exactly as we ran them, so many use our server's paths under `~/projects`:

| Path in the scripts | Folder in this repository |
|---|---|
| `~/projects/SimpleFlight_H100/SimpleFlight`, `~/projects/sf_train/SimpleFlight` | `02_pytorch_training/SimpleFlight` |
| `~/projects/sf_deploy` | `01_reproduce_authors_policy/flight_kit` |
| `~/projects/sf_deploy_ours` | `02_pytorch_training/flight_kit` |
| `~/projects/sf_train/ablations`, `~/projects/sf_train/logs` | `03_ablations`, `03_ablations/logs` |
| `~/projects/sf_ext` | `04_extension` |
| `~/projects/sf_ext/SimpleFlight` | `02_pytorch_training/SimpleFlight` with `04_extension/SimpleFlight_changes` copied over it |
| `~/projects/report_work` | `report` |

`gpurun` is our server's GPU queue; leave it out on other machines.

## Credits

The training code is from [thu-uav/SimpleFlight](https://github.com/thu-uav/SimpleFlight) (MIT licence, kept in
`02_pytorch_training/SimpleFlight/LICENSE`), and `deploy.pt` is the authors' policy. The flight kit follows
[thu-uav/crazyswarm_SimpleFlight](https://github.com/thu-uav/crazyswarm_SimpleFlight).
