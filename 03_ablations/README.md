# 3. Ablation study

Five variants of the training in `../02_pytorch_training`, changed by configuration only. Each uses the same number
of frames as 3,000 main-run iterations (1,572,864,000) and seed 0.

| Variant | Paper factor | Setting |
|---|---|---|
| A1 no smoothness | Action-smoothness reward | `task.reward_action_smoothness_weight_init=0 task.reward_smoothness_max=0` |
| A2 thrust +30% | Wrong system identification | `+task.randomization.drone.train.t2w_scale=[1.3,1.3]` |
| A3 thrust DR ±30% | Domain randomisation | `+task.randomization.drone.train.t2w_scale=[0.7,1.3]` |
| A4 time in actor | Time vector for critic only | `task.time_encoding=true` |
| A5 small batch | Large batches | `task.env.num_envs=2048` |

| Path | Content |
|---|---|
| `common.sh`, `queue.sh` | Run definitions; trains and evaluates all five variants |
| `smoke.sh`, `snapshot.py` | Quick test of every variant; progress snapshots |
| `followup_tests.sh`, `eval_long.py` | Follow-up tests: wrong motor strength, 30 s episodes |
| `results/<variant>/final_or_last.pt` | Trained policy |
| `results/<variant>/eval/` | Logs, plots and errors on six trajectories |
| `results/followup/` | Follow-up results |
| `flight_models/` | A1, A2, A3 and A5 exported for flight (not flown). A4 has a different input size |
| `logs/` | Training logs |
| `ABLATION_PROGRESS.md` | Final status and all evaluation numbers |

## Run

```bash
bash queue.sh                                      # all five
ONLY="A3_dr_t2w30 A5_batch2048" bash queue.sh      # a subset
bash followup_tests.sh
```

These scripts use our server's `gpurun` and `~/projects` paths; see the main README.

## Results (mean 3D error in simulation, m)

| Policy | Fig-8 slow | Fig-8 normal | Fig-8 fast | Polynomial | Zigzag | Pentagram |
|---|---|---|---|---|---|---|
| Baseline (about 3,000 iterations) | 0.030 | 0.053 | 0.105 | 0.068 | 0.053 | 0.046 |
| A1 no smoothness | 0.012 | 0.026 | 0.056 | 0.029 | 0.028 | 0.024 |
| A2 thrust +30% | 0.250 | 0.287 | crash | 0.319 | 0.310 | 0.276 |
| A3 thrust DR | 0.021 | 0.039 | 0.106 | 0.050 | 0.045 | 0.035 |
| A4 time in actor | 0.024 | 0.041 | 0.085 | 0.051 | 0.045 | 0.037 |
| A5 2,048 drones | 0.020 | 0.036 | 0.072 | 0.044 | 0.042 | 0.035 |

- **A2:** wrong thrust does the most damage.
- **A3:** thrust randomisation keeps nominal accuracy and is the most robust to ±20% thrust error on the normal figure-eight and polynomial.
- **A4:** error grows on flights longer than training (0.024 to 0.055 m on the slow figure-eight).
- **A1:** looks best here because our simulator has no sensor noise; the paper shows smoothness matters on hardware.
