# 4. Extension: adapting the policy to our drone

Our drone produces less thrust than the simulated one (motor strength kf about 0.79–0.82 of nominal), and our own
policy slowly drifts in heading. We fine-tuned new versions to handle this.

| Version | Starts from | What is new | Outcome |
|---|---|---|---|
| A | Authors' policy | Random motor strength, motor lag and mass in training | Robust; flown 8 of 8 |
| A-cont | Version A | 2,000 more iterations (control for B) | As good as B |
| B | Version A | Policy also sees its last K actions and velocities (K = 10, K = 1) | No gain over A-cont |
| C1 | Our 15k policy | Reward for holding heading | Fixes the drift in simulation |
| C2 | Our 15k policy | Heading reward, A's randomisation, uneven motors | Robust, less accurate (simulation) |

| Path | Content |
|---|---|
| `SimpleFlight_changes/` | Only the files we added or changed, relative to `../02_pytorch_training/SimpleFlight` |
| `run_*.sh`, `post_versionC.sh` | Scripts for every training and evaluation run |
| `checkpoints/` | Trained policies |
| `export/` | Policies exported for flight, and `versionA/FLY_VERSION_A.md` |
| `results/` | Robustness grids, plots and notes (`PHASE1.md`, `PHASE2.md`, `THRUST_SCALE_NOTE.md`, `FIG8_FAST_NOTE.md`) |
| `logs/` | Training and evaluation logs |
| `real_flights/` | 8 logged flights of Version A |

## Get the extension code

```bash
cp -r ../02_pytorch_training/SimpleFlight SimpleFlight
cp -r SimpleFlight_changes/. SimpleFlight/
```

## Train

The scripts expect this folder at `~/projects/sf_ext` and use our server's `gpurun`.

```bash
./run_versionA.sh
./run_train.sh versionA_cont model_dir=$HOME/projects/sf_ext/checkpoints/versionA_final.pt
./run_train.sh versionB_K10 +task.history_k=10 +init_from=$HOME/projects/sf_ext/checkpoints/versionA_final.pt
./run_train.sh versionB_K1  +task.history_k=1  +init_from=$HOME/projects/sf_ext/checkpoints/versionA_final.pt
./run_versionC.sh C1
./run_versionC.sh C2
```

The starting points `deploy.pt` and `ours_final.pt` must be in `checkpoints/`; they are in
`../02_pytorch_training/flight_kit/models/`.

## Results: mean 3D error (m) with a weak drone, no thrust correction (crash rate in brackets)

| Policy | Slow, kf 0.82 | Normal, kf 0.82 | Fast, kf 0.82 | Normal, kf 1.0 |
|---|---|---|---|---|
| Authors' policy | 0.155 | 0.169 | 0.263 | 0.043 |
| Ours, 15k | 0.144 | 0.175 | 0.561 (100%) | 0.030 |
| **Version A** | 0.036 | 0.062 | 0.230 (6%) | 0.046 |
| A-cont | 0.021 | 0.045 | 0.472 (100%) | 0.040 |
| B, K = 10 | 0.022 | 0.044 | 0.433 (100%) | 0.041 |
| B, K = 1 | 0.022 | 0.039 | 0.457 (100%) | 0.043 |

- Version A was flown at thrust scale 1.22 although it was designed for 1.0. The flights show that it flies
  reliably, not that it removes the need for calibration.
- C1 cuts heading drift in simulation from 76–233° to 11–27°. C1 and C2 have not been flown.
