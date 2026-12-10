# 1. Reproducing the authors' policy

The authors' pretrained `deploy.pt`, **unchanged**, flown in our simulator and on our Crazyflie 2.1 with Loco
Positioning (8 UWB anchors).

| Path | Content |
|---|---|
| `flight_kit/` | Flight code (PyTorch + cflib, no ROS). See its `README.md` and `FLY_STEPS.md` |
| `flight_kit/models/` | The authors' `deploy.pt` and `hover.pt`, and the plain-PyTorch versions we fly (`*_actor.pt`) |
| `sim_eval/` | `deploy.pt` on six trajectories in our simulator |
| `real_flights/` | 7 logged flights (`.npz` data, `.png` plots) and `real_results.csv` |

## Run in simulation (CPU is enough)

Uses the `simpleflight` conda environment (see `../02_pytorch_training`):

```bash
cd flight_kit
export SF_H100_ROOT=$(realpath ../../02_pytorch_training/SimpleFlight)
CUDA_VISIBLE_DEVICES= python scripts/fly.py --backend sim --traj fig8_normal -y
```

## Fly the real drone

```bash
cd flight_kit
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-laptop.txt
python scripts/fly.py --backend cflib --check          # motors stay off
python scripts/fly.py --backend cflib --hover-only     # first flight and thrust calibration
python scripts/fly.py --backend cflib --traj fig8_slow --thrust-scale 1.22
```

Our drone needed a thrust scale of 1.22; calibrate your own first (`FLY_STEPS.md`).

## Real-flight results (thrust scale 1.22)

MED is the mean horizontal distance to the reference.

| Path | MED (m) | Result |
|---|---|---|
| Pentagram slow | 0.085 | Completed |
| Fig-8 slow | 0.089 | Stopped at 27.6 s by a radio gap |
| Polynomial | 0.078, 0.077 | Completed (two flights) |
| Fig-8 normal | 0.190 | Completed |
| Fig-8 fast | 0.195 | Completed |
| Zigzag | 0.099 | Completed |
