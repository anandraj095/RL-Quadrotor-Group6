# 2. Training the authors' model in PyTorch

The official code needs Isaac Sim, which does not run on our H100 GPUs. We rewrote only the rigid-body physics in
PyTorch. Rewards, observations, trajectories, motor model, rate controller and PPO are the authors' code.

| Path | Content |
|---|---|
| `SimpleFlight/` | The authors' code with our PyTorch simulator. Details: `SimpleFlight/README_H100.md` |
| `SimpleFlight/omni_drones/envs/torch_sim/` | **The new simulator** |
| `SimpleFlight/scripts/train_torch.py`, `eval_torch.py` | Training and evaluation without Isaac Sim |
| `flight_kit/` | Flight kit for our policy: smooth start/stop, compact state stream, heading-safe landing |
| `flight_kit/models/ours_final.pt` | **Our trained policy**, 15,000 iterations (`ours_actor.pt` is the version we fly) |
| `train_seed0.log` | Log of the main training run |
| `sim_eval/` | Our policy at 15,000 iterations (`main_final`) and about 3,000 (`main_it3000`), six trajectories |
| `real_flights/` | 10 logged flights of our policy (9 tracking, 1 hover) |
| `EXPERIMENT_LOG.md` | Dated log of all runs, ablations and extensions |

Left out of `SimpleFlight/` to keep the repository small: 3D models of drones we do not use
(`robots/rotors_description/`, `air.usd`, `transport_group.usd`). They are in the official repository.

## Install

```bash
cd SimpleFlight
bash setup_gpu_server.sh
conda activate simpleflight
```

## Check the simulator with the authors' policy (expected error about 0.042 m)

```bash
cd SimpleFlight/scripts
python eval_torch.py wandb.mode=disabled wandb.entity=null task.env.num_envs=16 \
    task.use_eval=1 task.eval_traj=normal model_dir=../models/deploy.pt
```

Add `task.sim.device=cpu` to run without a GPU.

## Train (the command of our main run: 15,000 iterations, 24 h 37 min on one H100)

```bash
cd SimpleFlight/scripts
python train_torch.py wandb.mode=offline wandb.entity=null total_frames=7864320000 save_interval=100 seed=0
```

## Real-flight results

| Path | Thrust scale | MED (m) | Result |
|---|---|---|---|
| Fig-8 slow | 1.271 | 0.089 | Completed |
| Fig-8 normal | 1.721 | 0.205 | Invalid: scale mistyped |
| Fig-8 fast | 1.271 | 0.213 | Crash: lack of thrust |
| Pentagram slow | 1.271 | 0.102 | Crash on landing |
| Fig-8 slow | 1.22 | 0.088 | Completed |
| Polynomial | 1.22 | 0.075 | Completed |
| Zigzag | 1.22 | 0.111 | Crash on landing |
| Fig-8 fast | 1.22 | 0.194 | Completed |
| Pentagram slow | 1.22 | 0.106 | Crash on landing |

The landing fix in `flight_kit/` was written after these crashes and has been tested only in simulation.
