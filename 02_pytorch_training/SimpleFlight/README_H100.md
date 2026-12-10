# SimpleFlight on the IIITD H100 server (no Isaac Sim)

This is the authors' SimpleFlight repository with one change: the physics simulator.
The original code needs **Isaac Sim 2022.2.0 + Python 3.7**. Isaac Sim needs a GPU with
RT cores (RTX cards). The H100 NVL has none, and NVIDIA lists A100/H100 as **not supported**.
That is why the course sheet says "for simulation they need RTX 4090".

In SimpleFlight, Isaac Sim only moves one rigid body (the drone) per environment. The parts that
define the drone's behaviour were already plain PyTorch in the authors' code: the rotor/motor
model, the Crazyflie PID body-rate controller, the trajectories, the rewards, the observations
and PPO. They are **unchanged**. Only the rigid-body integration was rewritten in PyTorch
(`omni_drones/envs/torch_sim/`), so it runs on the H100, any other NVIDIA GPU, or a CPU.

**Validation.** The authors' own pretrained policy (`models/deploy.pt`, trained in Isaac Sim)
was run in this simulator with no retraining. On the figure-eight benchmark it flies the full 10 s
episode with **4.2 cm mean position error** and does not crash. An untrained policy crashes
within a second. So the dynamics match what the policy was trained on. Policies you train here save in
**exactly the same format** as `deploy.pt` (same keys and tensor shapes), so the authors'
deployment code can load them.

---

## 1. What runs where

| Machine | What you do there |
|---|---|
| **Your laptop** | SSH into the server, copy files, look at results. Later: real-drone deployment (Ubuntu 20.04 + ROS 2 + Crazyradio). Nothing needs to be installed on it for training. |
| **GPU server** `192.168.3.215`, user `rl-group6` | Install everything below; train and evaluate in simulation. Run GPU jobs with the **`gpurun`** prefix. |

Isaac Sim, Omniverse and Docker are **not needed** anywhere.

## 2. Copy this folder to the server

From your laptop, on the campus network or VPN:

```bash
scp SimpleFlight_H100.zip rl-group6@192.168.3.215:~
ssh rl-group6@192.168.3.215
unzip SimpleFlight_H100.zip && cd SimpleFlight
```

## 3. Install (one time, about 10–15 min)

Run this on the login shell. Installing does not use the GPU, so **don't** put `gpurun` in front:

```bash
bash setup_gpu_server.sh
```

The script installs everything into your home folder and needs no `sudo`:
- Miniforge (conda) in `~/miniforge3`, only if conda isn't already installed
- conda env `simpleflight` with Python 3.10
- PyTorch 2.0.1 built for CUDA 11.8. This build has H100 (sm_90) kernels and works with the server's newer driver.
- `tensordict` at commit 37e66d1 (version 0.1.2) plus a 1-line patch. The authors' private fork skips `None`
  outputs from the policy, and the patch reproduces that.
- `torchrl` at commit e39e701, the exact commit in the SimpleFlight README
- `wandb==0.15.12`. Newer wandb versions removed a function this code calls.
- SimpleFlight itself (`pip install -e .`)

The script ends by printing `SimpleFlight PyTorch simulator imports OK`.

## 4. Check the GPU scheduler

```bash
conda activate simpleflight
gpurun nvidia-smi
gpurun python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The second command should print `True NVIDIA H100 NVL`. If `gpurun` needs extra options
(GPU count, time limit…), check the professor's guides at http://192.168.3.214/ and
http://192.168.3.215 (campus network only). They also say whether `gpurun` sets
`CUDA_VISIBLE_DEVICES`. If it does, keep `cuda:0` in the commands below.

## 5. Sanity test: run the authors' pretrained policy (about 1 min)

```bash
cd scripts
gpurun python eval_torch.py wandb.mode=disabled wandb.entity=null \
    task.env.num_envs=16 task.use_eval=1 task.eval_traj=normal \
    model_dir=../models/deploy.pt
```

Expected output (numbers will be close but not identical):
```
[eval_torch] steps=1000 mean position error=0.04 m ...
eval/stats.episode_len: 1000.0
```
The script also writes `eval_traj.png` (top view, drone vs. reference) and `eval_traj.csv`.
To try other trajectories, change `task.eval_traj` to `slow`, `fast`, `poly`, `zigzag` or `pentagram`.

## 6. Short training run to measure speed

```bash
gpurun python train_torch.py wandb.mode=offline wandb.entity=null max_iters=20
```

Check `rollout_fps` in the output: that's simulated steps per second. One iteration is
`num_envs × 64` = 8192 × 64 = 524,288 steps. Both GPUs were already ~100 % busy with other
groups' jobs when you checked, so speed depends on how loaded they are. Memory is not a problem
(8192 drones plus 256-unit MLPs need a few GB).

## 7. Full training

Training takes hours, so use `tmux` to keep it running after you disconnect:

```bash
tmux new -s train
conda activate simpleflight && cd ~/SimpleFlight/scripts
gpurun python train_torch.py wandb.mode=offline wandb.entity=null \
    total_frames=2000000000 save_interval=100
# detach: Ctrl-b then d      re-attach later: tmux attach -t train
```

- `total_frames` in `cfg/train.yaml` is 9×10⁹, an upper bound. Choose a value from the
  `rollout_fps` measured in step 6. Watch `train/stats.tracking_error` and stop once it plateaus.
- Checkpoints are saved to `scripts/outputs/track/<date>/wandb/offline-run-*/files/checkpoint_*.pt`.
  Use `wandb.mode=offline`, **not** `disabled`: with `disabled`, checkpoints go to `/tmp`.
- `wandb.entity=null` is required. The config contains the author's account (`chenjy`).
  For online graphs, run `wandb login` once and use `wandb.mode=online wandb.entity=<your-wandb-username>`.
  Or keep offline and later run `wandb sync outputs/track/<run>/wandb/offline-run-*`.
- Other config values (rewards, PPO, `num_envs`, ...) are the authors' and live in `cfg/task/Track.yaml`
  and `cfg/algo/mappo.yaml`. Override them on the command line as `task.<key>=...` or `algo.<key>=...`.
  Note: the env/sim settings are under `task.`, e.g. `task.env.num_envs=4096`, `task.sim.device=cuda:0`.
- Domain randomization: the `randomization:` block in `Track.yaml` (commented out by the authors)
  works with the same keys: `mass_scale, inertia_scale, t2w_scale, f2m_scale, drag_coef_scale, tau_up, tau_down, tau_scale`.

Evaluate your checkpoint the same way as in step 5:
```bash
gpurun python eval_torch.py wandb.mode=disabled wandb.entity=null task.env.num_envs=16 \
    task.use_eval=1 task.eval_traj=normal model_dir=$(realpath outputs/track/<run>/.../checkpoint_final.pt)
```

## 8. What was changed (for your report)

New files:
- `omni_drones/envs/torch_sim/drone.py`: batched 6-DoF Crazyflie rigid body in PyTorch
  (semi-implicit Euler at dt = 0.01 s, like PhysX with 1 substep). It reuses the authors' `RotorGroup`
  motor model. Mass, inertia and rotor layout come from the authors' `crazyflie.yaml` and
  `cf2x_pybullet.usd`: 32.1 g body + 4 × 0.1 g rotors, rotors at (±0.028, ±0.028) m. It includes PhysX's default
  angular damping of 0.05 (change it with `+task.sim.angular_damping=<value>`).
- `omni_drones/envs/torch_sim/base_env.py`: replaces `IsaacEnv` with the same TorchRL interface.
- `omni_drones/envs/torch_sim/track.py`: **generated** from the authors' `envs/single/track.py`
  by `h100_port/make_track_torch.py`. Only Isaac-specific lines differ (imports, scene creation, debug drawing).
  Rewards and observations are byte-identical.
- `scripts/train_torch.py`, `scripts/eval_torch.py`: generated from `train.py`/`eval.py` by
  `h100_port/make_*_torch.py`. They create the PyTorch env instead of launching Isaac Sim.
  `eval_torch.py` also saves the trajectory plot.

Small edits to 4 existing files make the Isaac imports optional, plus a Python 3.10 fix
(`collections.Callable`). See `h100_port/changes_to_original_files.diff`. The original
`train.py`/`eval.py` still work unchanged on an RTX machine with Isaac Sim.

Limitations compared with Isaac Sim:
- No 3D viewer or videos. Use `eval_traj.png` instead.
- Only the **Track** task with the **Crazyflie** is ported, which is what the paper and the deployment use.
  `Hover` can be ported the same way if you need it. A pretrained `hover.pt` for take-off already ships
  with the deployment repo.
- No ground contact: the episode ends at z < 0.1 m anyway, as in the original.
- Rotor gyroscopic effects are ignored (each rotor is 0.1 g, negligible).

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `g++: not found` / extension build fails | The script installs a compiler via conda. Re-run it. |
| `git clone` / `pip` can't connect | The server needs internet. Ask the TA; or clone/download on your laptop and `scp` the folders into `third_party_src/`. |
| `CUDA error: no kernel image is available` | Wrong torch build. Re-run `pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118` |
| `torch.cuda.is_available()` is False | You forgot `gpurun`. |
| `CUDA out of memory` | Another group is using that GPU's memory. Try `task.env.num_envs=4096` or wait. |
| `Could not override 'sim.device'` | Use `task.sim.device=...` and `task.env.num_envs=...` (they live under `task`). |
| `KeyError: '_done_spec'` | You're using `IsaacEnv`. Use the `*_torch.py` scripts. |
| wandb permission error for `chenjy` | Add `wandb.entity=null` (or your username). |

## 10. Next step from the course sheet: the real Crazyflie

This is the **laptop** side and needs no GPU. Install it on an Ubuntu 20.04 machine with a Crazyradio:
ROS 2 Galactic, then the `crazyswarm_SimpleFlight` repo (custom firmware in `crazyflie-firmware/`,
flight scripts `crazyflie_examples/rl_track.py`), plus the SimpleFlight `deployment` branch.

Before you plan that, ask the professor how the drone's position will be measured.
The authors' scripts expect a **motion-capture system over VRPN** (`motion_capture.yaml`), while the lab
kit is described as "Crazy Flie 2.0 with localization and AI deck". Also note the paper used a Crazyflie **2.1**,
and your drone is a 2.0.
