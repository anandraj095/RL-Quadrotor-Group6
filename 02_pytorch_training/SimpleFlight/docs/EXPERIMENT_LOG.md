# Experiment log — SimpleFlight Track on H100 (torch_sim)

Goal: train the Track policy for 15,000 iterations (8192 envs x 64 steps = 524,288 frames/iter)
with the authors' config unchanged, using as little wall-clock time as possible.

## 2026-12-05

### Env repair
- `cflib` 0.1.34 and `cfclient` were installed into `simpleflight` at 20:38 and upgraded numpy to 2.2.6, which broke wandb/torch.
- `pip uninstall -y cfclient cflib && pip install "numpy<2" "scipy<1.14"` -> numpy 1.26.4, scipy 1.13.1.
- GPU eval of deploy.pt (normal, 16 envs): **mean error 0.0419 m, max 0.3450 m, 1000/1000 steps** (cuda:0).
- 20-iter smoke test `train_torch.py wandb.mode=offline wandb.entity=null max_iters=20`: OK, ~7.3 s/iter
  (~72k frames/s). Run dir: `scripts/outputs/track/12-05_23-10/`.

### Step 0: backup
- `git init`, extended `.gitignore` (third_party_src/, scripts/eval_traj.*), baseline commit `1f58663`.

### Step 1: GPU contention (23:27)
- `nvidia-smi`: GPU 0 79% util, 81.5/95.8 GB used, 318 W. GPU 1 17% util, 40.7/95.8 GB used, 92 W.
- Processes: rl-group4 runs ~25 x `Drift-Aware-BGD` (854 MB each) plus ~7-9 x `fedqcl-sync` (~2 GB each) on *both* GPUs.
  chirag23176 `4DFM` job (46 GB) on GPU 0. These rl-group4 processes are not shown as broker jobs in `gpurun --status`.
- `gpurun --status`: GPU 0 = job 7035 chirag23176 (guaranteed), GPU 1 idle, queue empty. Quota 100 GPU-h/week.
- gpurun has no option to pick a GPU (only `-g N` = number of GPUs). The broker gives each job a dedicated idle GPU.
  Our jobs landed on GPU 1 (the less loaded one). Docs: http://192.168.3.215/usage_policy.html, user-manual.html.

### Step 2: profile (scripts/profile_iter.py, new file)
- `PROFILE_OUT=... gpurun python profile_iter.py wandb.mode=disabled wandb.entity=null max_iters=10 save_interval=-1`
- Iteration times (s): 4.95, 7.51, 7.20, 7.31, 8.43, 11.24, 13.23 (traced), [399 = profiler export artifact], 9.90.
  Timed iters 3,4,5,8 mean = 9.2 s (incl. per-call cuda.synchronize timers). Smoke test without timers: ~7.3 s.
- Split (s/iter, per-call synchronize timers):
  physics 0.063 | rest of env step (rotors, obs, reward) 0.280 | PID transform 0.099 | policy inference 0.113 |
  torchrl/tensordict rollout overhead ~7.0 | PPO train_op 0.58 | other (episode stats, logging) ~1.0
- torch.profiler, one iteration: 58,354 aten::item, 23,439 cudaStreamSynchronize, 43,336 cudaMemcpyAsync,
  6,051 nonzero, 155,240 copy_.

### Step 3: reference
- `gpurun python sim_reference.py +ref.mode=save` (new file; first try failed on a bug in my script: action_spec indexing, fixed)
  -> scripts/reference/sim_ref_200.pt: 1024 envs, 199 recorded steps, 32-dim state, 3239 done/reset events, no NaN.
- deploy.pt eval (normal, 16 envs): **0.0419 m mean, 0.3450 m max, 1000/1000 steps**.

## 2026-12-06

### Reference self-check (unchanged code)
- `gpurun python sim_reference.py +ref.mode=compare` (job 7044, GPU 1): state/reward/obs max|diff| = **0.000e+00**, PASS.
  The simulator is bit-for-bit deterministic with fixed seeds, so the 1e-4 test is meaningful.

### Stack-traced profile
- Edited my own scripts/profile_iter.py: PROFILE_STACK=1 option, profiler export time no longer counted in the next iteration.
- `PROFILE_STACK=1 gpurun python profile_iter.py wandb.mode=disabled wandb.entity=null max_iters=8 save_interval=-1` (job 7045, GPU 1)
- Iteration times: 6.62, 11.99, 11.33, 10.81, 10.96, 11.51 s (slower than yesterday's 7-9 s; same code -> machine load).
  Split: rollout overhead 8.35 s (75%), other 1.30 s (12%), PPO 0.81 s (7%), sim+PID+policy 0.64 s (6%).
- Same sync counts per iteration as before (58,354 item, 23,439 stream syncs; ~912 item per env step).
- with_stack gave **no Python stacks** for these ops (torch 2.0.1 profiler), so sources still unattributed.
