# Experiment log — SimpleFlight reproduction (Group 6)

## 2026-12-06 14:57 IST — Main training run, seed 0 (paper setting: 15,000 epochs)

**Pre-checks (14:57)**
- `tmux ls`: only the `claude` session; no train/eval processes of ours.
- `gpurun --status`: quota 100 GPU-h/week, 99.5 remaining. GPU0 = job 7078 (another user), GPU1 idle. Queue empty.
- `nvidia-smi`: GPU0 59 GB used, 0 % util. GPU1 61 GB used, 64 % util (another user's processes outside the broker).

**Command** (in tmux session `train`):
```bash
cd ~/projects/sf_train/SimpleFlight/scripts && gpurun ~/miniconda3/envs/simpleflight/bin/python \
  train_torch.py wandb.mode=offline wandb.entity=null total_frames=7864320000 save_interval=100 \
  seed=0 2>&1 | tee ~/projects/sf_train/logs/train_seed0.log
```
Official configs unchanged (cfg/train.yaml, cfg/task/Track.yaml, cfg/algo/mappo.yaml), PyTorch simulator.

**Status at 14:58**
- Running: gpurun job **7081** on **GPU 1** (H100 NVL), class guaranteed. No errors.
- Speed (first 5 iterations): **~16.5 s/iteration**, rollout_fps ≈ 34–36k frames/s.
  About 2× slower than the earlier ~7.3 s/epoch measurement, probably because GPU 1 is shared with another user's job.
- Estimate: 15,000 iterations × 16.5 s ≈ **69 h** → finishes around **2026-12-09 ~12:00 IST** if the speed stays the same.
  That uses about 69 of the 99.5 GPU-h quota.
- Checkpoint folder (every 100 iterations):
  `SimpleFlight/scripts/outputs/track/12-06_14-57/wandb/offline-run-20261206_145727-2ptpfx50/files/`
- Log: `logs/train_seed0.log`

**Aborted (2026-12-06 ~16:49 IST) at iteration 649.** A Ctrl-C in the `train` tmux pane killed the gpurun client and `tee`.
The job itself kept its GPU but its stdout pipe had no reader, so training stopped at its next print and the process hung
in shutdown (waiting on wandb-service, 0 % CPU). Last checkpoint: iteration ~601 (`checkpoint_315097088.pt`, 16:41) in
`outputs/track/12-06_14-57/...`. Up to then: episode length 54 → 830–970, tracking error 0.43 → 0.08–0.16 m.
17:44: killed with `gpurun --kill 7081`. Old log kept as `logs/train_seed0_aborted_iter649.log`.

## 2026-12-06 17:44 IST — Main training run, seed 0 — FRESH RESTART

Same settings. Output now goes straight to a file instead of a `tee` pipe, so Ctrl-C/disconnect only detaches the client:
```bash
cd ~/projects/sf_train/SimpleFlight/scripts && gpurun ~/miniconda3/envs/simpleflight/bin/python \
  train_torch.py wandb.mode=offline wandb.entity=null total_frames=7864320000 save_interval=100 \
  seed=0 > ~/projects/sf_train/logs/train_seed0.log 2>&1
```
- gpurun job **7099** on **GPU 0**, guaranteed, tmux session `train`. Quota left at start: 96.7 GPU-h.
- First iterations: **~6.4 s/iteration** (rollout_fps ≈ 100k; both GPUs otherwise idle) → 15,000 iterations ≈ 27 h
  → finish ≈ **Mon 2026-12-07 ~21:00 IST** if the speed holds.
- Checkpoints: `SimpleFlight/scripts/outputs/track/12-06_17-44/wandb/offline-run-20261206_174442-mr5oe7f6/files/`
- Watch: `tail -f ~/projects/sf_train/logs/train_seed0.log`; leave tmux with Ctrl-b d (never Ctrl-C).

## 2026-12-06 19:18 IST — Ablation queue (5 runs, parallel to main run, via gpurun broker)

Deadline: all ablations incl. real Crazyflie flights before 2026-12-10. User approved running in parallel with job 7099
(through the broker only, never force-killing other jobs) and periodic result storage.
Scripts: `ablations/` (common.sh, queue.sh, smoke.sh, snapshot.py). No SimpleFlight code changed — config overrides only.

| Run | Paper factor | Overrides |
|---|---|---|
| A1_nosmooth | 3 smoothness | `task.reward_action_smoothness_weight_init=0 task.reward_smoothness_max=0` |
| A2_offset_t2w130 | 4 bad SysID (thrust +30%) | `+task.randomization.drone.train.t2w_scale=[1.3,1.3]` |
| A3_dr_t2w30 | 4 DR thrust ±30% | `+task.randomization.drone.train.t2w_scale=[0.7,1.3]` |
| A4_time_actor | 2 time vector in actor | `task.time_encoding=true` |
| A5_batch2048 | 5 batch size | `task.env.num_envs=2048` |

All: `total_frames=1572864000` (= 3,000 iterations at 8,192 envs; same frames for A5), `seed=0`, `save_interval=100`,
`wandb.run_name=abl_<name>`. Baseline = main run (job 7099) checkpoint at the same frames (iteration 3,000).
After each run, queue.sh evaluates the final checkpoint on all 6 trajectories (one gpurun job) → `ablations/results/<name>/eval/summary.txt`.

**Smoke test** (gpurun job 7100, GPU 1, 19:01–19:12): all 5 configs trained 2 iterations with 256 envs, exit 0.
Evals failed only because the checkpoint path in the log is relative to `scripts/` → fixed in `common.sh` (`last_ckpt`),
re-tested on CPU with the A4 checkpoint + `task.time_encoding=true`: works (untrained policy: 72 steps, 0.54 m).
Verified `t2w_scale` reaches the config and is sampled per reset into the rotor KF.

**Launched 19:18**
- tmux `ablate`: `bash ablations/queue.sh >> logs/ablation_queue.log` — per-run logs `logs/abl_<name>.log`,
  status `ablations/results/queue_status.txt`. Runs are sequential; a failed run doesn't stop the queue;
  re-running queue.sh skips runs marked DONE.
- tmux `ablsnap`: `ablations/snapshot.py 1800` — every 30 min appends metrics to `ablations/results/progress.csv`,
  copies newest checkpoint to `ablations/results/<run>/latest.pt` (main run too), rewrites `docs/ABLATION_PROGRESS.md`.
- At launch GPU 1 was taken by another user's job (7101), so A1 is queued in the broker (position 1) and starts when
  a GPU frees (latest: when job 7099 ends ~Dec 7 16:30). Quota left: 95.0 GPU-h. Expected ablation cost ≈ 26 GPU-h.
- Stopping safely: `gpurun --kill <own job id>` only (never Ctrl-C a pane); finished results stay in `ablations/results/`.

**Finished 2026-12-07 18:22 IST** — 15,000 / 15,000 iterations (7.86e9 frames), 24 h 37 min, ~5.9 s/iteration, no errors.
Final training stats: tracking_error 0.063 m (EMA 0.057 m), episode length ~966/1000. Plateaued at ~0.065 m from ~iteration 11,000.
Final checkpoint: `SimpleFlight/scripts/outputs/track/12-06_17-44/wandb/offline-run-20261206_174442-mr5oe7f6/files/checkpoint_final.pt`
(151 checkpoints in that folder; iteration 3,000 = `checkpoint_1572864000.pt`). Not yet evaluated on the six eval trajectories.

## 2026-12-07 ~19:00–20:00 IST — Deployment kit for our policy: ~/projects/sf_deploy_ours
Copy of ~/projects/sf_deploy (unchanged original) with: our checkpoint_final.pt (md5 910e5869…) exported to
models/ours_actor.pt (default track policy); smooth start/stop of tracking (--track-ramp 2.0, --policy-blend 0.5);
cflib state stream as one compressed stateEstimateZ packet per tick (--state-log compressed). CPU-only checks:
verify_against_authors (exact match; closed loop fig8 slow/normal/fast 0.022/0.029/0.078 m vs deploy.pt 0.019/0.042/0.064 m),
unit tests, sim suite (logs/sim_smooth_start: 12/12 smooth flights ok; first-2-s max error e.g. fig8_normal 0.35 → 0.11 m),
fake-firmware cflib flights ok. Details: sf_deploy_ours/README.md section 0.

## 2026-12-08 ~01:30 IST — Six-trajectory sim evals for the report
`report_work/run_evals.sh` (ablations/common.sh `eval_one`, one gpurun job per policy, 16 envs, 1000 steps, mean 3D error m;
normal/fast/slow/poly/zigzag/pentagram):
- main final (15k): 0.0289 / 0.0782 / 0.0223 / 0.0427 / 0.0393 / 0.0328
- main iter 3001 (`checkpoint_1573388288.pt`; no file exactly at 3000): 0.0528 / 0.1052 / 0.0302 / 0.0676 / 0.0527 / 0.0459
- deploy.pt: 0.0419 / 0.0636 / 0.0190 / 0.0524 / 0.0427 / 0.0365
Results in `~/projects/report_work/eval/`. A5 still training (iter ~7,660 / 12,000 at 01:29).
Report: `docs/SimpleFlight_Group6_Report.pdf` (sources: `~/projects/report_work/build_report.py`, `figs.py`, LaTeX via pdflatex).

## 2026-12-08 12:05 IST — Ablation queue finished (all 5 DONE, exit 0)
Broker jobs: A1 7104 (Dec 6 19:25–Dec 7 00:45), A2 7107 (00:47–06:05), A3 7110 (06:06–10:45), A4 7113 (11:00–15:39),
A5 7122 (Dec 7 15:40–Dec 8 07:03; 12,000 iterations at 2048 envs took 15.4 h, ~2× the estimate). Quota left 47.2 GPU-h.
Sim eval of final checkpoints, mean 3D error (m), 1000 steps, normal / fast / slow / poly / zigzag / pentagram:
- A1 no smoothness:     0.0256 / 0.0563 / 0.0122 / 0.0292 / 0.0280 / 0.0236
- A2 thrust offset +30%: 0.2875 / 0.5848 (crash at step 348) / 0.2502 / 0.3185 / 0.3098 / 0.2764
- A3 thrust DR ±30%:    0.0393 / 0.1059 / 0.0209 / 0.0500 / 0.0446 / 0.0349
- A4 time in actor:     0.0408 / 0.0849 / 0.0243 / 0.0506 / 0.0445 / 0.0373
- A5 2048 envs:         0.0364 / 0.0724 / 0.0198 / 0.0441 / 0.0416 / 0.0345
Baseline (main iter 3001): 0.0528 / 0.1052 / 0.0302 / 0.0676 / 0.0527 / 0.0459. Files: ablations/results/<run>/eval/.

## 2026-12-08 ~12:10–13:00 IST — Follow-up sim tests + export of ablation policies for flight
**Sim tests** (`ablations/followup_tests.sh`, one gpurun job 7123, GPU 0; results `ablations/results/followup/`).
T1 time-vector OOD: 3000-step episodes, actor time input normalised by the training length 1000
(`ablations/eval_long.py`, in-memory patch, SimpleFlight unchanged). Mean 3D error (m), 3000 steps (1000-step value):
- normal: A4 0.053 (0.041) | base3k 0.041 (0.053) | main15k 0.020 (0.029)
- slow:   A4 0.055 (0.024) | base3k 0.026 (0.030) | main15k 0.019 (0.022)
→ A4 doubles its error once t > 1; policies without time in the actor don't. Matches paper Fig. 3c.
T2 thrust mismatch at eval (`+task.randomization.drone.train.t2w_scale=[s,s]`), normal / fast / poly, X = crash (step):
- x0.8: A3 0.055/0.263/0.050 | base3k 0.257/X501/0.247 | main15k 0.214/X147/0.184 | deploy 0.192/0.437/0.182 | A1 0.081/0.207/0.078 | A5 0.203/0.367/0.192
- x1.2: A3 0.042/0.109/0.037 | base3k 0.663/X238/X325 | main15k 0.196/0.154/0.188 | deploy 0.332/0.233/0.338 | A1 0.070/0.104/0.058 | A5 0.684/0.245/X263
→ thrust DR (A3) keeps nominal accuracy under ±20% thrust error; all non-DR policies lose 4–10x or crash.
**Export for flight** (CPU, `~/projects/sf_deploy_ours`): `scripts/export_policy.py <ckpt> models/abl_<run>_actor.pt --kind track`
for A1, A2, A3, A5 (A4 refused: time input changes obs size). `verify_against_authors.py --traj normal --steps 300`: all PASS
(actor == checkpoint 0.0; obs 4e-7; closed loop 300 steps A1 0.064, A2 0.311, A3 0.086, A5 0.078 m). Logs: `logs/verify_ablations/`.

## 2026-12-08 19:30-20:20 IST — Real-flight landing crashes diagnosed; landing fix; Version C training (C1, C2)
**Diagnosis** (logs ours_main.zip, version_A.zip -> ~/projects/report_work/real2/): our policy crashed after pentagram_slow
(00:45, 19:05) and zigzag (16:40), each 0.3-0.6 s AFTER tracking finished (tracking errors 5-15 cm). Our policy drifts in
heading ~-7 deg/s (training: random start yaw, no heading reward; spin reward 0.5/(1+w^4) ~ flat at 0.12 rad/s), so it
hands over to hover.pt at +-127..175 deg; hover.pt turns back to heading 0 at ~145 deg/s during braking/descent -> tilt 63-73
deg (4/9 landings failed). deploy.pt and Version A hand over at +20..60 deg: 15/15 landings ok. Sim reproduces it (landing
tilt 22-32 deg vs 2-6 deg). First fig8_fast crash (00:13) = thrust deficit (cap 72 %); second fig8_fast (18:59) ok (cap 19 %).
Version A was flown at thrust scale 1.22 (designed for 1.0): thrust at the 90 % cap ~40 % of ticks even on fig8_slow.

**Landing fix** in ~/projects/sf_deploy_ours (hover policy holds current heading via world-frame yaw rotation, yaw-rate clip
30 deg/s; flags --land-hold-yaw, --land-max-yaw-rate). Checks: action equivalence 1.8e-7; sim landing tilt 2-6 deg for
our policy (18 sim flights ok); tests/test_ours.py + test_command_chain.py ok; fake-firmware pentagram_slow flight ok.

**Version C training** (~/projects/sf_ext, user-approved, both GPUs): fine-tune from our checkpoint_final.pt,
100 it critic-only + 2,000 it PPO, 8192 envs, seed 0 (`run_versionC.sh C1|C2`, logs sf_ext/logs/train_versionC*.log).
- New code (defaults off): track.py `reward_heading_weight` (reward_pos * 0.5/(1+(yaw/0.5)^2) added to up+spin terms, stat
  `heading_error`); drone.py `kf_rotor_spread` (per-rotor KF x U(1-s,1+s)); train_torch.py log-line fix.
- C1 = cfg/task/Track_versionC1.yaml: released Track + heading reward (w 1.0). gpurun job 7137, GPU 0, ~1.6 s/it.
- C2 = Track_versionC2.yaml: Version A DR (kf 0.70-1.15, Tm 0.8-1.2, mass 0.95-1.10) + kf_rotor_spread 0.10 + heading
  reward. gpurun job 7138, GPU 1, ~5 s/it. Started 19:51 IST. Smoke test (2 it, 256 envs) passed for both.

## 2026-12-08/09 — Version C results (sf_ext/results/versionC/, logs/post_versionC*.log)
C1 finished 21:39 (exit 0), C2 01:11 (exit 0). Exported: sf_deploy_ours/models/versionC1_actor.pt (ckpt md5 7df37d53...),
versionC2_actor.pt (5b2dcec5...); export check max diff 5.4e-7 / 6.0e-7.
- 6-path sim (nominal drone; normal/fast/slow/poly/zigzag/pentagram): C1 0.039/0.076/0.020/0.049/0.042/0.035,
  C2 0.068/0.094/0.050/0.072/0.066/0.060 (ours 15k: 0.029/0.078/0.022/0.043/0.039/0.033).
- Kit sim, drone x1.22 heavy, noise+latency, scale 1.22, landing fix on: C1 12/12 flights ok incl. fig8_fast (MED 0.058),
  heading drift -11..-27 deg (ours: -76..-233), landing tilt 2-7 deg. C2 at 1.22: thrust at cap ~70 % (overcompensated),
  fig8_fast aborted; C2 at 1.0: take-off by hover.pt fails (kit applies one scale to hover AND track) -> needs a separate
  track-policy scale to be tested properly.
- Robustness (kf 0.82 ~ our drone): C1 x1.22 slow/normal/fast 0.020/0.040/0.085, no crash; C2 x1.0 0.069 (normal), fast 0.135, no crash.
