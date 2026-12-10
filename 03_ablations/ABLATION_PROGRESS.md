# Ablation progress (auto-generated 2026-12-10 23:20, every 30 min)

Training metrics are the latest logged values (tracking_error in m, from training episodes).
Baseline for A1–A5 = main_seed0 at the same iteration (3,000). Latest checkpoints copied to `ablations/results/<run>/latest.pt`; full history in `ablations/results/progress.csv`.

| run | iteration | tracking_error | ema | episode_len | return |
|---|---|---|---|---|---|
| main_seed0 | 15000 | 0.06296 | 0.05748 | 972.1 | 1.114e+04 |
| A1_nosmooth | 3000 | 0.04942 | 0.04491 | 975.6 | 9417 |
| A2_offset_t2w130 | 3000 | 0.07424 | 0.07486 | 955.7 | 1.088e+04 |
| A3_dr_t2w30 | 3000 | 0.103 | 0.1275 | 909.2 | 1.017e+04 |
| A4_time_actor | 3000 | 0.1126 | 0.1541 | 872.2 | 9812 |
| A5_batch2048 | 12000 | 0.06753 | 0.06541 | 963.5 | 1.102e+04 |

## Queue status
```
2026-12-06 19:18:20 A1_nosmooth START overrides: task.reward_action_smoothness_weight_init=0 task.reward_smoothness_max=0
2026-12-07 00:45:01 A1_nosmooth TRAIN_EXIT=0 last_checkpoint=/home/rl-group6/projects/sf_train/SimpleFlight/scripts/outputs/abl_A1_nosmooth/12-06_19-25/wandb/offline-run-20261206_192518-xsh7rood/files/checkpoint_final.pt
2026-12-07 00:47:32 A1_nosmooth EVAL done -> /home/rl-group6/projects/sf_train/ablations/results/A1_nosmooth/eval/summary.txt
A1_nosmooth DONE 2026-12-07 00:47:32
2026-12-07 00:47:32 A2_offset_t2w130 START overrides: +task.randomization.drone.train.t2w_scale=[1.3,1.3]
2026-12-07 06:05:20 A2_offset_t2w130 TRAIN_EXIT=0 last_checkpoint=/home/rl-group6/projects/sf_train/SimpleFlight/scripts/outputs/abl_A2_offset_t2w130/12-07_00-47/wandb/offline-run-20261207_004734-1devss1l/files/checkpoint_final.pt
2026-12-07 06:06:40 A2_offset_t2w130 EVAL done -> /home/rl-group6/projects/sf_train/ablations/results/A2_offset_t2w130/eval/summary.txt
A2_offset_t2w130 DONE 2026-12-07 06:06:40
2026-12-07 06:06:40 A3_dr_t2w30 START overrides: +task.randomization.drone.train.t2w_scale=[0.7,1.3]
2026-12-07 10:44:58 A3_dr_t2w30 TRAIN_EXIT=0 last_checkpoint=/home/rl-group6/projects/sf_train/SimpleFlight/scripts/outputs/abl_A3_dr_t2w30/12-07_06-06/wandb/offline-run-20261207_060642-htejecah/files/checkpoint_final.pt
2026-12-07 11:00:16 A3_dr_t2w30 EVAL done -> /home/rl-group6/projects/sf_train/ablations/results/A3_dr_t2w30/eval/summary.txt
A3_dr_t2w30 DONE 2026-12-07 11:00:16
2026-12-07 11:00:16 A4_time_actor START overrides: task.time_encoding=true
2026-12-07 15:39:09 A4_time_actor TRAIN_EXIT=0 last_checkpoint=/home/rl-group6/projects/sf_train/SimpleFlight/scripts/outputs/abl_A4_time_actor/12-07_11-02/wandb/offline-run-20261207_110232-8zwisw9k/files/checkpoint_final.pt
2026-12-07 15:40:27 A4_time_actor EVAL done -> /home/rl-group6/projects/sf_train/ablations/results/A4_time_actor/eval/summary.txt
A4_time_actor DONE 2026-12-07 15:40:27
2026-12-07 15:40:27 A5_batch2048 START overrides: task.env.num_envs=2048
2026-12-08 07:03:41 A5_batch2048 TRAIN_EXIT=0 last_checkpoint=/home/rl-group6/projects/sf_train/SimpleFlight/scripts/outputs/abl_A5_batch2048/12-07_15-40/wandb/offline-run-20261207_154029-nrlur52f/files/checkpoint_final.pt
2026-12-08 07:05:00 A5_batch2048 EVAL done -> /home/rl-group6/projects/sf_train/ablations/results/A5_batch2048/eval/summary.txt
A5_batch2048 DONE 2026-12-08 07:05:00
2026-12-08 07:05:00 queue finished
```

## Sim evaluation (final checkpoints, 6 trajectories)

**A1_nosmooth**
```
gpurun: queued (position 1); waiting for a free GPU...
gpurun: job 7104 on GPU(s) [1] [guaranteed] remaining budget 98.5h
normal: [eval_torch] steps=1000 mean position error=0.0256 m  max=0.2990 m
fast: [eval_torch] steps=1000 mean position error=0.0563 m  max=0.4931 m
slow: [eval_torch] steps=1000 mean position error=0.0122 m  max=0.0928 m
poly: [eval_torch] steps=1000 mean position error=0.0292 m  max=0.2991 m
zigzag: [eval_torch] steps=1000 mean position error=0.0280 m  max=0.1596 m
pentagram: [eval_torch] steps=1000 mean position error=0.0236 m  max=0.1117 m
```

**A2_offset_t2w130**
```
gpurun: job 7107 on GPU(s) [1] [guaranteed] remaining budget 87.82h
normal: [eval_torch] steps=1000 mean position error=0.2875 m  max=0.4004 m
fast: [eval_torch] steps=348 mean position error=0.5848 m  max=0.9659 m
slow: [eval_torch] steps=1000 mean position error=0.2502 m  max=0.3165 m
poly: [eval_torch] steps=1000 mean position error=0.3185 m  max=0.4213 m
zigzag: [eval_torch] steps=1000 mean position error=0.3098 m  max=0.4584 m
pentagram: [eval_torch] steps=1000 mean position error=0.2764 m  max=0.4042 m
```

**A3_dr_t2w30**
```
gpurun: queued (position 1); waiting for a free GPU...
gpurun: job 7110 on GPU(s) [1] [guaranteed] remaining budget 78.52h
normal: [eval_torch] steps=1000 mean position error=0.0393 m  max=0.3607 m
fast: [eval_torch] steps=1000 mean position error=0.1059 m  max=0.5864 m
slow: [eval_torch] steps=1000 mean position error=0.0209 m  max=0.1181 m
poly: [eval_torch] steps=1000 mean position error=0.0500 m  max=0.3375 m
zigzag: [eval_torch] steps=1000 mean position error=0.0446 m  max=0.1983 m
pentagram: [eval_torch] steps=1000 mean position error=0.0349 m  max=0.1368 m
```

**A4_time_actor**
```
gpurun: job 7113 on GPU(s) [1] [guaranteed] remaining budget 69.0h
normal: [eval_torch] steps=1000 mean position error=0.0408 m  max=0.3756 m
fast: [eval_torch] steps=1000 mean position error=0.0849 m  max=0.5957 m
slow: [eval_torch] steps=1000 mean position error=0.0243 m  max=0.1258 m
poly: [eval_torch] steps=1000 mean position error=0.0506 m  max=0.3574 m
zigzag: [eval_torch] steps=1000 mean position error=0.0445 m  max=0.2038 m
pentagram: [eval_torch] steps=1000 mean position error=0.0373 m  max=0.1361 m
```

**A5_batch2048**
```
gpurun: job 7122 on GPU(s) [0] [guaranteed] remaining budget 47.23h
normal: [eval_torch] steps=1000 mean position error=0.0364 m  max=0.3437 m
fast: [eval_torch] steps=1000 mean position error=0.0724 m  max=0.5609 m
slow: [eval_torch] steps=1000 mean position error=0.0198 m  max=0.1111 m
poly: [eval_torch] steps=1000 mean position error=0.0441 m  max=0.3367 m
zigzag: [eval_torch] steps=1000 mean position error=0.0416 m  max=0.2053 m
pentagram: [eval_torch] steps=1000 mean position error=0.0345 m  max=0.1433 m
```

