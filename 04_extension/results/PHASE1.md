# Phase 1 — Diagnosis + baseline robustness (2026-12-08)

Script: `SimpleFlight/scripts/eval_robust.py` (sf_ext copy), plot: `scripts/plot_robust.py`, runner: `run_phase1.sh`.
Grid: kf_scale {0.70,0.75,0.82,0.90,1.00,1.10} x lemniscate {slow T=15 s, normal T=5.5 s, fast T=3.5 s} (paper/track.py settings),
1000 steps (10 s), deterministic policy, 16 envs/cell (rep 0 = paper's level start, reps 1-15 = random initial roll/pitch within ±0.1π).
Crash = env's own termination (error > 1 m or z < 0.1 m). Saturation = commanded thrust ratio (PWM/65536, after the 0.9 clamp) > 0.85.
Validation: deploy.pt, normal, kf 1.0, nominal start -> 0.042 m (known reference 0.0419 m).

Policies
- deploy: authors' models/deploy.pt (md5 b682e23c…)
- ours: sf_train main run seed 0, iteration 15,000 (final), `sf_train/SimpleFlight/scripts/outputs/track/12-06_17-44/wandb/offline-run-20261206_174442-mr5oe7f6/files/checkpoint_final.pt` (md5 910e5869…, = sf_deploy_ours/models/ours_final.pt)
- A3_dr: existing ablation A3 (t2w DR ±30 %, 3,000 iterations) — extra reference, no new training

Files: `results/phase1/robust_<policy>.csv` (+ .json, per-env .npz), combined `results/phase1_all.csv`, plot `results/phase1_all_heatmap.png`, log `logs/phase1_eval.log`.
GPU use: one gpurun job, ~8 min (≈0.15 GPU-h).
