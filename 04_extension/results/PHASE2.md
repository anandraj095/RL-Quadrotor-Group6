# Phase 2 — Version A: SysID-style kf/Tm/mass randomisation, fine-tuned from deploy.pt (2026-12-08)

Config: `SimpleFlight/cfg/task/Track_versionA.yaml` = released Track.yaml + randomization.drone.train
{kf_scale [0.70,1.15], tau_scale [0.8,1.2] (per rotor), mass_scale [0.95,1.10]}, resampled per env at every reset.
Observation (42-d), rewards, PPO hyper-parameters (cfg/algo/mappo.yaml): unchanged.
Run: `run_versionA.sh` — start from deploy.pt (it contains critic + value-norm); 100 iterations critic-only (actor lr 0,
verified bit-identical actor after the frozen phase) + 2,000 iterations full PPO, 8192 envs, seed 0.
gpurun job 7120, GPU 0, 01:48–05:04 IST (3 h 16 min, ~5.6 s/it) ≈ 3.3 GPU-h. Log: logs/train_versionA.log.
Checkpoints (every 100 it): SimpleFlight/scripts/outputs/versionA/12-08_01-48/wandb/offline-run-20261208_014801-95jjtq5s/files/
Eval: gpurun job 7121 (≈0.2 GPU-h): final + iterations 600/1100/1600 -> results/phase2/.
Comparison: results/phase2_compare.csv, phase2_compare_heatmap.png, phase2_compare_lines.png.

Export (export/versionA/): versionA.pt (deploy.pt format, md5 3c1f1fb7…), versionA_actor.pt (sf_deploy export_policy.py
format: LayerNorm -> 3x[Linear, ELU, LayerNorm] -> mean, tanh; loads in fly.py), versionA_state_dict.pt (bare state_dict).
export_check.py: exported actor == checkpoint actor (max diff 4e-7).
