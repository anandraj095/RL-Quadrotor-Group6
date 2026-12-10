# sf_ext — Phase 1 & 2: what was done, where it is, how to use it

All work is in `~/projects/sf_ext` (code copy = `SimpleFlight/`, git branch `ext`). Nothing outside sf_ext was changed.

## Phase 1 — diagnosis / baseline robustness grid
Done: wrote `SimpleFlight/scripts/eval_robust.py` (kf_scale × trajectory grid, 16 runs/cell) and `plot_robust.py`;
evaluated deploy.pt, our main-run policy (iteration 15,000) and ablation A3.
- Notes/conclusions: `results/PHASE1.md`
- Plot: `results/phase1_all_heatmap.png`; table: `results/phase1_all.csv`
- Per policy: `results/phase1/robust_<policy>.csv|json`, per-run raw data `per_env_<policy>_<traj>.npz`
- Checkpoints used (copies): `checkpoints/deploy.pt`, `checkpoints/ours_final.pt`, `checkpoints/A3_dr_t2w30_final.pt`

## Phase 2 — Version A (kf/Tm/mass randomisation, fine-tuned from deploy.pt)
Done: kf_scale randomisation in `omni_drones/envs/torch_sim/drone.py`; config `cfg/task/Track_versionA.yaml`;
`+actor_freeze_iters` (critic warm-up) in `scripts/train_torch.py`; 100 + 2,000 iterations (≈3.3 GPU-h); evaluation; export.
- Notes: `results/PHASE2.md`; plots `results/phase2_compare_lines.png`, `results/phase2_compare_heatmap.png`; table `results/phase2_compare.csv`
- Per checkpoint: `results/phase2/robust_versionA*.csv`
- **Policy to fly: `export/versionA/versionA_actor.pt`** (same format as sf_deploy `models/*_actor.pt`)
- `export/versionA/versionA.pt` = full checkpoint (deploy.pt format: actor + critic + value normaliser)
- `export/versionA/versionA_state_dict.pt` = bare state_dict (LayerNorm → 3×[Linear, ELU, LayerNorm] → fc_mean; apply tanh)
- All training checkpoints (every 100 it): `SimpleFlight/scripts/outputs/versionA/12-08_01-48/wandb/offline-run-20261208_014801-95jjtq5s/files/`
- Logs: `logs/train_versionA.log`, `logs/phase1_eval.log`, `logs/phase2_eval.log`

## How to use

### Fly Version A on the Crazyflie (laptop, sf_deploy_ours kit)
1. Copy `export/versionA/versionA_actor.pt` to the laptop, e.g. `sf_deploy_ours/models/versionA_actor.pt`.
2. Test in the kit's simulator first, with a weak drone (fly.py's own sim backend):
   `python scripts/fly.py --backend sim --traj fig8_slow --track-model models/versionA_actor.pt --thrust-scale 1.0`
3. Real drone — **no 1.22 factor** (Version A was trained for weak drones): always pass `--thrust-scale 1.0` and do not pass `--mass`.
   Order: hover → `fig8_slow` → `fig8_normal` → `fig8_fast` (last; still thrust-limited in sim at kf 0.82).
   `python scripts/fly.py --backend cflib --traj fig8_slow --track-model models/versionA_actor.pt --thrust-scale 1.0`
   Expected in sim at kf 0.82: ~3–4 cm (slow), ~6 cm (normal), ~23 cm (fast) mean error; z sag ~3 cm on slow/normal.
4. Compare with the logs: thrust PWM should still be ~52–55k (that is the physics), but the z sag should be much smaller than with deploy.pt.

### Re-run the robustness grid on any checkpoint (server)
```bash
cd ~/projects/sf_ext
gpurun bash ./run_eval.sh <out_subdir> <label>:<checkpoint file in sf_ext/checkpoints/> [more label:file ...]
# e.g. gpurun bash ./run_eval.sh mytest versionA:versionA_final.pt
cd results && PYTHONNOUSERSITE=1 ~/miniconda3/envs/simpleflight/bin/python ../SimpleFlight/scripts/plot_robust.py \
    my_compare phase1/robust_deploy.csv mytest/robust_versionA.csv      # -> my_compare.csv/_heatmap.png/_lines.png
```
Options (Hydra `+key=`): `+reps=16`, `'+kf_scales=[0.7,0.82,1.0]'`, `'+trajs=[slow,fast]'`, `+sat_thr=0.85`, `+init_tilt=0.1`.
~2.6 min of GPU per policy. A history policy (Version B) needs `EXTRA_OVERRIDES="+task.history_k=10"`.

### Train again / longer (server)
```bash
cd ~/projects/sf_ext && tmux new -s ext_train
./run_train.sh <run_name> model_dir=$HOME/projects/sf_ext/checkpoints/versionA_final.pt     # 2,000 it ≈ 3 GPU-h
```
Randomisation ranges: edit `SimpleFlight/cfg/task/Track_versionA.yaml` (`kf_scale`, `tau_scale`, `mass_scale`).

### Export another checkpoint for the laptop
```bash
cd ~/projects/sf_ext && export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
~/miniconda3/envs/simpleflight/bin/python ~/projects/sf_deploy/scripts/export_policy.py <ckpt.pt> <out_actor.pt> --kind track
~/miniconda3/envs/simpleflight/bin/python SimpleFlight/scripts/export_check.py <ckpt.pt> <out_actor.pt>   # must print < 1e-5
```

## Metric definitions (eval_robust.py)
mean/max error = |p − p_ref| over surviving steps; crash = episode ended early (error > 1 m or z < 0.1 m);
flip = body z-axis pointed down; sat_pct = % steps with thrust ratio (PWM/65536, after the 0.9 clamp) > 0.85;
z_off = mean (z − z_ref), negative = sagging. kf_scale 0.82 ≈ our drone (1/1.22).
