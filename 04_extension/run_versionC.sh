#!/bin/bash
# Version C (2026-12-08): heading-hold reward (+ C2: Version A DR + per-rotor kf spread), fine-tuned from OUR 15k policy.
# usage: run_versionC.sh C1|C2     100 it critic-only + 2000 it PPO, 8192 envs, seed 0, checkpoint every 100.
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/sf_ext/SimpleFlight
v=$1
cd $HOME/projects/sf_ext/SimpleFlight/scripts
echo "[$(date '+%F %T')] START version$v"
gpurun $HOME/miniconda3/envs/simpleflight/bin/python train_torch.py task=Track_version$v \
  wandb.mode=offline wandb.entity=null wandb.run_name=version$v seed=0 \
  model_dir=$HOME/projects/sf_ext/checkpoints/ours_final.pt +actor_freeze_iters=100 max_iters=2100 save_interval=100 \
  hydra.run.dir=$HOME/projects/sf_ext/SimpleFlight/scripts/outputs/version$v
echo "[$(date '+%F %T')] END version$v exit=$?"
