#!/bin/bash
# Phase 2 / Version A: fine-tune deploy.pt with kf/Tm/mass randomisation (cfg/task/Track_versionA.yaml)
# 100 iterations critic-only (actor lr 0) + 2000 iterations full PPO, paper hyper-parameters, checkpoint every 100.
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/sf_ext/SimpleFlight
cd $HOME/projects/sf_ext/SimpleFlight/scripts
exec gpurun $HOME/miniconda3/envs/simpleflight/bin/python train_torch.py task=Track_versionA \
  wandb.mode=offline wandb.entity=null wandb.run_name=versionA seed=0 \
  model_dir=$HOME/projects/sf_ext/checkpoints/deploy.pt +actor_freeze_iters=100 max_iters=2100 save_interval=100 \
  hydra.run.dir=$HOME/projects/sf_ext/SimpleFlight/scripts/outputs/versionA
