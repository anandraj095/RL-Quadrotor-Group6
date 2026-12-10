#!/bin/bash
# usage: run_train.sh <run_name> <extra hydra overrides...>   — one gpurun training job (Track_versionA randomisation)
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/sf_ext/SimpleFlight
name=$1; shift
cd $HOME/projects/sf_ext/SimpleFlight/scripts
echo "[$(date '+%F %T')] START $name $*"
gpurun $HOME/miniconda3/envs/simpleflight/bin/python train_torch.py task=Track_versionA \
  wandb.mode=offline wandb.entity=null wandb.run_name=$name seed=0 max_iters=2000 save_interval=100 \
  hydra.run.dir=$HOME/projects/sf_ext/SimpleFlight/scripts/outputs/$name "$@"
echo "[$(date '+%F %T')] END $name exit=$?"
