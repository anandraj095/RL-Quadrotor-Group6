#!/bin/bash
# Phase 1: robustness grid for deploy.pt, our policy (main run, iter 15000) and ablation A3 (t2w DR +-30%)
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/sf_ext/SimpleFlight
PY=$HOME/miniconda3/envs/simpleflight/bin/python
cd $HOME/projects/sf_ext/SimpleFlight/scripts
for p in deploy:deploy.pt ours:ours_final.pt A3_dr:A3_dr_t2w30_final.pt; do
  label=${p%%:*}; ck=${p#*:}
  $PY eval_robust.py wandb.mode=disabled wandb.entity=null task.use_eval=1 \
    model_dir=$HOME/projects/sf_ext/checkpoints/$ck +label=$label +out_dir=$HOME/projects/sf_ext/results/phase1 \
    +reps=16 hydra.run.dir=$HOME/projects/sf_ext/logs/hydra/phase1_$label 2>&1 | grep -E "eval_robust|kf=|\] [0-9.]+ s|Error|error:"
done
