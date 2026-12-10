#!/bin/bash
# usage: run_eval.sh <out_subdir> label:ckpt [label:ckpt ...]   (ckpt relative to sf_ext/checkpoints) — one gpurun job
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/sf_ext/SimpleFlight
PY=$HOME/miniconda3/envs/simpleflight/bin/python
out=$1; shift
cd $HOME/projects/sf_ext/SimpleFlight/scripts
for p in "$@"; do
  label=${p%%:*}; ck=${p#*:}
  $PY eval_robust.py wandb.mode=disabled wandb.entity=null task.use_eval=1 ${EXTRA_OVERRIDES} \
    model_dir=$HOME/projects/sf_ext/checkpoints/$ck +label=$label +out_dir=$HOME/projects/sf_ext/results/$out \
    +reps=16 hydra.run.dir=$HOME/projects/sf_ext/logs/hydra/${out}_$label 2>&1 | grep -E "eval_robust|kf=|Error|error:"
done
