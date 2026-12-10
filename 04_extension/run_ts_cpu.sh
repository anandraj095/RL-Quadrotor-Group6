#!/bin/bash
# CPU comparison: deploy/ours flown with the 1.22 thrust multiplier vs Version A at 1.0 (reduced grid, 4 threads)
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/projects/sf_ext/SimpleFlight OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
PY=$HOME/miniconda3/envs/simpleflight/bin/python
cd $HOME/projects/sf_ext/SimpleFlight/scripts
for spec in deploy_x1.22:deploy.pt:1.22 ours_x1.22:ours_final.pt:1.22 versionA_x1.0:versionA_final.pt:1.0; do
  IFS=: read label ck ts <<< "$spec"
  $PY -c "import torch; torch.set_num_threads(4)" ; \
  $PY eval_robust.py wandb.mode=disabled wandb.entity=null task.use_eval=1 task.sim.device=cpu \
    model_dir=$HOME/projects/sf_ext/checkpoints/$ck +label=$label +thrust_scale=$ts +out_dir=$HOME/projects/sf_ext/results/thrust_scale \
    +reps=8 '+kf_scales=[0.75,0.82,0.9]' hydra.run.dir=$HOME/projects/sf_ext/logs/hydra/ts_$label 2>&1 | grep -E "eval_robust|kf=|\] [0-9.]+ s|Error"
done
