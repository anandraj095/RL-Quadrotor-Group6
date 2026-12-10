#!/usr/bin/env bash
# Smoke test: each ablation's overrides for 2 tiny iterations (256 envs), then a 1-trajectory eval,
# all inside ONE gpurun job. Output: ablations/smoke/<name>/
set -u
source "$(dirname "$0")/common.sh"
SM=$ABL/smoke; mkdir -p "$SM"
gpurun bash -c '
set -u
source '"$ABL"'/common.sh
SM='"$SM"'
for entry in "${RUNS[@]}"; do
  IFS="|" read -r name tovr eovr <<< "$entry"
  mkdir -p $SM/$name
  ( cd $SCRIPTS && $PY train_torch.py wandb.mode=offline wandb.entity=null seed=0 save_interval=1 \
      wandb.run_name=smoke_$name $tovr task.env.num_envs=256 total_frames=32768 ) > $SM/$name/train.log 2>&1
  rc=$?; ck=$(last_ckpt $SM/$name/train.log)
  ( cd $SM/$name && $PY $SCRIPTS/eval_torch.py wandb.mode=disabled wandb.entity=null task.env.num_envs=16 \
      task.use_eval=1 task.eval_traj=normal model_dir=$ck $eovr ) > $SM/$name/eval.log 2>&1
  erc=$?
  echo "$name train_rc=$rc eval_rc=$erc ckpt=$ck $(grep -a "mean position error" $SM/$name/eval.log | tail -1)"
done' 2>&1 | tee "$SM/summary.txt"
