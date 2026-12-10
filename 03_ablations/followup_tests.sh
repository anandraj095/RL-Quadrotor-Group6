#!/usr/bin/env bash
# Follow-up sim tests (one gpurun job). Output: ablations/results/followup/<test>/<policy>/<traj>/eval.log + summary.txt
#  T1 time-vector OOD: 3000-step episodes, time input normalised by the training length 1000 (eval_long.py)
#  T2 thrust robustness: thrust-to-weight scaled x0.8 and x1.2 at evaluation
set -u
source "$(dirname "$0")/common.sh"
OUT=$RES/followup; mkdir -p "$OUT"
MAINF=$SCRIPTS/outputs/track/12-06_17-44/wandb/offline-run-20261206_174442-mr5oe7f6/files
ck() { last_ckpt "$LOGS/abl_$1.log"; }
BASE3K=$MAINF/checkpoint_1573388288.pt
MAIN15K=$MAINF/checkpoint_final.pt
DEPLOY=$ROOT/SimpleFlight/models/deploy.pt
[ -f "$DEPLOY" ] || DEPLOY=$HOME/projects/sf_deploy_ours/models/deploy.pt

gpurun bash -s > "$OUT/gpurun.log" 2>&1 <<EOF
set -u
export PYTHONNOUSERSITE=1
run() { # test policy traj model extra-overrides python-script
  local d="$OUT/\$1/\$2/\$3"; mkdir -p "\$d"; cd "\$d"
  "$PY" "\$6" wandb.mode=disabled wandb.entity=null task.env.num_envs=16 task.use_eval=1 \
      task.eval_traj=\$3 model_dir="\$4" \$5 > eval.log 2>&1
  echo "\$1 \$2 \$3: \$(grep -a 'mean position error' eval.log | tail -1)" | tee -a "$OUT/summary.txt"
}
EV=$SCRIPTS/eval_torch.py
EL=$ABL/eval_long.py
# T1: long episodes
for tr in normal slow; do
  run T1_long3000 A4_time_actor \$tr "$(ck A4_time_actor)" "task.time_encoding=true task.env.max_episode_length=3000" \$EL
  run T1_long3000 base3k       \$tr "$BASE3K"             "task.env.max_episode_length=3000" \$EL
  run T1_long3000 main15k      \$tr "$MAIN15K"            "task.env.max_episode_length=3000" \$EL
done
# T2: thrust mismatch at evaluation
for s in 0.8 1.2; do
  for tr in normal fast poly; do
    run T2_t2w\$s A3_dr_t2w30 \$tr "$(ck A3_dr_t2w30)" "+task.randomization.drone.train.t2w_scale=[\$s,\$s]" \$EV
    run T2_t2w\$s base3k      \$tr "$BASE3K"           "+task.randomization.drone.train.t2w_scale=[\$s,\$s]" \$EV
    run T2_t2w\$s main15k     \$tr "$MAIN15K"          "+task.randomization.drone.train.t2w_scale=[\$s,\$s]" \$EV
    run T2_t2w\$s deploy      \$tr "$DEPLOY"           "+task.randomization.drone.train.t2w_scale=[\$s,\$s]" \$EV
    run T2_t2w\$s A1_nosmooth \$tr "$(ck A1_nosmooth)" "+task.randomization.drone.train.t2w_scale=[\$s,\$s]" \$EV
    run T2_t2w\$s A5_batch2048 \$tr "$(ck A5_batch2048)" "+task.randomization.drone.train.t2w_scale=[\$s,\$s]" \$EV
  done
done
echo DONE | tee -a "$OUT/summary.txt"
EOF
