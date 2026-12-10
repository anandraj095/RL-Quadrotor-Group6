# Shared settings for the ablation scripts (sourced, not run).
export PYTHONNOUSERSITE=1
PY=$HOME/miniconda3/envs/simpleflight/bin/python
ROOT=$HOME/projects/sf_train
SCRIPTS=$ROOT/SimpleFlight/scripts
ABL=$ROOT/ablations
RES=$ABL/results
LOGS=$ROOT/logs
mkdir -p "$RES" "$LOGS"

# name | training overrides | eval overrides (only what changes the network's input/output shape)
RUNS=(
  "A1_nosmooth|task.reward_action_smoothness_weight_init=0 task.reward_smoothness_max=0|"
  "A2_offset_t2w130|+task.randomization.drone.train.t2w_scale=[1.3,1.3]|"
  "A3_dr_t2w30|+task.randomization.drone.train.t2w_scale=[0.7,1.3]|"
  "A4_time_actor|task.time_encoding=true|task.time_encoding=true"
  "A5_batch2048|task.env.num_envs=2048|"
)
EVAL_TRAJS="normal fast slow poly zigzag pentagram"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# Last "Save checkpoint to <path>" written in a training log.
# Paths in the log are relative to SimpleFlight/scripts (the training cwd): make them absolute.
last_ckpt() {
  local p; p=$(grep -a "Save checkpoint to" "$1" 2>/dev/null | tail -1 | sed 's/.*Save checkpoint to //')
  [ -z "$p" ] && return 0
  case "$p" in /*) echo "$p" ;; *) echo "$SCRIPTS/$p" ;; esac
}

# eval_one <name> <checkpoint> <eval overrides> <outdir>: all six trajectories, one gpurun job.
eval_one() {
  local name=$1 ckpt=$2 eovr=$3 out=$4
  mkdir -p "$out"
  gpurun bash -c "
    export PYTHONNOUSERSITE=1
    for tr in $EVAL_TRAJS; do
      cd '$out' && mkdir -p \$tr && cd \$tr
      '$PY' '$SCRIPTS/eval_torch.py' wandb.mode=disabled wandb.entity=null task.env.num_envs=16 \
        task.use_eval=1 task.eval_traj=\$tr model_dir='$ckpt' $eovr > eval.log 2>&1
      echo \"\$tr: \$(grep -a 'mean position error' eval.log | tail -1)\"
    done" > "$out/summary.txt" 2>&1
}
