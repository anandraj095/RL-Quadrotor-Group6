#!/bin/bash
# After Version C training: collect checkpoints, robustness grid, 6-path eval, export, kit-simulator flights.
# usage: post_versionC.sh C1|C2    (run when that training run has finished)
set -u
v=$1; E=$HOME/projects/sf_ext; PY=$HOME/miniconda3/envs/simpleflight/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
ck=$(grep -a "Save checkpoint to" $E/logs/train_version$v.log | tail -1 | sed 's/.*Save checkpoint to //')
case "$ck" in /*) ;; *) ck=$E/SimpleFlight/scripts/$ck ;; esac
case "$ck" in *checkpoint_final.pt) ;; *) echo "no final checkpoint for $v ($ck)"; exit 1 ;; esac
cp "$ck" $E/checkpoints/version${v}_final.pt; md5sum $E/checkpoints/version${v}_final.pt
# scale the policy is meant to fly with: C1 = calibrated (1.22), C2 = trained for weak drones (1.0)
S=1.22; [ $v = C2 ] && S=1.0
# 1) robustness grid at its deployment scale (+ scale 1.0 for C1 for comparison) - one gpurun job
gpurun bash -c "cd $E; EXTRA_OVERRIDES='+thrust_scale=$S' bash ./run_eval.sh versionC version${v}_x$S:version${v}_final.pt; \
  [ $v = C1 ] && bash ./run_eval.sh versionC version${v}_x1.0:version${v}_final.pt; \
  source $HOME/projects/sf_train/ablations/common.sh; eval_one version$v $E/checkpoints/version${v}_final.pt '' $E/results/versionC/eval6_$v"
# 2) export for the laptop kit + equivalence check
mkdir -p $E/export/version$v
CUDA_VISIBLE_DEVICES= $PY $HOME/projects/sf_deploy/scripts/export_policy.py $E/checkpoints/version${v}_final.pt $E/export/version$v/version${v}_actor.pt --kind track
(cd $E && CUDA_VISIBLE_DEVICES= PYTHONPATH=$E/SimpleFlight $PY SimpleFlight/scripts/export_check.py checkpoints/version${v}_final.pt export/version$v/version${v}_actor.pt)
cp $E/export/version$v/version${v}_actor.pt $HOME/projects/sf_deploy_ours/models/
# 3) kit simulator: heavy drone like ours (x1.22), noise + latency, 6 paths x 2 seeds -> heading drift + landing
O=$E/results/versionC/kit_sim_$v; mkdir -p $O; cd $HOME/projects/sf_deploy_ours
N="--sim-vel fd --sim-pos-noise 0.001 --sim-att-noise 0.009 --sim-latency 2 --sim-mass-scale 1.22 --thrust-scale $S"
for tr in fig8_slow fig8_normal fig8_fast pentagram_slow zigzag poly; do for s in 0 1; do
  (CUDA_VISIBLE_DEVICES= $PY scripts/fly.py --backend sim --traj $tr --track-model models/version${v}_actor.pt $N --seed $s --log $O/${tr}_$s.npz -y > /dev/null 2>&1) &
done; done; wait
CUDA_VISIBLE_DEVICES= $PY $HOME/projects/report_work/yaw_handover.py $O/*.npz 2>&1 | grep -v Warn
CUDA_VISIBLE_DEVICES= $PY $HOME/projects/report_work/flight_table.py $O/*.npz 2>&1 | grep -v Warn
echo "POST $v DONE"
