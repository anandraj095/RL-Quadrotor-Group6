#!/bin/bash
cd $HOME/projects/sf_ext
K='+kf_scales=[0.76,0.78,0.8,0.82,0.84,0.86]'
H='+task.history_k=10'
# 1) Version B on the fast figure-8 (x1.0 and x1.22) + K=1 ablation
EXTRA_OVERRIDES="$H $K +trajs=[fast]" bash ./run_eval.sh fast_fix versionB_K10_x1.0:versionB_K10_final.pt
EXTRA_OVERRIDES="$H +thrust_scale=1.22 $K +trajs=[fast]" bash ./run_eval.sh fast_fix versionB_K10_x1.22:versionB_K10_final.pt
EXTRA_OVERRIDES="+task.history_k=1 $K +trajs=[fast]" bash ./run_eval.sh fast_fix versionB_K1_x1.0:versionB_K1_final.pt
# 2) thrust cap 1.0 instead of 0.9
EXTRA_OVERRIDES="+thrust_scale=1.22 +max_ratio=1.0 $K +trajs=[fast]" bash ./run_eval.sh fast_fix deploy_x1.22_cap1:deploy.pt ours_x1.22_cap1:ours_final.pt
EXTRA_OVERRIDES="+max_ratio=1.0 $K +trajs=[fast]" bash ./run_eval.sh fast_fix versionA_x1.0_cap1:versionA_final.pt
EXTRA_OVERRIDES="$H +max_ratio=1.0 $K +trajs=[fast]" bash ./run_eval.sh fast_fix versionB_K10_x1.0_cap1:versionB_K10_final.pt
# 3) slower "fast" figure-8: period 4.0 s and 4.5 s (fast = 3.5 s, normal = 5.5 s)
EXTRA_OVERRIDES="+thrust_scale=1.22 $K +trajs=[T4.0,T4.5]" bash ./run_eval.sh fast_fix deploy_x1.22_slower:deploy.pt ours_x1.22_slower:ours_final.pt
EXTRA_OVERRIDES="$K +trajs=[T4.0,T4.5]" bash ./run_eval.sh fast_fix versionA_x1.0_slower:versionA_final.pt
EXTRA_OVERRIDES="$H $K +trajs=[T4.0,T4.5]" bash ./run_eval.sh fast_fix versionB_K10_x1.0_slower:versionB_K10_final.pt
