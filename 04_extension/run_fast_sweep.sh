#!/bin/bash
cd $HOME/projects/sf_ext
K='+kf_scales=[0.76,0.78,0.8,0.82,0.84,0.86]'
EXTRA_OVERRIDES="+thrust_scale=1.22 $K +trajs=[fast]" bash ./run_eval.sh fast_sweep deploy_x1.22:deploy.pt ours_x1.22:ours_final.pt
EXTRA_OVERRIDES="+thrust_scale=1.271 $K +trajs=[fast]" bash ./run_eval.sh fast_sweep ours_x1.271:ours_final.pt
EXTRA_OVERRIDES="$K +trajs=[fast]" bash ./run_eval.sh fast_sweep versionA_x1.0:versionA_final.pt deploy_x1.0:deploy.pt
