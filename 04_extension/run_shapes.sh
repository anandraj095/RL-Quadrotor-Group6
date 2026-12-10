#!/bin/bash
cd $HOME/projects/sf_ext
K='+kf_scales=[0.78,0.82,0.86]'; T='+trajs=[zigzag,P0.5,P1.0,poly]'
EXTRA_OVERRIDES="+thrust_scale=1.271 $K $T" bash ./run_eval.sh shapes ours_x1.271:ours_final.pt
EXTRA_OVERRIDES="+thrust_scale=1.22 $K $T" bash ./run_eval.sh shapes deploy_x1.22:deploy.pt versionA_x1.22:versionA_final.pt
EXTRA_OVERRIDES="$K $T" bash ./run_eval.sh shapes versionA_x1.0:versionA_final.pt
EXTRA_OVERRIDES="+task.history_k=10 $K $T" bash ./run_eval.sh shapes versionB_K10_x1.0:versionB_K10_final.pt
