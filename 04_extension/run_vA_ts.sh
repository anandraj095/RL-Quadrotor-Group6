#!/bin/bash
cd $HOME/projects/sf_ext
EXTRA_OVERRIDES="+thrust_scale=1.22" bash ./run_eval.sh thrust_scale versionA_x1.22:versionA_final.pt
EXTRA_OVERRIDES="+thrust_scale=1.22 +kf_scales=[0.76,0.78,0.8,0.82,0.84,0.86] +trajs=[fast]" bash ./run_eval.sh fast_sweep versionA_x1.22:versionA_final.pt
