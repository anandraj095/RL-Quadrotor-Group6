#!/bin/bash
cd $HOME/projects/sf_ext
bash ./run_eval.sh final versionA_cont:versionA_cont_final.pt
EXTRA_OVERRIDES="+task.history_k=10" bash ./run_eval.sh final versionB_K10:versionB_K10_final.pt
EXTRA_OVERRIDES="+task.history_k=1" bash ./run_eval.sh final versionB_K1:versionB_K1_final.pt
