#!/usr/bin/env bash
# Ablation queue: trains each ablation through gpurun (broker picks the GPU), one after another,
# then evaluates its final checkpoint on all six trajectories. A failed run does not stop the queue.
# Usage: bash queue.sh            (all runs)
#        ONLY="A3_dr_t2w30 A5_batch2048" bash queue.sh   (subset)
set -u
source "$(dirname "$0")/common.sh"
FRAMES=${FRAMES:-1572864000}   # 3000 iterations x 8192 envs x 64 steps; same frames for A5
STATUS=$RES/queue_status.txt

for entry in "${RUNS[@]}"; do
  IFS='|' read -r name tovr eovr <<< "$entry"
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]]; then continue; fi
  if grep -q "^$name DONE" "$STATUS" 2>/dev/null; then echo "$(ts) skip $name (already DONE)"; continue; fi
  log=$LOGS/abl_$name.log
  echo "$(ts) $name START overrides: $tovr" | tee -a "$STATUS"
  ( cd "$SCRIPTS" && gpurun "$PY" train_torch.py wandb.mode=offline wandb.entity=null \
      total_frames=$FRAMES save_interval=100 seed=0 wandb.run_name=abl_$name $tovr ) > "$log" 2>&1
  rc=$?
  ckpt=$(last_ckpt "$log")
  echo "$(ts) $name TRAIN_EXIT=$rc last_checkpoint=$ckpt" | tee -a "$STATUS"
  if [ -n "$ckpt" ] && [ -f "$ckpt" ]; then
    mkdir -p "$RES/$name"; cp "$ckpt" "$RES/$name/final_or_last.pt"
    eval_one "$name" "$ckpt" "$eovr" "$RES/$name/eval"
    echo "$(ts) $name EVAL done -> $RES/$name/eval/summary.txt" | tee -a "$STATUS"
  fi
  [ $rc -eq 0 ] && echo "$name DONE $(ts)" >> "$STATUS" || echo "$name FAILED $(ts)" >> "$STATUS"
done
echo "$(ts) queue finished" | tee -a "$STATUS"
