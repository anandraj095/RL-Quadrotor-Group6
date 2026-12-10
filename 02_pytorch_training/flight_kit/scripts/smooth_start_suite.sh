#!/usr/bin/env bash
# Our policy in the simulator: authors' hard start+stop (--track-ramp 0 --policy-blend 0) vs smooth start+stop (defaults),
# ideal and "real" conditions (same 'real' as sim_suite.sh, calibrated thrust). CPU only, ~8 min.
# Usage: PY=~/miniconda3/envs/simpleflight/bin/python bash scripts/smooth_start_suite.sh [outdir]
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${1:-logs/sim_smooth_start}
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore
REAL="--sim-vel fd --sim-pos-noise 0.001 --sim-att-noise 0.009 --sim-latency 2 --sim-mass-scale 0.9"
$PY scripts/fly.py --backend sim --hover-only $REAL --log "$OUT/0_hover_real.npz" -y | grep -E "ABORT|RESULT"
S=$($PY scripts/analyze_flight.py "$OUT/0_hover_real.npz" --no-plot | grep -oP '(?<=--thrust-scale )[0-9.]+')
echo "calibrated thrust scale: $S"
for traj in fig8_slow fig8_normal fig8_fast pentagram_slow poly zigzag; do
  for cond in ideal real; do
    X=""; [ $cond = real ] && X="$REAL --thrust-scale $S"
    $PY scripts/fly.py --backend sim --traj $traj $X --track-ramp 0 --policy-blend 0 --log "$OUT/${traj}_${cond}_hard.npz" -y | grep -E "ABORT" ; \
    $PY scripts/fly.py --backend sim --traj $traj $X --log "$OUT/${traj}_${cond}_smooth.npz" -y | grep -E "ABORT"
    echo "done $traj $cond"
  done
done
$PY scripts/transition_metrics.py "$OUT"/*_hard.npz "$OUT"/*_smooth.npz | tee "$OUT/summary.txt"
