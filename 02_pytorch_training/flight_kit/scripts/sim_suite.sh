#!/usr/bin/env bash
# Rehearse the whole real-world protocol in the simulator and tabulate the results.
#   ideal : true state, no latency, nominal drone (training conditions)
#   real  : authors' sensing (finite-difference mocap velocity), 1 mm / 0.5 deg noise, 20 ms latency, and a drone
#           10 % lighter than the SysID model (a Crazyflie 2.0 with markers is ~29 g vs 32.1 g).
#           As on the real drone: a --hover-only flight first, its suggested --thrust-scale is used for the rest.
# CPU only; ~5 min.  Usage:  PY=~/miniconda3/envs/simpleflight/bin/python bash scripts/sim_suite.sh [outdir]
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${1:-logs/sim_suite}
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONWARNINGS=ignore
REAL="--sim-vel fd --sim-pos-noise 0.001 --sim-att-noise 0.009 --sim-latency 2 --sim-mass-scale 0.9"

echo "== hover / ideal";  $PY scripts/fly.py --backend sim --hover-only --log "$OUT/0_hover_ideal.npz" | grep -E "ABORT|RESULT"
echo "== hover / real";   $PY scripts/fly.py --backend sim --hover-only $REAL --log "$OUT/0_hover_real.npz" | grep -E "ABORT|RESULT"
S=$($PY scripts/analyze_flight.py "$OUT/0_hover_real.npz" --no-plot | grep -oP '(?<=--thrust-scale )[0-9.]+')
echo "calibrated thrust scale for the 'real' drone: $S"

for traj in fig8_slow fig8_normal fig8_fast poly zigzag pentagram_slow pentagram_fast; do
  echo "== $traj / ideal"; $PY scripts/fly.py --backend sim --traj $traj --log "$OUT/${traj}_ideal.npz" | grep -E "ABORT|RESULT"
  echo "== $traj / real";  $PY scripts/fly.py --backend sim --traj $traj $REAL --thrust-scale "$S" --log "$OUT/${traj}_real.npz" | grep -E "ABORT|RESULT"
done
$PY scripts/analyze_flight.py "$OUT"/*.npz --csv "$OUT/summary.csv" | grep -v "plot:"
