# Flying Version A on the Crazyflie (sf_deploy_ours kit, laptop)

Version A = deploy.pt fine-tuned with thrust-coefficient / motor-time-constant / mass randomisation.
Same 42-d observation, same output, same file format as `models/ours_actor.pt` -> no code change needed.

## 1. Copy the policy to the laptop
```bash
scp rl-group6@192.168.3.215:~/projects/sf_ext/export/versionA/versionA_actor.pt ~/sf_deploy_ours/models/
source ~/sf_venv/bin/activate && cd ~/sf_deploy_ours
export CF_URI=radio://0/80/2M/E7E7E7E701      # your address
```

## 2. Simulator check on the laptop (weak drone = --sim-mass-scale 1.22)
```bash
python scripts/fly.py --backend sim --traj fig8_slow --duration 20 --track-model models/versionA_actor.pt \
       --thrust-scale 1.22 --sim-mass-scale 1.22 -y
```
Server result of exactly this (kit simulator, 20 s): MED_xy 1.6 cm (slow), 3.1 cm (normal), result ok.

## 3. Real flights — same procedure as FLY_STEPS.md C1–C5, plus `--track-model`
```bash
python scripts/fly.py --backend cflib --check                                   # C1, motors off
python scripts/fly.py --backend cflib --traj fig8_slow   --duration 15 --track-model models/versionA_actor.pt --thrust-scale S
python scripts/fly.py --backend cflib --traj fig8_slow                 --track-model models/versionA_actor.pt --thrust-scale S
python scripts/fly.py --backend cflib --traj fig8_normal               --track-model models/versionA_actor.pt --thrust-scale S
python scripts/analyze_flight.py logs/*_cflib.npz --csv logs/real_results_versionA.csv
```
**S = your calibrated thrust scale from the hover flight (≈ 1.22–1.27 for our drone). Recommended.**
Reason: `--thrust-scale` also scales the authors' *hover* policy that does take-off, the glide to the start and
landing. That policy is NOT robust to a weak drone: with `--thrust-scale 1.0` in the kit simulator it reached the
trajectory start 0.62 m off (sagging), and Version A had to recover from that at the start of tracking.
Version A itself is fine with S: in sim at kf 0.82 it gives 2.0 / 4.6 cm (slow/normal) with x1.22, and it stays
2–7 cm for any true kf 0.75–1.0 (robust to a wrong S, unlike deploy.pt/ours, which drift 15–49 cm if S is off).

### "No-factor" experiment (`--thrust-scale 1.0`) — the extension's claim
Kit simulator, weak drone: tracking ok (MED_xy 3.2 / 4.7 cm slow/normal) but take-off sags and tracking starts
0.6 m from the reference. Only try it on the real drone after the S flights, slow figure-eight first, with a hand
on Ctrl-C. Clean version: give the hover policy its own scale (small fly.py change: use S for the hover actions
and 1.0 for the track actions) — ask if you want the patch.

## 4. Do NOT fly fig8_fast with Version A on this drone
In sim the fast figure-eight is at the thrust limit of our drone (true kf ≈ 0.79–0.82): Version A crashes in
100 % of runs at kf 0.80 (x1.0 and x1.22), deploy.pt/ours with x1.22 survive at 0.80 but crash at 0.78.
Use deploy.pt or ours with S for fig8_fast, or skip it. See results/THRUST_SCALE_NOTE.md.

## Emergency
Ctrl-C once = land, twice = motors off (same as the kit).
