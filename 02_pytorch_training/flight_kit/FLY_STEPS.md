# Flying OUR policy (`models/ours_actor.pt`, 15,000 iterations) on our Crazyflie 2.1 with Loco Positioning: exact steps

> Same procedure as `~/projects/sf_deploy` (authors' `deploy.pt`); only the folder name, the default policy and the
> start/stop of tracking and the radio state stream differ. See README.md section 0 for what changed and why.

Setup assumed: **Crazyflie 2.1, stock brushed motors, Loco Positioning deck, 8 anchors** at the coordinates in
`updated_lps_anchor_coordinates.txt`, a Crazyradio, and an Ubuntu laptop. No ROS, no motion capture.
Everything runs with `scripts/fly.py --backend cflib`.

What the script does on every run, automatically:
- reads the anchor file and builds the fence and trajectory centre from it:

  | | x (m) | y (m) | z (m) |
  |---|---|---|---|
  | Soft fence (leave it → lands) | 0.70 … 4.34 | −0.10 … 6.70 | ≤ 2.0 |
  | Hard fence (leave it → motors off) | 0.40 … 4.64 | −0.40 … 7.10 | ≤ 2.3 |
  | Trajectory centre | 2.52 | 3.30 | 1.00 |

- resets the drone's position estimator (with the heading you declare) and waits until it has converged;
- checks the battery (refuses to fly below 3.8 V);
- checks that the drone's rate-controller gains are the ones the policy was trained with (refuses otherwise);
- arms the drone, takes off with `hover.pt` where it stands, glides to the centre, prints `STARTED TRACKING`,
  tracks with OUR policy (speeds up smoothly over 2 s, slows to a stop over the last 2 s), and lands there;
- writes a log to `logs/` for `analyze_flight.py`.

**Emergency:** Ctrl-C **once** → lands from where it is. Ctrl-C **twice** → motors off immediately.
If the laptop or script dies, the firmware levels the drone after 0.5 s and stops the motors after 2 s.

---

## A. One-time: laptop (≈ 20 min)

1. **Crazyradio USB permissions** (Bitcraze's standard udev rules), then log out and back in:
   ```bash
   sudo groupadd plugdev; sudo usermod -a -G plugdev $USER
   cat <<'EOF' | sudo tee /etc/udev/rules.d/99-bitcraze.rules
   SUBSYSTEM=="usb", ATTRS{idVendor}=="1915", ATTRS{idProduct}=="7777", MODE="0664", GROUP="plugdev"
   SUBSYSTEM=="usb", ATTRS{idVendor}=="1915", ATTRS{idProduct}=="0101", MODE="0664", GROUP="plugdev"
   SUBSYSTEM=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="5740", MODE="0664", GROUP="plugdev"
   EOF
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
2. **Copy this folder** from the server (on campus network or VPN):
   ```bash
   scp -r rl-group6@192.168.3.215:~/projects/sf_deploy_ours ~/sf_deploy_ours
   ```
3. **Python environment** (CPU torch is enough):
   ```bash
   python3 -m venv ~/sf_venv && source ~/sf_venv/bin/activate
   pip install --upgrade pip
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install numpy matplotlib cflib cfclient
   cd ~/sf_deploy_ours && python tests/test_command_chain.py      # must print 4x "ok"
   ```
   From now on, every terminal starts with: `source ~/sf_venv/bin/activate && cd ~/sf_deploy_ours`

## B. One-time: drone and anchors (≈ 30 min)

1. **Hardware:** Loco Positioning deck mounted; 4 undamaged propellers in the correct orientation (cfclient
   shows a diagram); a charged battery.
2. **Firmware:** start `cfclient` → Connect → **Bootloader** → flash the latest official Crazyflie 2.1 release.
   On the first connection `fly.py` reads the rate-PID gains. If it says they differ from training, use the
   authors' firmware instead (on the server: `~/projects/sf_train/refs/crazyswarm_SimpleFlight/crazyflie-firmware`;
   copy it, then `sudo apt install gcc-arm-none-eabi && make cf2_defconfig && make -j8`, and flash `cf2.bin` with
   the cfclient bootloader).
3. **Radio address:** cfclient → Connect → **Configure 2.x**: set or read the channel and address, e.g.
   `radio://0/80/2M/E7E7E7E701`. Write it down; it is `CF_URI` below.
4. **Anchors:** power all 8. In cfclient's **Loco Positioning** tab, enter the 8 positions from
   `updated_lps_anchor_coordinates.txt` (anchor IDs 0–7) and write them to the anchors. Use mode **TWR** (one drone,
   up to 8 anchors: exactly our setup). TDoA3 is optional and needs anchors that support/are switched to it.
5. **Check positioning:** put the drone on the floor at a spot you measured with a tape, e.g. 2.52 m from the
   x = 0 anchor wall and 3.30 m along y. cfclient's position must agree within about 10 cm and be steady
   (a few cm of jitter). If it doesn't, fix the anchor setup first.
6. cfclient: run the **propeller test** and check that the battery voltage reads sensibly.
7. **Close cfclient.** Only one program can use the radio.

## C. Every session: in this order

Before each run:
- Battery charged.
- Anchors on.
- Area clear: the drone flies inside x 1.5–3.5, y 2.3–4.3, z ≤ 1.1 m, but may roam inside the soft fence.
- One person with a hand on the keyboard (Ctrl-C).
- **Place the drone on the floor anywhere inside the soft fence** (x 0.70–4.34, y −0.10–6.70), with at least
  ~0.5 m free around it, **front pointing along +x of the LPS frame** (from anchor 0 (0, 1) towards anchor 7
  (5.04, 1); the front is the arm marked M1 / the arrow on the PCB). The script resets the estimator on every run
  and assumes this heading. It takes off straight up to 1 m, glides at 0.4 m/s to the centre (2.52, 3.30, 1.0),
  settles for 2 s, then prints
  ```
  >>> REACHED start point [2.52, 3.3, 1.0] (error 0.04 m)
  >>> STARTED TRACKING fig8_slow for 35.0 s
  ```
  and starts the trajectory. The glide path from your spot to the centre must be clear.

```bash
source ~/sf_venv/bin/activate && cd ~/sf_deploy_ours
export CF_URI=radio://0/80/2M/E7E7E7E701        # your address from B.3
```

**C1. Check (motors never spin)**
```bash
python scripts/fly.py --backend cflib --check
```
Wait for `estimate converged`, `battery …`, and `rate-PID gains match training`. Then check the printout:
- `ground zeroing: drone on the floor reads z = +0.3…` is normal for LPS (bias near the floor); after it,
  on the floor: `pos` ≈ where you put it (tape-measure check), z ≈ 0, `up ≈ (0, 0, +1)`, `heading ≈ (+1, 0, 0)`, `age` < 50 ms;
- carry the drone towards +x: `pos.x` increases and `vel.x > 0`. Lift it: `z` increases;
- tilt the right side down: `up.y < 0`. Nose down: `up.x > 0`.

Stop with Ctrl-C. **If anything is off, do not fly** (see the troubleshooting table in README section 7).

**C2. First flight: hover and thrust calibration**
```bash
python scripts/fly.py --backend cflib --hover-only --duration 10       # type: fly
python scripts/analyze_flight.py logs/*_hover_cflib.npz                 # newest log
```
This climbs to 1 m above its start, hovers for 10 s and lands. Pass: stable, xy error below about 10 cm.
The analysis prints `--thrust-scale S`; for our CF 2.1 + Loco deck it should be about 0.9–1.05.
**Use that S in every following command** (same drone, same battery type). Optional: repeat C2 with
`--thrust-scale S` and check that the new suggestion is ≈ S.

**C3. First tracking: slow figure-eight, one lap**
```bash
python scripts/fly.py --backend cflib --traj fig8_slow --duration 15 --thrust-scale S
python scripts/analyze_flight.py logs/*_fig8_slow_cflib.npz
```

**C4. Benchmark** (paper Tab. III). Go to the next speed only if the previous one flew cleanly (no ABORT,
MED_xy small, no motor chatter). Re-place the drone (anywhere in the fence) facing +x before every run:
```bash
python scripts/fly.py --backend cflib --traj fig8_slow   --thrust-scale S     # 35 s ≈ 2 laps
python scripts/fly.py --backend cflib --traj fig8_normal --thrust-scale S     # ≈ 6 laps
python scripts/fly.py --backend cflib --traj fig8_fast   --thrust-scale S     # ≈ 10 laps, full battery
python scripts/fly.py --backend cflib --traj pentagram_slow --thrust-scale S
python scripts/fly.py --backend cflib --traj pentagram_fast --thrust-scale S
for s in 0 1 2 3 4; do python scripts/fly.py --backend cflib --traj poly   --seed $s --thrust-scale S; done
for s in 0 1 2 3 4; do python scripts/fly.py --backend cflib --traj zigzag --seed $s --thrust-scale S; done
```
(In the `for` loops each run still asks for `fly`. Re-place the drone in between.)

**C5. Results**
```bash
python scripts/analyze_flight.py logs/*_cflib.npz --csv logs/real_results.csv
```
This gives MED_xy (the paper's metric) per flight and a PNG per flight (path vs reference, error, actions).
For comparison:
- simulation, our policy, same commands with `--backend sim` ("real" sim conditions, `logs/sim_smooth_start`): fig8 slow / normal / fast ≈ 0.013 / 0.019 / 0.045 m (authors' deploy.pt in sf_deploy: 0.016 / 0.030 / 0.044 m);
- the paper's real CF 2.1 with OptiTrack: 0.016 / 0.028 / 0.051 m.

With LPS expect several cm more, and note in the report that the error is measured with the drone's own LPS
estimate, not with external ground truth.

---

### If something goes wrong
| Message / behaviour | Do this |
|---|---|
| `Kalman estimate did not converge` | Anchors off or wrong positions → cfclient Loco tab |
| `rate-PID gains differ from training` | Flash the authors' firmware (B.2), or reset the persistent params in cfclient |
| `battery … < 3.8 V` | Charge or swap the battery |
| `drone is LOCKED/CRASHED/TUMBLED` | Power-cycle the drone, put it flat, retry |
| `ground z estimate … more than 0.6 m off` | Drone not on the floor, or anchor z values wrong in cfclient |
| `outside hard fence` at start | Drone placed outside the fence, or the LPS estimate is wrong → C1 |
| `reference … leaves the fence` | Don't override `--origin` / `--fence` towards the walls |
| `ABORT stale state` / many `radio gap` lines | Radio link: move the laptop/radio closer (line of sight, radio on a USB extension cable, not behind the laptop), change the channel away from busy Wi-Fi (B.3). The state already uses the compact one-packet stream (`--state-log compressed`, default) |
| Climbs above / sinks below 1 m | Redo C2 (thrust scale); low battery |
| Flips or drifts immediately at take-off | Placed in the wrong heading → re-place facing +x; re-check C1 |
| Motors don't spin, no error | Close cfclient; check the propeller test; power-cycle |
