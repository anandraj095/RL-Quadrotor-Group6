# sf_deploy_ours: fly OUR trained SimpleFlight policy (15,000 iterations) on a real Crazyflie

> **Our setup: Crazyflie 2.1 (brushed) + Loco Positioning (8 anchors, `updated_lps_anchor_coordinates.txt`).
> The exact procedure is in [`FLY_STEPS.md`](FLY_STEPS.md).** This folder is a copy of `~/projects/sf_deploy`
> (which flies the authors' `deploy.pt`) with the changes in section 0 below. Sections 1-8 are the original
> reference and apply unchanged, except that the default tracking policy is now ours.

## 0. What is different from sf_deploy

**Policy.** `models/ours_final.pt` = `checkpoint_final.pt` of our main run (15,000 iterations x 524,288 frames,
seed 0, official configs, PyTorch simulator; run dir `sf_train/SimpleFlight/scripts/outputs/track/12-06_17-44/`,
md5 `910e5869…`). Exported to `models/ours_actor.pt` (plain torch); `scripts/fly.py` uses it by default.
The take-off/landing policy is still the authors' `hover.pt` (we did not train a hover policy).
To fly the authors' policy from this folder: `--track-model models/deploy_actor.pt`.

Verified on the server (`verify_against_authors.py --ckpt models/ours_final.pt --actor models/ours_actor.pt`):
exported actor == checkpoint (max difference 0.0); observation and reference builders == training env;
closed loop in the training simulator, 1000 steps, mean error:

| figure-eight | slow | normal | fast |
|---|---|---|---|
| ours (15k iterations) | 0.022 m | 0.029 m | 0.078 m |
| authors' deploy.pt (same check) | 0.019 m | 0.042 m | 0.064 m |

**Fix 1 - abrupt start of tracking (and stop).** In sf_deploy (as in the authors' scripts) tracking switches
from `hover.pt` to the tracking policy in one tick, and the reference starts at full speed from a standstill.
New defaults (`sfdeploy/flight.py`):
* `--track-ramp 2.0`: the reference clock speeds up from 0 to full speed over 2 s (smoothstep), and slows down
  to 0 over the last 2 s, so tracking starts and ends at rest. The 10 look-ahead points use the same rate,
  i.e. the policy sees the trajectory as if flown slower (it never sees a jump).
* `--policy-blend 0.5`: over the first 0.5 s the command is a cross-fade (1-w)*hover + w*track, w 0 -> 1.
* `--track-ramp 0 --policy-blend 0` gives the authors' behaviour (use it for paper-comparable MED numbers;
  with the ramps, the first and last 2 s follow a slowed reference).

Simulator, our policy, `scripts/smooth_start_suite.sh` -> `logs/sim_smooth_start/summary.txt`
("real" = noisy finite-difference velocity, 20 ms latency, 10 % lighter drone, calibrated thrust):

| trajectory (real sim) | max error first 2 s: hard -> smooth | max roll/pitch rate cmd first 2 s (deg/s) | MED_xy hard / smooth | flight |
|---|---|---|---|---|
| fig8_slow | 0.117 -> 0.070 m | 141 -> 104 | 0.013 / 0.013 | ok / ok |
| fig8_normal | 0.350 -> 0.106 m | 163 -> 112 | 0.020 / 0.019 | ok / ok |
| fig8_fast | 0.577 -> 0.160 m | 173 -> 158 | 0.045 / 0.045 | ok / ok |
| pentagram_slow | 0.158 -> 0.085 m | 153 -> 108 | 0.017 / 0.018 | ok / ok |
| poly | 0.155 -> 0.070 m | 145 -> 104 | 0.015 / 0.013 | ok / ok |
| zigzag | 0.101 -> 0.070 m | 131 -> 102 | 0.032 / 0.034 | ok / ok |

In ideal sim conditions the first-tick thrust jump drops from up to 10,320 to <= 281 PWM (fig8_normal: 7,956 -> 82).
**fig8_fast with the hard stop** (ideal sim) aborted during LANDING: the drone left the track at ~1.8 m/s, the
hover policy braked low and crossed the hard fence near the floor. With the slow-down it lands normally in all runs.
Cost of the slow-down: a larger error in the last 2 s on fast references (max ~0.10-0.15 m at the very end).

**Fix 2 - "stale state" (radio).** sf_deploy streamed the state as two float log blocks per 10 ms
(posvel 24 B + quaternion 16 B; together they do not fit one 26-byte log packet), and a state counted as fresh
only when BOTH had arrived. The cflib backend now streams the firmware's compressed state, `stateEstimateZ`
(x/y/z mm, vx/vy/vz mm/s as int16, quaternion as a 32-bit compressed value: one 16-byte packet per 10 ms):
half the radio log traffic, and position/velocity/attitude always come from the same sample.
* decoder = a port of the firmware's `quatdecompress` (`src/modules/interface/quatcompress.h`); round trip over
  20,000 random attitudes: worst rotation-matrix error 3e-3 (~0.2 deg), `tests/test_ours.py`;
* `stateEstimateZ` exists in the authors' firmware and in stock Bitcraze firmware;
* end to end through the fake firmware (`tests/fake_cflib`, which now also sends `stateEstimateZ` and can drop
  packets: `FAKE_CF_DROP=0.3`): flights complete, same MED as the float stream;
* `--state-log float` restores the old stream.
What this cannot prove without the drone: whether your stale-state aborts came from radio bandwidth (helped by
this) or from range/interference/USB (helped only by the radio placement and channel, FLY_STEPS "If something goes
wrong"). The existing radio-gap hold (gap > 0.1 s: hold attitude and thrust) and the 0.5 s hard timeout are unchanged.

**Other files.** `scripts/transition_metrics.py` (start-of-tracking metrics from logs), `scripts/smooth_start_suite.sh`,
`tests/test_ours.py`. Everything else is identical to sf_deploy as of 2026-12-07 18:37.

---------------------------------------------------------------------------------------------------------------

### 0.x Landing keeps the current heading (added 2026-12-08)
Real flights of our policy crashed after pentagram slow (x2) and zigzag, always 0.3-0.6 s **after** tracking ended.
Cause: our policy's heading drifts ~-7 deg/s (training starts at random headings and the reward ignores heading), so it
hands over to `hover.pt` at +-130..180 deg; `hover.pt` always turns back to heading 0 and spun the drone at ~145 deg/s
while braking and descending -> tilt 63-73 deg. Authors' policy / Version A hand over at +20..60 deg: 15/15 landings ok.
Fix (`sfdeploy/obs.py rotate_world_yaw`, `flight.py _land`): during landing the hover policy sees the world turned by the
current heading, so it holds that heading (exact: hover actions identical to 1e-7), and the yaw-rate command is clipped
to 30 deg/s. Sim (heavy drone, noise, latency): landing tilt after our policy 22-32 deg -> 2-6 deg (= authors' policy).
Flags: `--land-hold-yaw on|off` (default on; off = authors), `--land-max-yaw-rate 30` (0 = no clip).

## Original sf_deploy README (reference)

This kit flies the authors' **unchanged** tracking policy (`SimpleFlight/models/deploy.pt`, md5 `b682e23c…`) on a
Crazyflie. It flies the paper's benchmark trajectories (figure-eight slow/normal/fast, polynomial, pentagram
slow/fast, zigzag), logs every flight, and computes the paper's metric (MED, Tab. III).

It follows the authors' deployment code (`refs/crazyswarm_SimpleFlight`: `rl_track.py`, `rl_arbitrary_track.py`,
`fake/*`) step for step. It uses the same policies, the same 42-dim observation, 100 Hz, deterministic
`tanh(mean)` actions, the same CTBR→firmware command chain, `hover.pt` for take-off and landing, and the same
trajectories. On top of that it adds:

* a **torch-only runtime**: the flight laptop needs no tensordict, torchrl, omni_drones or Isaac;
* **three interchangeable backends** behind one flight script:
  `sim` (our PyTorch simulator, for rehearsal), `crazyswarm` (the authors' ROS 2 stack), `cflib` (no ROS);
* **safety**: geofence, tilt, speed, tracking-error and stale-state checks, plus Ctrl-C handling;
* **thrust calibration** for drones lighter or heavier than the SysID model (our Crazyflie 2.1 + Loco deck);
* **logging and analysis** with paper-comparable metrics and plots.

---------------------------------------------------------------------------------------------------------------

## 0. Quick start

```bash
# --- on the GPU server (done already; repeat for your own checkpoints) ---
conda activate simpleflight && cd ~/projects/sf_deploy
CUDA_VISIBLE_DEVICES= python scripts/verify_against_authors.py --traj normal --steps 1000   # -> PASS, 0.0419 m
CUDA_VISIBLE_DEVICES= python tests/test_command_chain.py                                     # sign conventions
PY=$(which python) bash scripts/sim_suite.sh                                                  # rehearsal, ~5 min

# --- copy to the flight laptop ---
scp -r rl-group6@192.168.3.215:~/projects/sf_deploy_ours ~/sf_deploy_ours   # models/*_actor.pt are included

# --- on the flight laptop (no ROS: cflib backend) ---
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-laptop.txt
export CF_URI=radio://0/80/2M/E7E7E7E701
python scripts/fly.py --backend cflib --check                       # motors stay off; verify axes
python scripts/fly.py --backend cflib --hover-only                  # first flight + thrust calibration
python scripts/analyze_flight.py logs/<that log>.npz                # prints --thrust-scale S
python scripts/fly.py --backend cflib --traj fig8_slow --duration 15 --thrust-scale S
```

---------------------------------------------------------------------------------------------------------------

## 1. What is in this folder

```
sf_deploy_ours/
├── README.md                    this guide
├── requirements-laptop.txt      torch (CPU), numpy, matplotlib, cflib
├── models/
│   ├── deploy.pt, hover.pt      the authors' checkpoints (deploy.pt == SimpleFlight/models/deploy.pt)
│   └── deploy_actor.pt, hover_actor.pt   same weights exported to plain torch (what the laptop loads)
├── sfdeploy/                    runtime package (torch + numpy only)
│   ├── policy.py                actor MLP: LayerNorm -> 3x[Linear256, ELU, LayerNorm] -> mean; action = tanh(mean)
│   ├── obs.py                   42-dim track obs / 23-dim hover obs (exact replicas)
│   ├── trajectories.py          benchmark references (+ traj_utils/: authors' generators, unchanged)
│   ├── arena.py                 LPS anchor file -> geofence + trajectory origin
│   ├── flight.py                TAKEOFF -> GOTO -> TRACK -> LAND state machine, safety supervisor, logging
│   └── backends/
│       ├── base.py              policy action -> CTBR (rates *180 deg/s, thrust (a+1)/2*2^16, max 0.9)
│       ├── sim.py               PyTorch Crazyflie + the authors' firmware-PID replica, floor, noise/latency
│       ├── crazyswarm.py        authors' path: ROS 2 /tf + cmdVel -> crazyswarm2 cflib server
│       └── cflib_backend.py     no ROS: onboard Kalman state over radio, send_setpoint, optional mocap feed
├── scripts/
│   ├── export_policy.py         deploy.pt / checkpoint_*.pt -> *_actor.pt   (server, needs tensordict)
│   ├── verify_against_authors.py  standalone pieces == authors' code, in closed loop (server)
│   ├── fly.py                   THE flight script (all backends)
│   ├── analyze_flight.py        metrics (MED_xy, 3-D error, timing) + plots + CSV + thrust calibration
│   └── sim_suite.sh             rehearse the whole protocol in simulation
├── tests/test_command_chain.py  action -> firmware rate setpoint, hop by hop, for both hardware backends
├── ros_config/                  crazyflies.yaml / motion_capture.yaml templates for the authors' ROS stack
└── logs/                        flight logs (.npz) and plots; logs/sim_suite = the rehearsal results
```

---------------------------------------------------------------------------------------------------------------

## 2. What has been verified (on the server, no hardware)

| Check | Result |
|---|---|
| Exported actor vs authors' `MAPPOPolicy(deploy.pt)` on 1000 env observations | max difference **0.0** |
| `sfdeploy.obs.track_obs` vs the training env's observation | max difference 5e-7 (float32 rounding) |
| `sfdeploy.trajectories` vs the env's target positions | max difference **0.0** |
| Closed loop, standalone actor in the sim, figure-eight normal/slow/fast | **0.0419** / 0.0190 / 0.0636 m (identical to `README_H100.md`) |
| Sign chain policy → crazyflie_py → cflib server → cflib → firmware RPYT → rate PID, both backends | matches the simulator; the test catches a flipped pitch |
| Our crazyswarm `send()` vs the authors' `Swarm.act()` | identical `cmdVel` arguments |
| Every cflib call against the cflib 0.1.34 source | signatures exist |
| Full protocol in the simulator (take-off from the floor → track → land), 7 trajectories × 2 conditions | 16/16 complete, see below |

Rehearsal (`scripts/sim_suite.sh`, `logs/sim_suite/summary.csv`). **MED_xy in metres** (the paper's metric, over
the whole tracking phase). Conditions:

* "real": the authors' sensing (finite-difference mocap velocity), 1 mm / 0.5° noise, 20 ms latency, and a drone
  **10 % lighter** than the model, flown after hover calibration (`--thrust-scale 0.908`).
* "uncalibrated": the same light drone without calibration (figure-eight fast; separate run).

| Trajectory | sim ideal | sim "real" | paper, real CF 2.1 @100 Hz (Tab. III) |
|---|---|---|---|
| fig8 slow (T = 15 s) | 0.015 | 0.016 | 0.016 |
| fig8 normal (5.5 s) | 0.029 | 0.030 | 0.028 |
| fig8 fast (3.5 s)   | 0.040 | 0.044 | 0.051 |
| poly (seed 0)       | 0.018 | 0.017 | 0.032 |
| pentagram slow (0.5 m/s) | 0.022 | 0.021 | 0.024 |
| pentagram fast (1.0 m/s) | 0.034 | 0.032 | 0.045 |
| zigzag (seed 0)     | 0.035 | 0.034 | 0.052 |
| *fig8 fast, uncalibrated light drone* | | *0.13 (mostly z); with sensing noise: **aborted** at 3 m/s* | *Tab. II: +30 % mass → crash* |

Not verifiable here: anything that needs the radio, ROS or a real drone. The two hardware backends are written
against the source code of crazyflie_py, the crazyswarm2 cflib server, cflib and the firmware, and their command
mapping is unit-tested. Their first real run is step 6.1 below (`--check`, motors off).

---------------------------------------------------------------------------------------------------------------

## 3. How the authors' deployment works (and what this kit keeps)

```
 OptiTrack 100 Hz ──VRPN──> motion_capture_tracking ──/tf──┐
                                                           v
 laptop: obs = [target(t+0.05k) - p  (k=0..9),  v (finite diff of mocap),  R (3 columns)]   (42)
         a = tanh(actor(obs))                   (deploy.pt, deterministic, 100 Hz)
         cmdVel(180*a0, -180*a1, -180*a2, clamp((a3+1)/2, 0, 0.9) * 65536)
           └─> /cf1/cmd_vel_legacy ─> crazyflie_server (backend:=cflib) ─> radio ─> firmware
 firmware: RPYT commander in RATE mode (flightmode.stabMode* = 0) ─> PID rate loop (stock gains) ─> motors
```

The training simulator contains a replica of exactly that firmware rate PID (gains 250/500/2.5 roll/pitch,
120/16.7 yaw, `lee_position_controller.py::PIDRateController`). So the policy outputs body-rate and thrust
setpoints that the **stock PID controller** must track. Hence `stabilizer.controller = 1` (PID) is required;
Mellinger and INDI will not work.

**Sign conventions** (`tests/test_command_chain.py`): crazyflie_py puts pitch in `linear.x`. The cflib server
negates it, cflib negates it again when packing, and the firmware negates yaw ("legacy rate input is inverted")
and measures pitch as `-gyro.y`. Net effect: the gyro tracks exactly the FLU body rates the simulator's PID
tracked. **Use the server's `backend:=cflib`** as the authors do. The C++ backend's `sendSetpoint` does not apply
cflib's pitch negation, so pitch would be reversed.

Things in the authors' scripts that this kit fixes or replaces:

| Authors' script | Here | Why |
|---|---|---|
| `torch.load("model/Hover.pt")` but the file is `hover.pt` | `models/hover_actor.pt` | Case-sensitive file system: their script crashes on Linux |
| Needs the `deployment` branch of SimpleFlight (omni_drones, tensordict, torchrl) on the laptop | Exported plain-torch actors | Easier install on the ROS laptop; equivalence verified |
| Trajectory type and speed hard-coded in `fake/track.py` / `fake/datt.py` (`self.task`, `eval_traj`) | `--traj`, `--seed`, `--duration` | One script for all experiments |
| Take-off: hover target jumps to (0, 0, 1) | Ramped targets (0.4 m/s), then glide to the trajectory start | Smaller initial errors; same policy |
| Landing: 0.2 m steps every second, motors cut at 0.2 m | Hold, then descend at 0.3 m/s, cut at ~0.15 m | Gentler |
| No safety checks | Geofence, tilt, speed, tracking error, stale state, Ctrl-C | Lab safety |
| `motion_capture.yaml` in the repo: `libRigidBodyTracker` + single marker | `motionCapture` mode with a 6-DoF rigid body (as in their README) | A single marker gives no attitude; the policy needs R |

---------------------------------------------------------------------------------------------------------------

## 4. Prerequisites (lab checklist)

**Drone: Crazyflie 2.1, stock brushed motors.** This is the platform the paper's SysID and real flights used.
Things that matter:
* **Mass and thrust.** The policy was trained for 32.1 g (CF 2.1 incl. battery and markers). Ours carries a Loco deck instead of markers;
  old motors and props also lose thrust. The policy has no integral term, so a mismatch shows up as a height
  offset, and in the fast figure-eight as a crash or abort (paper Tab. II; our sim, section 2).
  → **Always calibrate with a `--hover-only` flight first** (step 6.2). Optionally weigh the drone and pass `--mass`.
* Fresh, undamaged, balanced propellers; motors that spin freely. Fully charged batteries (≥ 4.1 V at the start).
  Same battery type for all runs.
* Firmware with battery thrust compensation (default `CONFIG_ENABLE_THRUST_BAT_COMPENSATED=y`), see 5.2.

**Radio:** Crazyradio PA or 2.0 with current Bitcraze firmware; Linux udev rules
(https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/installation/usb_permissions/).

**Positioning (needed: position, velocity, attitude at 100 Hz). Open question for the professor:**
* **Motion capture** (Vicon / OptiTrack / Qualisys / VRPN): what the authors used (OptiTrack, 100 Hz). Best option.
  Define a **rigid body** of ≥ 3 markers named exactly like the robot (`cf1`), with its **x axis pointing to the
  drone's front** and z up, in a world frame with **z up**. Wired Ethernet from the mocap PC to the laptop.
* **Lighthouse deck** (2 base stations) or **Loco Positioning deck**: works with `--backend cflib`. Expect worse
  results than mocap, especially at high speed.
* **Flow deck v2**: works with `--backend cflib`, but position drifts and the origin is the take-off spot.
  Use only for hover and slow figure-eight; MED values are not comparable to the paper.

**Space:** with the LPS anchor file present, the fence and origin come from it (section 5.3a). The rest of this
paragraph describes the `--arena none` defaults. The figure-eight spans x ∈ [−1, 1], y ∈ [−0.5, 0.5] at z = 1 m around the origin. Poly, zigzag
and pentagram stay within about ±1 m. The default soft fence is x ∈ [−1.8, 1.8], y ∈ [−1.3, 1.3],
z ∈ [−0.1, 2.0] m, plus a 0.3 m hard margin. You therefore need a free volume of about **4 m × 3 m × 2.3 m**,
plus a net or soft floor. If the room is smaller, use `--origin` to move the centre and `--fence` to shrink the
box; the script refuses to fly a reference that leaves the fence.

---------------------------------------------------------------------------------------------------------------

## 5. Laptop setup

### 5.1 Python (both backends)
```bash
scp -r rl-group6@192.168.3.215:~/projects/sf_deploy_ours ~/sf_deploy_ours && cd ~/sf_deploy_ours
python3 -m venv --system-site-packages ~/sf_venv && source ~/sf_venv/bin/activate   # system-site: sees rclpy
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-laptop.txt
pip install motioncapture          # only for: --backend cflib with motion capture
python tests/test_command_chain.py # 4x ok
```

### 5.2 Firmware (once per drone)
Pick one of these:
* **(a) The authors' firmware** (closest to the paper). It is in `~/projects/sf_train/refs/crazyswarm_SimpleFlight/crazyflie-firmware`,
  with all submodules present; it auto-arms on CF2. Build it on the laptop:
  ```bash
  sudo apt install gcc-arm-none-eabi make
  cd crazyflie-firmware && make cf2_defconfig && make -j8
  # put the drone in bootloader mode (hold the power button 3 s until the blue LEDs blink), then:
  CLOAD_CMDS="-w radio://0/80/2M/E7E7E7E701" make cload     # = cfloader -w <uri> flash cf2.bin stm32-fw
  ```
* **(b) A stock Bitcraze release**, flashed with cfclient ("Bootloader" dialog → latest release, Crazyflie 2.0/2.1).
  The legacy RPYT rate mode, `flightmode.stabMode*` and battery compensation exist there too. Record the
  version you used.

Then in cfclient: set the radio address/channel (Connect → Configure 2.x), run the **propeller test**, and check
battery and sensors. Write the URI in `ros_config/crazyflies.yaml` and/or `CF_URI`.

### 5.3 Option A: no ROS (`--backend cflib`), recommended to start
Nothing else to install. The script talks to the drone directly. It sets the estimator to Kalman, the controller
to PID and rate mode, and streams the state estimate at 100 Hz. With mocap, it also forwards the rigid-body pose
to the drone:
```bash
python scripts/fly.py --backend cflib --uri $CF_URI --mocap-type vicon --mocap-host 192.168.1.10 --mocap-body cf1 ...
```
(Lighthouse, LPS or Flow deck: omit the `--mocap-*` flags.)

### 5.3a If the lab uses the 8-anchor Loco Positioning system (`updated_lps_anchor_coordinates.txt`)
Someone put `updated_lps_anchor_coordinates.txt` in this folder. It lists 8 UWB anchors spanning
x 0…5.04 m, y −0.8…7.4 m, z 0.3…2.64 m, so the room is about 5 m × 8.2 m. If that is your positioning system:
* Mount the **Loco Positioning deck** on the CF 2.1 and write those anchor positions into the anchors with
  cfclient's LPS tab (or `lps-tools`). Use TWR (works with our 8 anchors and one drone; TDoA3 only if the anchors are set up for it).
  Check in cfclient that the estimated position is stable (cm-level jitter) when the drone sits still.
* Use **`--backend cflib`** without `--mocap-*`. The position comes from the onboard Kalman filter.
* **The geofence and trajectory origin come from the anchor file automatically.** `fly.py` reads
  `updated_lps_anchor_coordinates.txt` by default (`--arena <file>` for another one, `--arena none` to disable):
  * anchor box x 0…5.04, y −0.8…7.4, z 0.3…2.64 m;
  * **soft fence** = anchor box minus 0.7 m (`--wall-margin`): **x 0.70…4.34, y −0.10…6.70, z −0.10…2.00 m**
    (crossing it → land from where it is);
  * **hard fence** = soft fence + 0.3 m, so 0.4 m inside the anchor walls (crossing it → motors off);
  * **trajectory origin** = room centre at 1 m height, **(2.52, 3.30, 1.00)**. Every benchmark trajectory fits
    (figure-eight: x 1.52…3.52, y 2.80…3.80).
  * The script refuses to fly if a reference leaves the fence, if a `--fence` override would put the hard fence
    outside the anchor box, or if the drone is not inside the fence at take-off.
  ```bash
  python scripts/fly.py --backend cflib --check            # prints the arena line; verify pos ≈ (2.5, 3.3, 0)
  python scripts/fly.py --backend cflib --hover-only
  python scripts/fly.py --backend cflib --traj fig8_slow --duration 15 --thrust-scale S
  ```
  Place the drone on the floor near (2.5, 3.3) before each flight; it climbs above its start point and glides to
  the trajectory start. If you update the anchor coordinates, update the file: the fence follows.
* **Yaw:** LPS measures position only, so the Kalman filter starts at yaw 0 after a reset. **Place the drone
  facing +x of the anchor frame** (towards the x = 5.04 m anchors) before each flight; the script resets the
  estimator at connect. In `--check`, `heading` must read ≈ (1, 0, 0).
* Expect larger errors than the paper. In sim with white position noise, MED_xy on fig8 slow / normal is
  0.020 / 0.033 m at 1 cm noise and 0.041 / 0.049 m at 3 cm noise (`logs/sim_lps`). Also, with LPS the MED is
  computed from the drone's own estimate, not from an external ground truth as in the paper (OptiTrack).
  Say so when comparing.

### 5.4 Option B: the authors' ROS 2 stack (`--backend crazyswarm`)
This reproduces the paper's setup most closely: raw mocap pose → finite-difference velocity on the laptop.
1. Ubuntu 20.04 + **ROS 2 Galactic** (the authors' choice) or Ubuntu 22.04 + Humble (not tested by the authors).
2. Crazyswarm2 installation (https://imrclab.github.io/crazyswarm2/installation.html), but **clone the
   authors' fork** in step 3. A copy is in `~/projects/sf_train/refs/crazyswarm_SimpleFlight`; copy that folder to
   `~/ros2_ws/src/`. Also clone `motion_capture_tracking` (branch `ros2`, see its `rosinstall`). Then:
   ```bash
   sudo apt install libboost-program-options-dev libusb-1.0-0-dev   # from the fork's docs2/installation.rst
   pip install rowan cflib transforms3d                               # cflib server dependencies
   cp ~/sf_deploy_ours/ros_config/crazyflies.yaml     ~/ros2_ws/src/crazyswarm_SimpleFlight/crazyflie/config/
   cp ~/sf_deploy_ours/ros_config/motion_capture.yaml ~/ros2_ws/src/crazyswarm_SimpleFlight/crazyflie/config/
   # edit: uri (crazyflies.yaml), mocap type + hostname (motion_capture.yaml)
   cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
   ```
3. Terminal 1: `ros2 launch crazyflie launch.py backend:=cflib` (**cflib**, not cpp; see section 3).
   Check: `ros2 topic hz /tf` shows ~100 Hz and `ros2 run tf2_ros tf2_echo world cf1` follows the drone.
4. Terminal 2: `source ~/ros2_ws/install/setup.bash && source ~/sf_venv/bin/activate && cd ~/sf_deploy_ours`,
   then `python scripts/fly.py --backend crazyswarm ...`

---------------------------------------------------------------------------------------------------------------

## 6. Flight protocol (do these in order; same commands with `--backend crazyswarm`)

Rules for every flight: a second person watches the drone with a hand on the laptop. **Ctrl-C once = land from
where it is, Ctrl-C twice = motors off.** The script asks you to type `fly` before each flight. It refuses to
take off if the drone is not on the ground (z > 0.3 m) or outside the fence. If the laptop script dies, the
firmware levels the drone after 0.5 s without setpoints and cuts the motors after 2 s.

**6.1 Bench check: props off or drone held, motors never commanded**
```bash
python scripts/fly.py --backend cflib --check          # streams state + what the policy WOULD send
```
* Drone on the floor at the origin: `pos ≈ (0, 0, 0)`, `up ≈ (0, 0, +1)`, `age` < 20 ms.
* Front of the drone pointing along +x: `heading ≈ (+1, 0, 0)`. Rotate it 90° to the left (yaw +): `heading ≈ (0, +1, 0)`.
* Carry it along +x: `pos.x` increases and `vel.x > 0`. Lift it: `z` increases.
* Tilt it right (right side down): `up.y < 0`. Nose down: `up.x > 0`.
If any of these is wrong, the mocap rigid-body axes or the world frame are wrong. **Fix that before flying**:
the policy would flip immediately.

**6.2 Hover and thrust calibration (first real flight)**
```bash
python scripts/fly.py --backend cflib --hover-only --duration 10
python scripts/analyze_flight.py logs/<date>_hover_cflib.npz
#  -> hover calibration: hover_pwm=..., suggested_thrust_scale=S
#  -> fly the next experiments with  --thrust-scale S
```
This flies take-off with `hover.pt` → hold at 1 m for 10 s → land. Pass: stable hover, xy error < 5 cm.
For a CF 2.1 with a Loco deck, S should be close to 1 (roughly 0.9–1.05). If S > 1.05, the drone is too heavy or the props/motors are weak: fix the
hardware (the policy saturates at 0.9 thrust). Repeat once with `--thrust-scale S` and check that the suggested
value is now ≈ S. **Use the same S for all experiments with this drone and battery type.**

**6.3 First tracking flight** (short, slow)
```bash
python scripts/fly.py --backend cflib --traj fig8_slow --duration 15 --thrust-scale S
```

**6.4 Benchmark (paper Tab. III protocol)**

| Experiment | Command (add `--backend … --thrust-scale S`) | Paper repetitions |
|---|---|---|
| Figure-eight slow / normal / fast | `--traj fig8_slow` / `fig8_normal` / `fig8_fast` (35 s ≈ 2.3 / 6.4 / 10 laps) | 3 trials; MED over 10 laps |
| Polynomial | `--traj poly --seed {0..4}` (random; 0–1 m/s) | 5 trajectories × 2 |
| Pentagram slow / fast | `--traj pentagram_slow` / `pentagram_fast` | 3 |
| Zigzag | `--traj zigzag --seed {0..4}` | 5 × 2 |

Go up in speed only after the slower run passed: MED small, no aborts, no audible motor chatter. For the fast
figure-eight, a full charge matters: the fast run needs the most thrust margin.

**6.5 Analysis**
```bash
python scripts/analyze_flight.py logs/*_cflib.npz --csv logs/real_results.csv
```
For each log it prints `MED_xy` (the paper's metric), 3-D mean/RMSE/max error, per-axis error, the share of
late control ticks and the state age. It also saves a PNG with: path vs reference, x/y/z vs time, error with
the phases marked, and the policy actions. Compare with the sim table in section 2 (same commands with
`--backend sim`) and with the paper's Tab. III.

Running **your own trained policy** later: export your checkpoint on the server
(`python scripts/export_policy.py <checkpoint_N.pt> models/mine_actor.pt --kind track`), verify it with
`verify_against_authors.py --ckpt <checkpoint> --actor models/mine_actor.pt`, then fly it with
`--track-model models/mine_actor.pt`. Policies trained with `task.time_encoding=true`, action history or
absolute position have a different observation size; the exporter refuses them.

---------------------------------------------------------------------------------------------------------------

## 7. Troubleshooting

| Symptom | Likely cause → fix |
|---|---|
| Flips or shoots sideways at take-off | Mocap axes or world frame wrong (6.1), or the crazyswarm server runs with `backend:=cpp` (pitch reversed) |
| Climbs above / sinks below the target, `z` error dominates | Thrust mismatch → recalibrate (6.2); low battery |
| ABORT `stale state` | Mocap dropouts (body not tracked; check markers), radio link loss (move the antenna, change channel), wrong rigid-body name |
| ABORT `speed` / `tracking error` in fig8_fast | Thrust margin (battery, props, mass), or simply the policy's limit on this drone. Fly normal instead; raise `--max-track-err` only if it is clearly safe |
| Motors chatter, actions noisy (plot) | Noisy mocap velocity: crazyswarm backend `--vel-alpha 0.5` (in sim this smooths actions 2.4× but costs ~1.5 cm MED on fig8_fast) |
| `late_ticks_pct` > 5 % | Laptop too slow or busy: close other programs, set the CPU governor to performance, use a USB 2 port directly |
| No `stateEstimate` log (cflib) / `no /tf` (crazyswarm) | Wrong URI; mocap not running; rigid body not named `cf1`; `ros2 topic hz /tf` |
| Drone does not spin up at all | Thrust lock: the start sends zero-thrust packets automatically; after a crash the supervisor locks → power-cycle the drone |

## 8. Notes and limits
* Velocity: crazyswarm backend = raw finite difference of mocap poses (as the authors do). cflib backend =
  onboard Kalman velocity (smoother, slight lag). Report which backend you used.
* The trajectory clock is the control-step counter (as in training and in the authors' scripts). If the loop runs
  late, the reference slows down; `late_ticks_pct` in the analysis shows whether that happened.
* The switch from hover to tracking starts the reference at full speed from a standstill (the authors do the
  same). Expect a 0.3–0.6 m transient in the first ~0.5 s. It is included in MED, as in the paper's averaging over
  the whole trajectory; `mean_err_steady` excludes the first second.
* Only the simulator backend has run end to end here. The first hardware runs must go through 6.1 → 6.2.
