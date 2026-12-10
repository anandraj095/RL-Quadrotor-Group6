"""Fly OUR SimpleFlight policy (models/ours_actor.pt = 15,000-iteration run, seed 0) on a Crazyflie (or in the
simulator) and log the result. --track-model models/deploy_actor.pt flies the authors' policy instead.

Examples
  # dry run in the PyTorch simulator (server or laptop with the simpleflight env)
  python scripts/fly.py --backend sim --traj fig8_normal
  python scripts/fly.py --backend sim --traj fig8_fast --sim-vel fd --sim-pos-noise 0.001 --sim-latency 2

  # real drone, no ROS (onboard estimator; mocap pose forwarded to the drone)
  python scripts/fly.py --backend cflib --uri radio://0/80/2M/E7E7E7E701 --check          # motors stay off
  python scripts/fly.py --backend cflib --uri radio://0/80/2M/E7E7E7E701 --hover-only
  python scripts/fly.py --backend cflib --uri radio://0/80/2M/E7E7E7E701 \
        --mocap-type vicon --mocap-host 192.168.1.10 --mocap-body cf1 --traj fig8_slow

  # real drone, authors' ROS 2 stack (after `ros2 launch crazyflie launch.py backend:=cflib`)
  python scripts/fly.py --backend crazyswarm --traj fig8_slow

Logs: logs/<date>_<traj>_<backend>.npz -> python scripts/analyze_flight.py <log>
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir)
sys.path.insert(0, ROOT)

from sfdeploy.policy import load_actor  # noqa: E402
from sfdeploy.trajectories import make_reference, describe, NAMES, DEFAULT_DURATION  # noqa: E402
from sfdeploy.flight import Flight, FlightConfig, SafetyConfig  # noqa: E402
from sfdeploy.backends.base import action_to_ctbr, MODEL_MASS  # noqa: E402
from sfdeploy.obs import track_obs, hover_obs  # noqa: E402
from sfdeploy.arena import load_arena  # noqa: E402

DEFAULT_ARENA = os.path.join(ROOT, "updated_lps_anchor_coordinates.txt")


def make_backend(a):
    if a.backend == "sim":
        from sfdeploy.backends.sim import SimBackend
        return SimBackend(start_pos=tuple(a.sim_start), start_yaw_deg=a.start_yaw, pos_noise=a.sim_pos_noise, att_noise=a.sim_att_noise,
                          latency_steps=a.sim_latency, vel_mode=a.sim_vel, mass_scale=a.sim_mass_scale,
                          realtime=a.sim_realtime, seed=a.seed, vel_alpha=a.vel_alpha)
    if a.backend == "cflib":
        from sfdeploy.backends.cflib_backend import CflibBackend
        if not a.uri:
            sys.exit("--uri is required for the cflib backend")
        return CflibBackend(a.uri, a.mocap_type, a.mocap_host, a.mocap_body, stale_timeout=a.stale_timeout,
                            start_yaw_deg=a.start_yaw, allow_gain_mismatch=a.allow_gain_mismatch,
                            ground_z=a.ground_z, state_log=a.state_log)
    if a.backend == "crazyswarm":
        from sfdeploy.backends.crazyswarm import CrazyswarmBackend
        return CrazyswarmBackend(a.cf_name, vel_alpha=a.vel_alpha, stale_timeout=a.stale_timeout)
    raise ValueError(a.backend)


def check_mode(b, track, hover, ref, a):
    """Stream state + what the policies WOULD command. Motors are never commanded (no setpoint is sent)."""
    print("CHECK MODE: no commands are sent. Move the drone by hand and verify the numbers. Ctrl-C to stop.")
    print("Expect: z ~ 0 on the floor; x/y follow your mocap frame; 'up' ~ (0,0,1) when level;\n"
          "        'heading' ~ (1,0,0) when the drone's front points along +x; rpos = target - pos.")
    if a.backend == "cflib":
        b.start(arm=False)  # estimator + logs only: no arming, no setpoints
    else:
        b.start()
    try:
        while True:
            st = b.get_state()
            fut = ref.future(0, 0.01)
            o = track_obs(st.pos, st.quat, st.vel, fut)[0, 0]
            at = track.act(o.reshape(1, 1, -1))[0, 0]
            ah = hover.act(hover_obs(st.pos, st.quat, st.vel, ref.pos(0.0)))[0, 0]
            ct, ch = action_to_ctbr(at, a.thrust_scale), action_to_ctbr(ah, a.thrust_scale)
            f = lambda v: "(" + ", ".join(f"{x:+.2f}" for x in v) + ")"  # noqa: E731
            print(f"age {st.age*1e3:5.0f}ms pos {f(st.pos.tolist())} vel {f(st.vel.tolist())} "
                  f"heading {f(o[33:36].tolist())} up {f(o[39:42].tolist())} rpos0 {f(o[0:3].tolist())} | "
                  f"track cmd r/p/y {ct.roll_rate:+5.0f} {ct.pitch_rate:+5.0f} {ct.yaw_rate:+5.0f} thr {ct.thrust_pwm:5d} | "
                  f"hover thr {ch.thrust_pwm:5d}" + (f" vbat {st.extra.get('vbat')}" if st.extra.get("vbat") else ""),
                  flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        b.stop_motors()
        b.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "cflib", "crazyswarm"], required=True)
    ap.add_argument("--traj", choices=NAMES, default="fig8_slow")
    ap.add_argument("--preset", choices=["real", "sim"], default="real",
                    help="real = authors' real-flight parameters (default); sim = training-eval parameters")
    ap.add_argument("--seed", type=int, default=0, help="seed for random poly/zigzag references")
    ap.add_argument("--duration", type=float, default=None, help="tracking time (s); default as the authors")
    ap.add_argument("--arena", default=DEFAULT_ARENA if os.path.exists(DEFAULT_ARENA) else "none",
                    help="LPS anchor file -> fence (anchor box minus --wall-margin) and origin (room centre, z=1). "
                         "Default: updated_lps_anchor_coordinates.txt in this folder. 'none' = old (0,0)-centred defaults")
    ap.add_argument("--wall-margin", type=float, default=0.7, help="soft fence distance inside the anchor box (m)")
    ap.add_argument("--height", type=float, default=None,
                    help="flight height in m above the floor (default 1.0): the trajectory plane and the hover height")
    ap.add_argument("--origin", type=float, nargs=3, default=None,
                    help="trajectory centre (m); default: arena centre at z=1, or (0,0,1) with --arena none")
    ap.add_argument("--hover-only", action="store_true", help="take off, hover --duration s, land (first flight)")
    ap.add_argument("--check", action="store_true", help="no flight: stream state and would-be commands")
    ap.add_argument("--track-model", default=os.path.join(ROOT, "models", "ours_actor.pt"),
                    help="default: our 15k-iteration policy; models/deploy_actor.pt = the authors' policy")
    ap.add_argument("--track-ramp", type=float, default=2.0,
                    help="s; the reference speed ramps from 0 to full over this time at the start of tracking "
                         "(0 = start at full speed, as the authors/paper)")
    ap.add_argument("--policy-blend", type=float, default=0.5,
                    help="s; cross-fade hover policy -> tracking policy (0 = hard switch, as the authors)")
    ap.add_argument("--hover-model", default=os.path.join(ROOT, "models", "hover_actor.pt"))
    ap.add_argument("--mass", type=float, default=None,
                    help=f"take-off mass in kg; sets thrust scale = mass/{MODEL_MASS} (default: no scaling)")
    ap.add_argument("--thrust-scale", type=float, default=None,
                    help="multiply the policy's thrust command (calibrate from a --hover-only flight with "
                         "analyze_flight.py; overrides --mass). Default 1.0 = authors")
    ap.add_argument("--fence", type=float, nargs=6, default=None, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    ap.add_argument("--land-hold-yaw", choices=["on", "off"], default="on",
                    help="landing: hover policy keeps the current heading (on, default) or turns back to 0 (off = authors)")
    ap.add_argument("--land-max-yaw-rate", type=float, default=30.0,
                    help="landing: clip the yaw-rate command, deg/s (0 = no clip = authors)")
    ap.add_argument("--max-track-err", type=float, default=0.6)
    ap.add_argument("--stale-timeout", type=float, default=0.5,
                    help="hard abort (motors off) if no fresh state for this long (s); gaps > 0.1 s are bridged "
                         "by holding attitude and thrust")
    ap.add_argument("--log", default=None)
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    # cflib
    ap.add_argument("--uri", default=os.environ.get("CF_URI"))
    ap.add_argument("--start-yaw", type=float, default=0.0,
                    help="cflib: heading the drone is PLACED at, deg counter-clockwise from +x of the LPS frame "
                         "(sets kalman.initialYaw). Keep 0 = front along +x unless you cannot.")
    ap.add_argument("--ground-z", default="auto",
                    help="cflib: z reading of the drone on the floor, subtracted from all z. 'auto' (default) "
                         "measures it before take-off (fixes the LPS height bias); a number fixes it; 0 = off")
    ap.add_argument("--state-log", choices=["compressed", "float"], default="compressed",
                    help="cflib: 'compressed' = one 16-byte stateEstimateZ log packet per tick (default); "
                         "'float' = the original two float blocks (twice the radio traffic)")
    ap.add_argument("--allow-gain-mismatch", action="store_true",
                    help="cflib: fly even if the drone's pid_rate gains differ from the trained ones")
    ap.add_argument("--mocap-type", default=None, help="vicon | optitrack | qualisys | vrpn | ... (motioncapture pkg)")
    ap.add_argument("--mocap-host", default=None)
    ap.add_argument("--mocap-body", default=None, help="rigid-body name in the mocap software")
    ap.add_argument("--vel-alpha", type=float, default=1.0,
                    help="crazyswarm (and sim --sim-vel fd): EMA on the finite-difference mocap velocity, "
                         "v = a*fd + (1-a)*v_prev. 1.0 = authors (raw). Lower only if actions are jittery.")
    # crazyswarm
    ap.add_argument("--cf-name", default=None, help="e.g. cf1 (default: the only enabled one)")
    # sim
    ap.add_argument("--sim-start", type=float, nargs=3, default=None, help="default: below the origin")
    ap.add_argument("--sim-pos-noise", type=float, default=0.0)
    ap.add_argument("--sim-att-noise", type=float, default=0.0)
    ap.add_argument("--sim-latency", type=int, default=0)
    ap.add_argument("--sim-vel", choices=["true", "fd"], default="true")
    ap.add_argument("--sim-mass-scale", type=float, default=1.0)
    ap.add_argument("--sim-realtime", action="store_true")
    a = ap.parse_args()

    if a.thrust_scale is None:
        a.thrust_scale = (a.mass / MODEL_MASS) if a.mass else 1.0
    duration = a.duration or DEFAULT_DURATION["hover" if a.hover_only else a.traj]
    safety = SafetyConfig(max_track_err=a.max_track_err, stale_timeout=a.stale_timeout)
    arena = None
    if a.arena.lower() != "none":
        arena = load_arena(a.arena, wall_margin=a.wall_margin)
        safety.fence_min, safety.fence_max = arena.fence_min, arena.fence_max
        print(arena.describe())
    if a.fence:
        safety.fence_min, safety.fence_max = tuple(a.fence[:3]), tuple(a.fence[3:])
    if a.origin is None:
        a.origin = list(arena.origin) if arena else [0.0, 0.0, 1.0]
    if a.height is not None:
        if not 0.4 <= a.height <= 1.8:
            sys.exit("--height must be between 0.4 and 1.8 m")
        a.origin = [a.origin[0], a.origin[1], a.height]
    if a.sim_start is None:
        a.sim_start = [a.origin[0], a.origin[1], 0.0]
    if arena is not None:  # the hard fence must stay inside the anchors' box
        lo, hi = arena.anchors.min(0).values.tolist(), arena.anchors.max(0).values.tolist()
        m = safety.hard_margin
        if any(f - m < l for f, l in zip(safety.fence_min[:2], lo[:2])) or \
           any(f + m > h for f, h in zip(safety.fence_max[:2], hi[:2])) or safety.fence_max[2] + m > hi[2]:
            sys.exit(f"fence {safety.fence_min}..{safety.fence_max} (+{m} m hard margin) leaves the anchor box "
                     f"{[round(x, 2) for x in lo]}..{[round(x, 2) for x in hi]}")
    ref = make_reference("hover" if a.hover_only else a.traj, a.preset, a.seed, tuple(a.origin))
    info = describe(ref, duration)
    if any(lo < fmin for lo, fmin in zip(info["min"], safety.fence_min)) or \
       any(hi > fmax for hi, fmax in zip(info["max"], safety.fence_max)):
        sys.exit(f"reference {info['min']}..{info['max']} leaves the fence {safety.fence_min}..{safety.fence_max}; "
                 f"change --fence/--origin/--seed")
    cfg = FlightConfig(takeoff_height=float(a.origin[2]), duration=duration, thrust_scale=a.thrust_scale, hover_only=a.hover_only, safety=safety,
                      track_ramp=a.track_ramp, policy_blend=a.policy_blend,
                      land_hold_yaw=(a.land_hold_yaw == "on"), land_max_yaw_dps=a.land_max_yaw_rate)

    track, hover = load_actor(a.track_model), load_actor(a.hover_model)
    print(f"policy {a.track_model} (src md5 {track.meta.get('source_md5')}), hover {a.hover_model}")
    print(f"reference {ref.name} [{a.preset}] {duration:.1f} s: start {[round(x, 2) for x in info['start']]}, "
          f"box {[round(x, 2) for x in info['min']]} .. {[round(x, 2) for x in info['max']]}, "
          f"max speed {info['max_speed']:.2f} m/s, thrust scale {a.thrust_scale:.3f}")

    b = make_backend(a)
    if a.check:
        return check_mode(b, track, hover, ref, a)
    if a.backend != "sim" and not a.yes:
        if input("Area clear, safety pilot ready, battery charged? type 'fly' to start: ").strip() != "fly":
            b.close()
            sys.exit("cancelled")
    log = a.log or os.path.join(ROOT, "logs", f"{time.strftime('%Y%m%d_%H%M%S')}_"
                                f"{'hover' if a.hover_only else a.traj}_{a.backend}.npz")
    result = Flight(b, track, hover, ref, cfg, log).run()
    print("RESULT:", result)
    print(f"analyse: python scripts/analyze_flight.py {log}")


if __name__ == "__main__":
    main()
