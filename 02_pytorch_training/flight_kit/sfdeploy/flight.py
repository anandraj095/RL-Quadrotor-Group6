"""Flight sequence shared by all backends.

    ARM      zero-thrust packets (unlock), CTBR mode            (backend.start)
    TAKEOFF  hover policy (hover.pt), target ramps from the ground to 1 m above the start position
    GOTO     hover policy, target moves at <= 0.4 m/s to the first reference point (the centre), then settles
    TRACK    tracking policy for `duration` s. sf_deploy_ours: SMOOTH START (defaults; 0 = authors' behaviour):
               - reference speed ramp: the reference clock advances at rate r(t) = smoothstep(t / track_ramp),
                 0 -> 1 over track_ramp s, so the target starts at rest instead of at full speed; the 10
                 look-ahead points are spaced with the same rate (= the reference as if flown slower);
                 the same ramp runs backwards over the last track_ramp s, so LAND starts from rest (without it,
                 fig8_fast hands a 1.8 m/s drone to the hover policy, which in sim drifted to the hard fence);
               - policy blend: for the first policy_blend s the command is (1-w)*hover + w*track, w: 0 -> 1,
                 so the switch hover.pt -> tracking policy has no step in thrust / body rates.
    LAND     hover policy, hold 1 s, descend at 0.3 m/s to 0.12 m, then motors off

This mirrors the authors' rl_track.py / rl_arbitrary_track.py (hover.pt for take-off and landing, deploy.pt
for tracking, 100 Hz, deterministic tanh(mean) actions) with ramps instead of step targets and with a
safety supervisor:
    soft violation (fence, speed, tracking error)  -> switch to LAND from the current position
    radio gap (state older than stale_hold, 0.1 s)  -> hold: zero body rates + recent mean thrust until data is back
    hard violation (state older than stale_timeout 0.5 s, tilt, hard fence)  -> motors off immediately
    Ctrl-C once -> LAND,  twice -> motors off
"""
from dataclasses import dataclass, field, asdict
import json
import math
import os
import signal
import time

import numpy as np
import torch

from .backends.base import Backend, action_to_ctbr, CTBR
from .obs import track_obs, hover_obs, quat_axes, yaw_of
from .trajectories import Reference


@dataclass
class SafetyConfig:
    fence_min: tuple = (-1.8, -1.3, -0.1)  # soft geofence (m); figure-eight needs x in [-1, 1], y in [-0.5, 0.5]
    fence_max: tuple = (1.8, 1.3, 2.0)
    hard_margin: float = 0.3                # hard fence = soft fence grown by this
    max_tilt_deg: float = 70.0              # hard
    max_speed: float = 3.0                  # soft (fast figure-eight peaks ~1.8 m/s)
    max_track_err: float = 0.6              # soft, during TRACK only
    stale_hold: float = 0.1                 # radio gap: hold attitude + thrust instead of using an old state
    stale_timeout: float = 0.5              # hard: no fresh state for this long (= firmware's own levelling time)
    min_vbat: float = 3.0                   # soft: 3-s median of the IN-FLIGHT voltage (sags ~0.5-0.8 V under load
                                            # on a brushed CF; the 3.8 V resting check before take-off is separate)


@dataclass
class FlightConfig:
    takeoff_height: float = 1.0
    takeoff_time: float = 2.5
    goto_speed: float = 0.4
    settle_time: float = 2.0
    duration: float = 20.0
    land_hold: float = 1.0
    land_speed: float = 0.3
    land_cut_height: float = 0.12
    thrust_scale: float = 1.0
    hover_only: bool = False                # take off, hold, land with hover policy (first-flight test)
    track_ramp: float = 2.0                 # s; reference speed ramps 0 -> full (0 = start at full speed, authors)
    policy_blend: float = 0.5               # s; hover -> track action cross-fade (0 = hard switch, authors)
    land_hold_yaw: bool = True              # landing: hover policy keeps the current heading (False = turn to 0, authors)
    land_max_yaw_dps: float = 30.0          # landing: clip the yaw-rate command (0 = no clip, authors)
    safety: SafetyConfig = field(default_factory=SafetyConfig)


class Abort(Exception):
    pass


class Flight:
    def __init__(self, backend: Backend, track_actor, hover_actor, ref: Reference, cfg: FlightConfig,
                 log_path: str, verbose=True):
        self.b, self.track, self.hover, self.ref, self.cfg = backend, track_actor, hover_actor, ref, cfg
        self.log_path, self.verbose = log_path, verbose
        self.rows = []
        self.events = []
        self.phase = "INIT"
        self._sigint = 0
        s = cfg.safety
        self.fmin, self.fmax = torch.tensor(s.fence_min), torch.tensor(s.fence_max)
        self._recent_thrust = []          # last 0.5 s of sent thrust (for the radio-gap hold)
        self._gap_ticks = 0
        self.n_gaps = 0

    # ------------------------------------------------------------------ helpers
    def _event(self, msg):
        t = self.b.now()
        self.events.append((t, self.phase, msg))
        if self.verbose:
            print(f"[{t:8.2f}] {self.phase:7s} {msg}", flush=True)

    def _on_sigint(self, *_):
        self._sigint += 1
        self._event(f"Ctrl-C #{self._sigint}")

    def _check(self, st, track_err=None):
        """returns None | 'soft:<why>' | 'hard:<why>'"""
        s = self.cfg.safety
        if not st.valid or st.age > s.stale_timeout:
            return f"hard:stale state (age {st.age*1e3:.0f} ms)"
        up_z = float(quat_axes(st.quat)[8])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
        if tilt > s.max_tilt_deg:
            return f"hard:tilt {tilt:.0f} deg"
        if ((st.pos < self.fmin - s.hard_margin) | (st.pos > self.fmax + s.hard_margin)).any():
            return f"hard:outside hard fence {st.pos.tolist()}"
        if self._sigint >= 2:
            return "hard:Ctrl-C twice"
        if self.phase == "LAND":
            return None
        if ((st.pos < self.fmin) | (st.pos > self.fmax)).any():
            return f"soft:outside fence {[round(x, 2) for x in st.pos.tolist()]}"
        if float(st.vel.norm()) > s.max_speed:
            return f"soft:speed {float(st.vel.norm()):.2f} m/s"
        if track_err is not None and track_err > s.max_track_err:
            return f"soft:tracking error {track_err:.2f} m"
        vb = st.extra.get("vbat") if st.extra else None
        if vb is not None and self.phase in ("TAKEOFF", "GOTO"):
            now = self.b.now()
            hist = self.__dict__.setdefault("_vb_hist", [])
            hist.append((now, vb))
            while hist and now - hist[0][0] > 3.0:
                hist.pop(0)
            span = now - hist[0][0]
            med = sorted(v for _, v in hist)[len(hist) // 2]
            if span > 2.0 and med < s.min_vbat:      # sustained, not the motor spin-up dip
                return f"soft:battery {med:.2f} V under load (3 s median)"
        if self._sigint == 1:
            return "soft:Ctrl-C"
        return None

    def _gap_hold(self, st):
        """Radio gap: the state is older than stale_hold. Don't feed the policy a stale state; command zero body
        rates (keep the current attitude) and the recent mean thrust (keep the height) until fresh data arrives.
        Returns the command sent, or None when the state is fresh (and reports the end of a gap)."""
        if st.age <= self.cfg.safety.stale_hold:
            if self._gap_ticks:
                self._event(f"radio gap over after ~{self._gap_ticks * 10} ms, policy back in control")
                self._gap_ticks = 0
            return None
        if self._gap_ticks == 0:
            self.n_gaps += 1
            self._event(f"radio gap (state {st.age*1e3:.0f} ms old): holding attitude and thrust")
        self._gap_ticks += 1
        thr = int(sum(self._recent_thrust) / len(self._recent_thrust)) if self._recent_thrust else 0
        cmd = CTBR(0.0, 0.0, 0.0, thr)
        self.b.send(cmd)
        return cmd

    def _log(self, st, target, action, cmd: CTBR, overrun, track_step=-1):
        if self._gap_ticks == 0 and cmd.thrust_pwm > 0:
            self._recent_thrust.append(cmd.thrust_pwm)
            if len(self._recent_thrust) > 50:
                self._recent_thrust.pop(0)
        self.rows.append(np.array(
            [self.b.now(), st.t, {"TAKEOFF": 1, "GOTO": 2, "TRACK": 3, "LAND": 4}.get(self.phase, 0), track_step,
             *st.pos.tolist(), *st.quat.tolist(), *st.vel.tolist(), *target.tolist(), *action.tolist(),
             *cmd.as_list(), overrun, st.age,
             *(self.b.true_pos.tolist() if hasattr(self.b, "true_pos") else [np.nan] * 3)], dtype=np.float64))

    LOG_COLUMNS = ["t", "t_state", "phase", "track_step", "x", "y", "z", "qw", "qx", "qy", "qz", "vx", "vy", "vz",
                   "tx", "ty", "tz", "a_roll", "a_pitch", "a_yaw", "a_thrust", "cmd_roll_dps", "cmd_pitch_dps",
                   "cmd_yaw_dps", "cmd_thrust_pwm", "overrun", "state_age", "true_x", "true_y", "true_z"]

    def _hover_step(self, st, target):
        yaw0 = getattr(self, "hover_yaw0", 0.0)
        a = self.hover.act(hover_obs(st.pos, st.quat, st.vel, target, yaw0))[0, 0]
        if self.phase == "LAND" and self.cfg.land_max_yaw_dps > 0:
            lim = self.cfg.land_max_yaw_dps / 180.0      # action units: yaw rate = a * 180 deg/s
            a = a.clone(); a[2] = a[2].clamp(-lim, lim)
        cmd = action_to_ctbr(a, self.cfg.thrust_scale)
        self.b.send(cmd)
        return a, cmd

    # ------------------------------------------------------------------ phases
    def _hover_phase(self, name, target_fn, T, stop_when=None):
        self.phase = name
        self._event(f"start ({T:.1f} s)")
        k, n = 0, int(round(T / self.b.dt))
        while k < n:
            st = self.b.get_state()
            why = self._check(st)
            if why:
                raise Abort(why)
            tgt = target_fn(k * self.b.dt)
            cmd = self._gap_hold(st) if self.phase != "TAKEOFF" or k > 50 else None
            if cmd is not None:
                ov = self.b.wait_tick()
                self._log(st, tgt, torch.zeros(4), cmd, ov)
                k += 1
                continue
            a, cmd = self._hover_step(st, tgt)
            ov = self.b.wait_tick()
            self._log(st, tgt, a, cmd, ov)
            if stop_when and stop_when(st, tgt):
                break
            k += 1
        return st

    def _track_phase(self):
        self.phase = "TRACK"
        n = int(round(self.cfg.duration / self.b.dt))
        self._event(f"start {self.ref.name} for {self.cfg.duration:.1f} s ({n} steps)")
        c, dt = self.cfg, self.b.dt
        if c.track_ramp > 0 or c.policy_blend > 0:
            self._event(f"smooth start: speed ramp {c.track_ramp:.1f} s, policy blend {c.policy_blend:.2f} s")
        tau = 0.0                                    # reference clock in control steps (== k without ramp)
        for k in range(n):
            st = self.b.get_state()
            rate = min(self._ramp_rate(k * dt), self._ramp_rate((n - 1 - k) * dt))   # speed up ... slow down
            fut = self.ref.future_warped(tau, rate, dt)
            err = float((fut[0] - st.pos).norm())
            why = self._check(st, err if k > 50 else None)
            if why:
                raise Abort(why)
            cmd = self._gap_hold(st)
            if cmd is not None:                      # reference keeps running (wall-clock time)
                ov = self.b.wait_tick()
                self._log(st, fut[0], torch.zeros(4), cmd, ov, track_step=k)
                tau += rate
                continue
            a = self.track.act(track_obs(st.pos, st.quat, st.vel, fut))[0, 0]
            w = min(1.0, (k + 1) * dt / c.policy_blend) if c.policy_blend > 0 else 1.0
            if w < 1.0:                              # cross-fade from the hover policy (same action space)
                a_h = self.hover.act(hover_obs(st.pos, st.quat, st.vel, fut[0]))[0, 0]
                a = w * a + (1.0 - w) * a_h
            cmd = action_to_ctbr(a, c.thrust_scale)
            self.b.send(cmd)
            ov = self.b.wait_tick()
            self._log(st, fut[0], a, cmd, ov, track_step=k)
            tau += rate
        self._event("done")
        return st

    def _ramp_rate(self, t):
        """Reference clock rate in [0, 1]: smoothstep over track_ramp seconds (1 when the ramp is off)."""
        if self.cfg.track_ramp <= 0:
            return 1.0
        x = min(1.0, t / self.cfg.track_ramp)
        return x * x * (3.0 - 2.0 * x)

    def _land(self, st):
        c = self.cfg
        self.phase = "LAND"
        if c.land_hold_yaw:                           # keep the heading the drone has now (no fast yaw spin)
            self.hover_yaw0 = yaw_of(st.quat)
            self._event(f"hold heading {math.degrees(self.hover_yaw0):+.0f} deg, yaw rate <= {c.land_max_yaw_dps:.0f} deg/s")
        p0 = st.pos.clone()
        p0 = torch.max(torch.min(p0, self.fmax - 0.1), self.fmin + 0.1)
        z0 = float(max(p0[2], c.land_cut_height))
        t_desc = (z0 - c.land_cut_height) / c.land_speed

        def tgt(t):
            z = z0 if t < c.land_hold else max(c.land_cut_height, z0 - (t - c.land_hold) * c.land_speed)
            return torch.tensor([float(p0[0]), float(p0[1]), z])

        self._hover_phase("LAND", tgt, c.land_hold + t_desc + 3.0,
                          stop_when=lambda s, g: float(g[2]) <= c.land_cut_height + 1e-6 and float(s.pos[2]) < c.land_cut_height + 0.03)

    # ------------------------------------------------------------------ main
    def run(self):
        c = self.cfg
        old = signal.signal(signal.SIGINT, self._on_sigint)
        result = "ok"
        try:
            self.phase = "ARM"
            self.b.start()
            st = self.b.get_state()
            why = self._check(st)
            if why:
                raise Abort("pre-flight: " + why)
            start = st.pos.clone()
            self._event(f"start position {[round(x, 3) for x in start.tolist()]}")
            if float(start[2]) > 0.3:
                raise Abort("hard:drone is not on the ground (z > 0.3 m) - check the positioning frame "
                            "(cflib: use the default --ground-z auto)")
            h = c.takeoff_height if c.hover_only else float(self.ref.pos(0.0)[2])
            above = torch.tensor([float(start[0]), float(start[1]), h])
            z_start = float(start[2])
            # take-off ramp (the hover policy was trained to reach targets; a ramp keeps rpos small)
            st = self._hover_phase("TAKEOFF", lambda t: torch.tensor(
                [above[0], above[1], z_start + (h - z_start) * min(1.0, t / c.takeoff_time)]), c.takeoff_time + 1.0)
            if c.hover_only:
                st = self._hover_phase("GOTO", lambda t: above, c.duration)
            else:
                p1 = self.ref.pos(0.0)
                self._event(f"flying to the trajectory start {[round(x, 2) for x in p1.tolist()]}")
                dist = float((p1 - above).norm())
                T = max(1.0, dist / c.goto_speed)
                st = self._hover_phase("GOTO", lambda t: above + (p1 - above) * min(1.0, t / T), T + c.settle_time)
                err = float((st.pos - p1).norm())
                print("\n" + "=" * 72 +
                      f"\n>>> REACHED start point {[round(x, 2) for x in p1.tolist()]} (error {err:.2f} m)"
                      f"\n>>> STARTED TRACKING {self.ref.name} for {c.duration:.1f} s"
                      + "\n" + "=" * 72, flush=True)
                self._event(f"reached start point (error {err:.2f} m), tracking started")
                st = self._track_phase()
            self._land(st)
        except Abort as e:
            why = str(e)
            result = why
            self._event(f"ABORT {why}")
            if why.startswith("soft") and self.phase not in ("LAND", "ARM", "INIT"):
                try:
                    self._land(self.b.get_state())
                except Abort as e2:
                    self._event(f"ABORT during landing: {e2}")
                    result += f" | landing: {e2}"
        except Exception as e:  # any bug -> motors off
            result = f"exception: {e!r}"
            self._event(result)
            raise
        finally:
            try:
                self.b.stop_motors()
                self._event("motors off")
            finally:
                signal.signal(signal.SIGINT, old)
                self.save(result)
                self.b.close()
        return result

    def save(self, result):
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        data = np.stack(self.rows) if self.rows else np.zeros((0, len(self.LOG_COLUMNS)))
        ref = self.ref.sample(self.cfg.duration, self.b.dt).numpy()
        np.savez_compressed(self.log_path, data=data, columns=np.array(self.LOG_COLUMNS), ref=ref,
                            meta=json.dumps({"backend": self.b.name, "traj": self.ref.name, "result": result,
                                             "cfg": asdict(self.cfg), "events": self.events,
                                             "radio_gaps": self.n_gaps,
                                             "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        if self.verbose:
            print(f"log saved: {self.log_path}  ({len(self.rows)} rows, result: {result})")
