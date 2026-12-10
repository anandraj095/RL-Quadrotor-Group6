import math
import os
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, *[os.pardir] * 4))  # sf_deploy root
from sfdeploy.backends.sim import SimBackend  # noqa: E402
from sfdeploy.backends.base import CTBR  # noqa: E402
from sfdeploy.backends.cflib_backend import quat_compress  # noqa: E402
import random  # noqa: E402

START = [float(x) for x in os.environ.get("FAKE_CF_START", "2.52 3.3 0").split()]
YAW = float(os.environ.get("FAKE_CF_YAW", "0"))          # how the drone is REALLY placed (deg)
NOISE = float(os.environ.get("FAKE_CF_POS_NOISE", "0.0"))
Z_BIAS = float(os.environ.get("FAKE_CF_Z_BIAS", "0"))   # LPS-like height bias
GAP_EVERY = float(os.environ.get("FAKE_CF_GAP_EVERY", "0"))   # s between radio gaps (0 = none)
GAP_MS = float(os.environ.get("FAKE_CF_GAP_MS", "300"))
DROP = float(os.environ.get("FAKE_CF_DROP", "0"))       # independent loss probability of EACH log packet
_rng = random.Random(int(os.environ.get("FAKE_CF_SEED", "0")))
REQUIRE_ARMING = os.environ.get("FAKE_CF_REQUIRE_ARMING", "1") == "1"
LOG = []  # (t, event) for the test to inspect


class _World:
    def __init__(self):
        self.sim = SimBackend(start_pos=tuple(START), start_yaw_deg=YAW, pos_noise=NOISE)
        self.params = {}
        self.armed = not REQUIRE_ARMING
        self.thrust_locked = True
        self.packet = (0.0, 0.0, 0.0, 0)
        self.t_packet = 0.0
        self.configs = []
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self.max_thrust_sent = 0

    def start(self):
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def stop(self):
        self._stop.set()

    def _firmware_ctbr(self):
        roll, pitch, yaw, thrust = self.packet
        if time.monotonic() - self.t_packet > 0.5:          # commander watchdog
            return CTBR(0, 0, 0, 0)
        if not self.armed or self.thrust_locked or thrust < 1000:
            return CTBR(0, 0, 0, 0)
        if any(self.params.get(f"flightmode.stabMode{a}", "1") != "0" for a in ("Roll", "Pitch", "Yaw")):
            raise RuntimeError("FAKE FIRMWARE: not in rate mode")
        if self.params.get("stabilizer.controller") != "1":
            raise RuntimeError("FAKE FIRMWARE: controller is not PID")
        # crtp_commander_rpyt.c: rate.roll=roll, rate.pitch=pitch, rate.yaw=-yaw; PID measures (gx, -gy, gz)
        return CTBR(roll, -pitch, -yaw, int(min(thrust, 60000)))

    def _loop(self):
        k = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            with self.lock:
                self.sim.send(self._firmware_ctbr())
                self.sim.wait_tick()
                st = self.sim.get_state()
            q, p, v = st.quat.tolist(), st.pos.tolist(), st.vel.tolist()
            data = {"stateEstimate.x": p[0], "stateEstimate.y": p[1], "stateEstimate.z": p[2] + Z_BIAS,
                    "stateEstimate.vx": v[0], "stateEstimate.vy": v[1], "stateEstimate.vz": v[2],
                    "stateEstimate.qw": q[0], "stateEstimate.qx": q[1], "stateEstimate.qy": q[2],
                    "stateEstimate.qz": q[3], "pm.vbat": 4.05,
                    # firmware stabilizer.c stateCompressed: int16 mm, int16 mm/s, quatcompress(x, y, z, w)
                    "stateEstimateZ.x": int(p[0] * 1000), "stateEstimateZ.y": int(p[1] * 1000),
                    "stateEstimateZ.z": int((p[2] + Z_BIAS) * 1000),
                    "stateEstimateZ.vx": int(v[0] * 1000), "stateEstimateZ.vy": int(v[1] * 1000),
                    "stateEstimateZ.vz": int(v[2] * 1000), "stateEstimateZ.quat": quat_compress(q)}
            in_gap = GAP_EVERY > 0 and (k * 0.01) % GAP_EVERY > GAP_EVERY - GAP_MS / 1000 and k > 300
            self.radio_down = in_gap
            for lc in ([] if in_gap else list(self.configs)):
                if lc.started and k % max(1, lc.period_in_ms // 10) == 0 and not (DROP > 0 and _rng.random() < DROP):
                    lc.data_received_cb.call(k * 10, {n: data[n] for n in lc.vars}, lc)
            k += 1
            time.sleep(max(0.0, 0.01 - (time.monotonic() - t0)))


GAINS = {"roll_kp": 250.0, "roll_ki": 500.0, "roll_kd": 2.5, "pitch_kp": 250.0, "pitch_ki": 500.0,
         "pitch_kd": 2.5, "yaw_kp": 120.0, "yaw_ki": 16.7, "yaw_kd": 0.0}
if os.environ.get("FAKE_CF_BAD_GAINS"):
    GAINS["roll_kp"] = 200.0


class _Param:
    def __init__(self, w):
        self.w = w

    def get_value(self, name, timeout=60):
        g, k = name.split(".", 1)
        if g == "pid_rate":
            return str(GAINS[k])
        return self.w.params.get(name, "0")

    def set_value(self, name, value):
        self.w.params[name] = str(value)
        LOG.append((time.monotonic(), f"param {name}={value}"))
        if name == "kalman.resetEstimation" and str(value) == "1":
            iy = math.degrees(float(self.w.params.get("kalman.initialYaw", "0")))
            if abs(((iy - YAW + 180) % 360) - 180) > 5:
                print(f"FAKE: estimator initialYaw {iy:.0f} deg but drone placed at {YAW:.0f} deg "
                      f"-> attitude estimate would be wrong", flush=True)


class _Log:
    def __init__(self, w):
        self.w = w

    def add_config(self, lc):
        self.w.configs.append(lc)


class _Commander:
    def __init__(self, w):
        self.w = w

    def send_setpoint(self, roll, pitch, yawrate, thrust):
        if not (0 <= thrust <= 0xFFFF):
            raise ValueError("thrust out of range")
        if getattr(self.w, "radio_down", False):
            return                                   # packet lost: firmware keeps the last setpoint
        with self.w.lock:
            if thrust == 0:
                self.w.thrust_locked = False
            self.w.packet = (roll, -pitch, yawrate, int(thrust))   # cflib packs -pitch
            self.w.t_packet = time.monotonic()
            self.w.max_thrust_sent = max(self.w.max_thrust_sent, thrust)

    def send_stop_setpoint(self):
        with self.w.lock:
            self.w.packet = (0.0, 0.0, 0.0, 0)
            self.w.t_packet = time.monotonic()

    def send_notify_setpoint_stop(self, remain_valid_milliseconds=0):
        pass


class _Supervisor:
    def __init__(self, w):
        self.w = w

    def send_arming_request(self, do_arm):
        self.w.armed = bool(do_arm) or not REQUIRE_ARMING
        LOG.append((time.monotonic(), f"arm {do_arm}"))

    def read_state_list(self):
        return ["Can be armed"] + (["Is armed"] if self.w.armed else [])


class Crazyflie:
    def __init__(self, rw_cache=None):
        self._world = _World()
        self.param = _Param(self._world)
        self.log = _Log(self._world)
        self.commander = _Commander(self._world)
        self.supervisor = _Supervisor(self._world)
        self.platform = self.supervisor
