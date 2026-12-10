"""No-ROS backend: talk to the Crazyflie directly with cflib (pip install cflib).

State source = the onboard Kalman estimator, streamed over the radio at 100 Hz.
Default (state_log="compressed", sf_deploy_ours): ONE log block per 10 ms with the firmware's compressed state
(stateEstimateZ.x/y/z [mm], vx/vy/vz [mm/s] as int16, quat as a 32-bit compressed quaternion: 16 bytes).
The original kit used two float blocks (posvel 24 B + quat 16 B; together they exceed one 26-byte log packet),
i.e. two radio packets per tick, and a state was only fresh when BOTH had arrived -> twice the traffic and any
lost packet of either block made the state stale. state_log="float" restores the old behaviour. This works with ANY positioning system the Kalman filter supports:
  * motion capture (Vicon/OptiTrack/Qualisys/VRPN): pass --mocap-* and this backend forwards the rigid-body
    pose to the drone (cf.extpos.send_extpose) using the `motioncapture` pip package (IMRCLab);
  * Lighthouse deck or Loco Positioning deck: nothing extra, the drone already knows its position;
  * Flow deck v2: works, but position drifts and the frame origin is the take-off spot (slow trajectories only).
Velocity therefore comes from the estimator (smoother than the authors' raw mocap finite difference).

Command chain: cf.commander.send_setpoint(r, p, -y, thrust)
    cflib packs (r, -p, -y) -> firmware RPYT rate setpoints (r, -p, +y); PID measures (gyro.x, -gyro.y, gyro.z)
    => gyro tracks (r, p, y) in FLU, identical to the crazyswarm/cflib-server path the authors flew.
"""
import math
import threading
import time

import torch

from .base import Backend, State, CTBR


def quat_decompress(comp: int):
    """firmware src/modules/interface/quatcompress.h::quatdecompress -> (w, x, y, z).
    Packing: 2 bits index of the largest |component| (of x, y, z, w), then 3 x (sign bit + 9-bit magnitude
    scaled by 1/sqrt(2)); the largest component is positive and recovered from the unit norm."""
    mask = (1 << 9) - 1
    i_largest = comp >> 30
    q = [0.0, 0.0, 0.0, 0.0]            # x, y, z, w (firmware order)
    sum_sq = 0.0
    for i in (3, 2, 1, 0):
        if i != i_largest:
            mag = comp & mask
            neg = (comp >> 9) & 0x1
            comp >>= 10
            v = math.sqrt(0.5) * mag / mask
            q[i] = -v if neg else v
            sum_sq += q[i] * q[i]
    q[i_largest] = math.sqrt(max(0.0, 1.0 - sum_sq))
    return [q[3], q[0], q[1], q[2]]


def quat_compress(wxyz):
    """firmware quatcompress() (used by the tests / fake firmware). Input (w, x, y, z)."""
    q = [wxyz[1], wxyz[2], wxyz[3], wxyz[0]]
    i_largest = max(range(4), key=lambda i: abs(q[i]))
    negate = q[i_largest] < 0
    comp = i_largest
    for i in range(4):
        if i != i_largest:
            negbit = (q[i] < 0) ^ negate
            mag = int(((1 << 9) - 1) * (abs(q[i]) / math.sqrt(0.5)) + 0.5)
            comp = (comp << 10) | (int(negbit) << 9) | mag
    return comp


class CflibBackend(Backend):
    name = "cflib"

    def __init__(self, uri, mocap_type=None, mocap_host=None, mocap_body=None, stale_timeout=0.5,
                 reset_estimator=True, start_yaw_deg=0.0, min_vbat_start=3.8, allow_gain_mismatch=False,
                 ground_z="auto", max_ground_offset=0.6, state_log="compressed"):
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

        cflib.crtp.init_drivers()
        self.scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache"))
        self.scf.open_link()
        self.cf = self.scf.cf
        self.stale_timeout = stale_timeout
        self.reset_estimator = reset_estimator
        self.start_yaw_deg = start_yaw_deg      # heading the drone is placed at (LPS has no yaw sensor)
        self.min_vbat_start = min_vbat_start
        self.allow_gain_mismatch = allow_gain_mismatch
        # LPS z is biased near the floor (lowest anchors at 0.3 m). 'auto': the z measured while the drone sits
        # on the ground before take-off is subtracted from every z reading -> z = height above the floor.
        self.ground_z = ground_z
        self.max_ground_offset = max_ground_offset
        self.z_offset = 0.0
        self.lock = threading.Lock()
        self._pv = None     # (ts_ms, pos, vel, arrival)
        self._q = None      # (ts_ms, quat, arrival)
        self.vbat = None
        self._mocap_thread = None
        self._stop = threading.Event()
        self.mocap = (mocap_type, mocap_host, mocap_body) if mocap_type else None
        if state_log not in ("compressed", "float"):
            raise ValueError("state_log must be 'compressed' or 'float'")
        self.state_log = state_log

    # ---------------------------------------------------------------- setup
    def _set(self, name, value):
        self.cf.param.set_value(name, str(value))

    def _start_logs(self):
        if self.state_log == "compressed":
            return self._start_logs_compressed()
        from cflib.crazyflie.log import LogConfig
        pv = LogConfig(name="sf_posvel", period_in_ms=10)
        for v in ("x", "y", "z", "vx", "vy", "vz"):
            pv.add_variable(f"stateEstimate.{v}", "float")
        q = LogConfig(name="sf_quat", period_in_ms=10)
        for v in ("qw", "qx", "qy", "qz"):
            q.add_variable(f"stateEstimate.{v}", "float")
        bat = LogConfig(name="sf_bat", period_in_ms=500)
        bat.add_variable("pm.vbat", "float")

        def on_pv(ts, data, _):
            with self.lock:
                self._pv = (ts, torch.tensor([data["stateEstimate.x"], data["stateEstimate.y"], data["stateEstimate.z"]]),
                            torch.tensor([data["stateEstimate.vx"], data["stateEstimate.vy"], data["stateEstimate.vz"]]),
                            time.monotonic())

        def on_q(ts, data, _):
            with self.lock:
                self._q = (ts, torch.tensor([data["stateEstimate.qw"], data["stateEstimate.qx"],
                                             data["stateEstimate.qy"], data["stateEstimate.qz"]]), time.monotonic())

        def on_bat(ts, data, _):
            self.vbat = data["pm.vbat"]

        for lc, cb in ((pv, on_pv), (q, on_q), (bat, on_bat)):
            self.cf.log.add_config(lc)
            lc.data_received_cb.add_callback(cb)
            lc.start()
        self._logs = (pv, q, bat)

    def _start_logs_compressed(self):
        """One 16-byte log block per 10 ms: position, velocity and attitude arrive in the SAME packet, so they are
        always consistent and one radio packet per tick (instead of two) carries the whole state."""
        from cflib.crazyflie.log import LogConfig
        z = LogConfig(name="sf_stateZ", period_in_ms=10)
        for v in ("x", "y", "z", "vx", "vy", "vz"):
            z.add_variable(f"stateEstimateZ.{v}", "int16_t")
        z.add_variable("stateEstimateZ.quat", "uint32_t")
        bat = LogConfig(name="sf_bat", period_in_ms=500)
        bat.add_variable("pm.vbat", "float")

        def on_z(ts, data, _):
            pos = torch.tensor([data["stateEstimateZ.x"], data["stateEstimateZ.y"], data["stateEstimateZ.z"]],
                               dtype=torch.float32) * 1e-3
            vel = torch.tensor([data["stateEstimateZ.vx"], data["stateEstimateZ.vy"], data["stateEstimateZ.vz"]],
                               dtype=torch.float32) * 1e-3
            quat = torch.tensor(quat_decompress(int(data["stateEstimateZ.quat"])), dtype=torch.float32)
            now = time.monotonic()
            with self.lock:
                self._pv = (ts, pos, vel, now)
                self._q = (ts, quat, now)

        def on_bat(ts, data, _):
            self.vbat = data["pm.vbat"]

        for lc, cb in ((z, on_z), (bat, on_bat)):
            self.cf.log.add_config(lc)
            lc.data_received_cb.add_callback(cb)
            lc.start()
        self._logs = (z, bat)

    def _mocap_loop(self):
        import motioncapture
        typ, host, body = self.mocap
        mc = motioncapture.connect(typ, {"hostname": host})
        while not self._stop.is_set():
            mc.waitForNextFrame()
            for name, obj in mc.rigidBodies.items():
                if name == body:
                    p, r = obj.position, obj.rotation
                    self.cf.extpos.send_extpose(p[0], p[1], p[2], r.x, r.y, r.z, r.w)

    def _wait_converged(self, timeout=20.0):
        """Kalman position variance stable for 10 samples (cflib's standard LPS example)."""
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncLogger import SyncLogger
        lc = LogConfig(name="sf_kvar", period_in_ms=500)
        for v in ("varPX", "varPY", "varPZ"):
            lc.add_variable(f"kalman.{v}", "float")
        hist = {k: [1000.0] * 10 for k in ("varPX", "varPY", "varPZ")}
        t0 = time.monotonic()
        print("waiting for the position estimate to converge (keep the drone still) ...", flush=True)
        with SyncLogger(self.scf, lc) as logger:
            for _, data, _ in logger:
                for k in hist:
                    hist[k].append(data[f"kalman.{k}"])
                    hist[k].pop(0)
                if all(max(h) - min(h) < 0.001 for h in hist.values()):
                    print("estimate converged", flush=True)
                    return
                if time.monotonic() - t0 > timeout:
                    raise RuntimeError("Kalman estimate did not converge: anchors off / LPS misconfigured")

    def _supervisor_states(self):
        sup = getattr(self.cf, "supervisor", None)
        if sup is None:
            return None
        try:
            return [str(x) for x in sup.read_state_list()]
        except Exception:
            return None

    def _arm(self, do_arm: bool):
        """Newer firmware may need an explicit arming request (harmless when it auto-arms)."""
        try:
            sup = getattr(self.cf, "supervisor", None)
            (sup or self.cf.platform).send_arming_request(do_arm)
        except Exception as e:
            print("arming request failed:", e)

    # rate-PID gains the policy was trained against (PIDRateController in the simulator = stock CF2 firmware)
    TRAINED_GAINS = {"roll_kp": 250.0, "roll_ki": 500.0, "roll_kd": 2.5, "pitch_kp": 250.0, "pitch_ki": 500.0,
                     "pitch_kd": 2.5, "yaw_kp": 120.0, "yaw_ki": 16.7, "yaw_kd": 0.0}

    def _check_gains(self):
        bad = []
        for k, want in self.TRAINED_GAINS.items():
            try:
                got = float(self.cf.param.get_value(f"pid_rate.{k}"))
            except Exception as e:
                print(f"could not read pid_rate.{k}: {e}")
                continue
            if abs(got - want) > 1e-3 * max(1.0, abs(want)):
                bad.append(f"{k}={got:g} (trained {want:g})")
        if bad:
            msg = ("rate-PID gains differ from training: " + ", ".join(bad) +
                   ". Flash the authors' firmware or reset the persistent params (cfclient), or pass "
                   "--allow-gain-mismatch if you know what you are doing.")
            if not self.allow_gain_mismatch:
                raise RuntimeError(msg)
            print("WARNING:", msg)
        else:
            print("rate-PID gains match training (250/500/2.5, 120/16.7/0)", flush=True)

    def start(self, arm: bool = True):
        self._set("stabilizer.estimator", 2)      # Kalman
        self._set("stabilizer.controller", 1)     # PID (the rate PID the simulator replicates)
        for ax in ("Roll", "Pitch", "Yaw"):
            self._set(f"flightmode.stabMode{ax}", 0)   # RPYT commander in rate mode
        self._check_gains()
        if self.mocap:
            self._set("locSrv.extPosStdDev", 1e-3)   # authors' crazyflies.yaml
            self._set("locSrv.extQuatStdDev", 0.05)
            self._mocap_thread = threading.Thread(target=self._mocap_loop, daemon=True)
            self._mocap_thread.start()
            time.sleep(0.5)
        if self.reset_estimator:
            import math
            self._set("kalman.initialYaw", math.radians(self.start_yaw_deg))   # radians, used at reset
            time.sleep(0.2)
            self._set("kalman.resetEstimation", 1)
            time.sleep(0.1)
            self._set("kalman.resetEstimation", 0)
            self._wait_converged()
        self._start_logs()
        t_end = time.monotonic() + 3.0
        while (self._pv is None or self._q is None) and time.monotonic() < t_end:
            time.sleep(0.02)
        if self._pv is None or self._q is None:
            raise RuntimeError("no stateEstimate log data received")
        if self.ground_z == "auto":
            zs, t_end = [], time.monotonic() + 1.5
            while time.monotonic() < t_end:
                with self.lock:
                    zs.append(float(self._pv[1][2]))
                time.sleep(0.02)
            zs.sort()
            z0 = zs[len(zs) // 2]                     # median over 1.5 s
            spread = zs[int(0.9 * (len(zs) - 1))] - zs[int(0.1 * (len(zs) - 1))]
            if abs(z0) > self.max_ground_offset:
                raise RuntimeError(f"ground z estimate {z0:+.2f} m is more than {self.max_ground_offset} m off: "
                                   "drone not on the floor, or anchor z coordinates wrong")
            self.z_offset = z0
            print(f"ground zeroing: drone on the floor reads z = {z0:+.3f} m (spread {spread:.3f} m); "
                  f"subtracting it -> heights are now relative to the floor", flush=True)
        else:
            self.z_offset = float(self.ground_z)
        t_end = time.monotonic() + 2.0
        while self.vbat is None and time.monotonic() < t_end:
            time.sleep(0.05)
        print(f"battery {self.vbat:.2f} V" if self.vbat else "battery: no reading", flush=True)
        if not arm:                                   # --check: never arm, never send setpoints
            return
        if self.vbat is not None and self.vbat < self.min_vbat_start:
            raise RuntimeError(f"battery {self.vbat:.2f} V < {self.min_vbat_start} V: charge it")
        self._arm(True)
        time.sleep(1.0)
        st = self._supervisor_states()
        if st is not None:
            print("supervisor:", st, flush=True)
            if any(k in " ".join(st).lower() for k in ("locked", "crashed", "tumbled")):
                raise RuntimeError("drone is LOCKED/CRASHED/TUMBLED: power-cycle it, put it flat, retry")
        for _ in range(20):                           # unlock RPYT thrust lock
            self.cf.commander.send_setpoint(0.0, 0.0, 0.0, 0)
            time.sleep(0.02)

    # ---------------------------------------------------------------- interface
    def get_state(self) -> State:
        with self.lock:
            pv, q = self._pv, self._q
        now = time.monotonic()
        age = now - min(pv[3], q[2])
        pos = pv[1].clone().float()
        pos[2] -= self.z_offset
        return State(t=pv[0] * 1e-3, pos=pos, quat=q[1].clone().float(), vel=pv[2].clone().float(),
                     valid=age < self.stale_timeout, age=age, extra={"vbat": self.vbat, "z_offset": self.z_offset})

    def send(self, cmd: CTBR):
        self.cf.commander.send_setpoint(cmd.roll_rate, cmd.pitch_rate, -cmd.yaw_rate, int(cmd.thrust_pwm))

    def stop_motors(self):
        for _ in range(10):
            self.cf.commander.send_setpoint(0.0, 0.0, 0.0, 0)
            time.sleep(0.01)
        self.cf.commander.send_stop_setpoint()
        try:
            self.cf.commander.send_notify_setpoint_stop()
        except Exception:
            pass
        self._arm(False)

    def close(self):
        self._stop.set()
        try:
            for lc in getattr(self, "_logs", ()):
                lc.stop()
        finally:
            self.scf.close_link()
