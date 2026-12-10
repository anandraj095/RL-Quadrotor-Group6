"""Authors' deployment path: ROS 2 + crazyswarm_SimpleFlight (their Crazyswarm2 fork) + motion capture.

Same mechanics as crazyswarm_SimpleFlight/crazyflie_examples/fake/swarm/tf_swarm.py:
  * state: pose of the rigid body from /tf (published by motion_capture_tracking), velocity by finite
    differencing consecutive poses with their header stamps (no filter), quaternion flipped to w >= 0;
  * command: cf.cmdVel(roll, -pitch, -yaw, thrust) -> /cfX/cmd_vel_legacy -> crazyflie_server.

IMPORTANT: launch the server with `backend:=cflib` (as the authors do). Chain of sign flips:
    cmdVel(r, -p, -y)  -> Twist(linear.x=-p, linear.y=r, angular.z=-y)
    cflib server       -> send_setpoint(roll=r, pitch=+p, yawrate=-y)        (crazyflie/scripts/crazyflie_server.py)
    cflib              -> packet (r, -p, -y)                                 (cflib commander packs -pitch)
    firmware RPYT      -> rate setpoints (r, -p, +y); the PID measures (gyro.x, -gyro.y, gyro.z)
  => gyro tracks (r, p, y) in FLU = exactly the simulator's convention. The C++ backend (backend:=cpp) does not
     negate pitch inside crazyflie_cpp, so pitch would be reversed: do not use it with this script.
Requires (on the flight laptop): ROS 2 sourced, the fork's workspace sourced (crazyflie_py, crazyflie_interfaces).
"""
import time

import torch

from .base import Backend, State, CTBR


class CrazyswarmBackend(Backend):
    name = "crazyswarm"

    def __init__(self, cf_name=None, vel_alpha=1.0, stale_timeout=0.1):
        import rclpy
        from rclpy.node import Node
        from tf2_msgs.msg import TFMessage
        from crazyflie_py import Crazyswarm

        self.rclpy = rclpy
        self.swarm = Crazyswarm()                       # initialises rclpy, reads crazyflies.yaml
        self.timeHelper = self.swarm.timeHelper
        cfs = self.swarm.allcfs.crazyflies
        if cf_name is None:
            if len(cfs) != 1:
                raise RuntimeError(f"{len(cfs)} Crazyflies enabled; pass --cf-name")
            self.cf = cfs[0]
        else:
            self.cf = next(c for c in cfs if c.prefix.strip("/") == cf_name)
        self.frame = self.cf.prefix.strip("/")           # tf child_frame_id == mocap rigid-body name == cf name
        self.vel_alpha = vel_alpha                       # 1.0 = authors (raw finite difference)
        self.stale_timeout = stale_timeout
        self._pose = None                                # (stamp, pos, quat, arrival_time)
        self._prev = None
        self._vel = torch.zeros(3)

        backend = self

        class _TF(Node):
            def __init__(self):
                super().__init__("sf_deploy_tf")
                self.create_subscription(TFMessage, "/tf", backend._on_tf, 10)

        self.node = _TF()

    def _on_tf(self, msg):
        for tf in msg.transforms:
            if tf.child_frame_id != self.frame:
                continue
            st = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
            p, r = tf.transform.translation, tf.transform.rotation
            pos = torch.tensor([p.x, p.y, p.z], dtype=torch.float32)
            quat = torch.tensor([r.w, r.x, r.y, r.z], dtype=torch.float32)
            if quat[0] < 0:
                quat = -quat
            if self._pose is not None and st > self._pose[0]:
                v = (pos - self._pose[1]) / (st - self._pose[0])
                self._vel = self.vel_alpha * v + (1 - self.vel_alpha) * self._vel
            self._pose = (st, pos, quat, time.monotonic())

    # ---------------------------------------------------------------- interface
    def start(self):
        # CTBR mode: legacy RPYT commander interprets roll/pitch/yaw as rates
        for p in ("flightmode.stabModeRoll", "flightmode.stabModePitch", "flightmode.stabModeYaw"):
            self.cf.setParam(p, 0)
        # wait for mocap
        t_end = time.monotonic() + 3.0
        while self._pose is None and time.monotonic() < t_end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
        if self._pose is None:
            raise RuntimeError(f"no /tf for '{self.frame}': is motion_capture_tracking running and is the "
                               f"rigid body named '{self.frame}' in the mocap software?")
        # zero-thrust packets unlock the RPYT thrust lock (authors: Swarm.init)
        for _ in range(20):
            self.cf.cmdVel(0.0, 0.0, 0.0, 0)
            self.timeHelper.sleepForRate(50)

    def get_state(self) -> State:
        # drain everything that arrived (authors call spin_once once, which blocks for the next message)
        self.rclpy.spin_once(self.node, timeout_sec=0.0)
        for _ in range(10):
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
        if self._pose is None:
            return State(0.0, torch.zeros(3), torch.tensor([1.0, 0, 0, 0]), torch.zeros(3), valid=False, age=1e9)
        st, pos, quat, arrived = self._pose
        age = time.monotonic() - arrived
        return State(st, pos.clone(), quat.clone(), self._vel.clone(), valid=age < self.stale_timeout, age=age)

    def send(self, cmd: CTBR):
        self.cf.cmdVel(cmd.roll_rate, -cmd.pitch_rate, -cmd.yaw_rate, int(cmd.thrust_pwm))

    def stop_motors(self):
        for _ in range(10):
            self.cf.cmdVel(0.0, 0.0, 0.0, 0)
            self.timeHelper.sleepForRate(100)
        for _ in range(5):
            self.cf.notifySetpointsStop()
            self.timeHelper.sleepForRate(50)

    def close(self):
        try:
            self.node.destroy_node()
        finally:
            if self.rclpy.ok():
                self.rclpy.shutdown()
