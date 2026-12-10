"""Sign-convention test: policy action -> what the Crazyflie rate PID actually tracks, for both hardware backends.

Each hop is emulated from the source code it comes from:
  crazyflie_py.cmdVel           crazyswarm_SimpleFlight/crazyflie_py/crazyflie_py/crazyflie.py
                                    Twist(linear.x=pitch, linear.y=roll, angular.z=yawrate, linear.z=thrust)
  cflib crazyflie_server        crazyswarm_SimpleFlight/crazyflie/scripts/crazyflie_server.py::_cmd_vel_legacy_changed
                                    roll=linear.y, pitch=-linear.x, yawrate=angular.z, thrust=min(max(z,0),60000)
  cflib Commander.send_setpoint cflib/crazyflie/commander.py: struct.pack('<fffH', roll, -pitch, yawrate, thrust)
  firmware RPYT (rate mode)     crazyflie-firmware/src/modules/src/crtp_commander_rpyt.c:
                                    rate.roll = roll, rate.pitch = pitch, rate.yaw = -yaw ("legacy rate input is inverted")
  firmware rate PID             controller_pid.c: attitudeControllerCorrectRatePID(gyro.x, -gyro.y, gyro.z, ...)
                                    => gyro tracks (rate.roll, -rate.pitch, rate.yaw)
The simulator's PID (training) makes the FLU body rate (= gyro) track a[0:3]*180. Both paths must match it.

Run:  python -m pytest tests/  (or python tests/test_command_chain.py)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from sfdeploy.backends.base import action_to_ctbr  # noqa: E402
from sfdeploy.backends.crazyswarm import CrazyswarmBackend  # noqa: E402  (imports rclpy lazily)
from sfdeploy.backends.cflib_backend import CflibBackend  # noqa: E402


def cflib_pack(roll, pitch, yawrate, thrust):
    return roll, -pitch, yawrate, thrust


def firmware_tracked_gyro(packet):
    roll, pitch, yaw, thrust = packet
    if thrust == 0:
        return None
    rate = (roll, pitch, -yaw)                  # crtp_commander_rpyt.c
    return (rate[0], -rate[1], rate[2]), thrust  # controller_pid.c measured (gyro.x, -gyro.y, gyro.z)


class FakeSwarmCf:
    def __init__(self):
        self.packets = []

    def cmdVel(self, roll, pitch, yawrate, thrust):
        twist = dict(lx=pitch, ly=roll, az=yawrate, lz=thrust)                      # crazyflie_py
        r, p, y = twist["ly"], -twist["lx"], twist["az"]                            # cflib server
        t = int(min(max(twist["lz"], 0), 60000))
        self.packets.append(cflib_pack(r, p, y, t))                                 # cflib


class FakeCommander:
    def __init__(self):
        self.packets = []

    def send_setpoint(self, roll, pitch, yawrate, thrust):
        self.packets.append(cflib_pack(roll, pitch, yawrate, thrust))


def _check(packets, a):
    expect = action_to_ctbr(a)
    gyro, thrust = firmware_tracked_gyro(packets[-1])
    want = (expect.roll_rate, expect.pitch_rate, expect.yaw_rate)
    assert all(abs(g - w) < 1e-4 for g, w in zip(gyro, want)), (gyro, want)
    assert thrust == expect.thrust_pwm


def test_action_scaling():
    c = action_to_ctbr(torch.tensor([1.0, -0.5, 0.25, 0.0]))
    assert (c.roll_rate, c.pitch_rate, c.yaw_rate) == (180.0, -90.0, 45.0)
    assert c.thrust_pwm == int(0.5 * 2 ** 16)
    assert action_to_ctbr(torch.tensor([0, 0, 0, 1.0])).thrust_pwm == int(0.9 * 2 ** 16)   # max_thrust_ratio
    assert action_to_ctbr(torch.tensor([0, 0, 0, -1.0])).thrust_pwm == 0
    assert action_to_ctbr(torch.tensor([0, 0, 0, 0.0]), thrust_scale=0.9).thrust_pwm == int(0.45 * 2 ** 16)


def test_crazyswarm_chain():
    b = CrazyswarmBackend.__new__(CrazyswarmBackend)
    b.cf = FakeSwarmCf()
    for a in torch.tensor([[0.3, -0.2, 0.1, 0.2], [-0.7, 0.6, -0.5, -0.1], [0.0, 1.0, 0.0, 0.5]]):
        b.send(action_to_ctbr(a))
        _check(b.cf.packets, a)


def test_cflib_chain():
    b = CflibBackend.__new__(CflibBackend)
    b.cf = type("CF", (), {})()
    b.cf.commander = FakeCommander()
    for a in torch.tensor([[0.3, -0.2, 0.1, 0.2], [-0.7, 0.6, -0.5, -0.1], [0.0, 1.0, 0.0, 0.5]]):
        b.send(action_to_ctbr(a))
        _check(b.cf.commander.packets, a)


def test_authors_swarm_act_equivalence():
    """Our crazyswarm send() must produce the same cmdVel call as the authors' tf_swarm.Swarm.act."""
    a = torch.tensor([0.31, -0.42, 0.13, 0.27])
    # authors: cf.cmdVel(a0*180, -a1*180, -a2*180, clamp((a3+1)/2, 0, 0.9) * 2**16)
    authors = (float(a[0]) * 180, -float(a[1]) * 180, -float(a[2]) * 180, float(min(0.9, (a[3] + 1) / 2)) * 2 ** 16)
    calls = []
    b = CrazyswarmBackend.__new__(CrazyswarmBackend)
    b.cf = type("CF", (), {"cmdVel": lambda self, *x: calls.append(x)})()
    b.send(action_to_ctbr(a))
    ours = calls[-1]
    assert all(abs(x - y) < 1e-3 for x, y in zip(ours[:3], authors[:3])), (ours, authors)
    assert abs(ours[3] - authors[3]) <= 1.0  # int truncation


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
