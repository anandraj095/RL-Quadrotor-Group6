"""Software-in-the-loop backend: our PyTorch Crazyflie simulator (SimpleFlight_H100) + the authors' firmware
PID rate-controller replica, wrapped in the same Backend interface as the real drone. Lets you run the exact
flight script (take-off, tracking, landing, safety, logging) before touching hardware.

Realism knobs (all default to the training conditions except the floor):
    pos_noise / att_noise : Gaussian noise on the "mocap" position (m) and attitude (rad)
    latency_steps         : state delay in control ticks
    vel_mode              : 'true' (simulator velocity) | 'fd' (finite difference of the noisy positions,
                            which is what the authors' crazyswarm deploy code does)
    mass_scale            : multiply the drone mass (e.g. 29/32.1 for a light Crazyflie 2.0)
A flat floor at z = 0 is added (the training sim has none) so take-off/landing can be simulated.
Needs the `simpleflight` conda env (omni_drones from SimpleFlight_H100). CPU is enough.
"""
import collections
import math
import os
import sys

import torch

from .base import Backend, State, CTBR

SF = os.path.expanduser(os.environ.get("SF_H100_ROOT", "~/projects/SimpleFlight_H100/SimpleFlight"))


class SimBackend(Backend):
    name = "sim"

    def __init__(self, start_pos=(0.0, 0.0, 0.0), start_yaw_deg=0.0, pos_noise=0.0, att_noise=0.0, latency_steps=0,
                 vel_mode="true", mass_scale=1.0, realtime=False, seed=0, vel_alpha=1.0):
        if SF not in sys.path:
            sys.path.insert(0, SF)
        from omni_drones.envs.torch_sim.drone import TorchCrazyflie
        from omni_drones.controllers import PIDRateController

        torch.manual_seed(seed)
        self.drone = TorchCrazyflie(num_envs=1, dt=self.dt, device="cpu")
        self.drone.initialize()
        if mass_scale != 1.0:
            self.drone.masses *= mass_scale
            self.drone.gravity = self.drone.masses * self.drone.g
        self.ctrl = PIDRateController(self.dt, 9.81, self.drone.params)
        self.pos_noise, self.att_noise = pos_noise, att_noise
        self.vel_mode, self.realtime, self.vel_alpha = vel_mode, realtime, vel_alpha
        self.buf = collections.deque(maxlen=latency_steps + 1)
        self.t = 0.0
        self.reset_pid = True
        self.cmd = CTBR(0.0, 0.0, 0.0, 0)
        self._last_meas = None
        ids = torch.tensor([0])
        self.drone._reset_idx(ids, train=False)
        self.drone.set_world_poses(torch.tensor([start_pos], dtype=torch.float32),
                                   torch.tensor([[math.cos(math.radians(start_yaw_deg) / 2), 0.0, 0.0,
                                                  math.sin(math.radians(start_yaw_deg) / 2)]]), ids)
        self.drone.set_velocities(torch.zeros(1, 6), ids)
        self.drone.throttle.zero_()  # motors off on the ground
        self._measure()

    # ---------------------------------------------------------------- interface
    def start(self):
        pass

    def now(self):
        return self.t

    def wait_tick(self):
        """Advance the simulation by one control period with the last command (instead of sleeping)."""
        self._physics_step()
        if self.realtime:
            return super().wait_tick()
        return 0.0

    def send(self, cmd: CTBR):
        self.cmd = cmd

    def stop_motors(self):
        self.cmd = CTBR(0.0, 0.0, 0.0, 0)

    def get_state(self) -> State:
        t, pos, quat, vel_true = self.buf[0]
        if self.vel_mode == "fd":
            if self._last_meas is None or t <= self._last_meas[0]:
                vel = self._last_vel if self._last_meas is not None else torch.zeros(3)
            else:
                fd = (pos - self._last_meas[1]) / (t - self._last_meas[0])
                prev = self._last_vel if self._last_meas is not None else fd
                vel = self.vel_alpha * fd + (1 - self.vel_alpha) * prev   # same EMA as CrazyswarmBackend
            self._last_meas, self._last_vel = (t, pos), vel
        else:
            vel = vel_true
        return State(t=t, pos=pos.clone(), quat=quat.clone(), vel=vel.clone(), valid=True, age=self.t - t)

    # ---------------------------------------------------------------- internals
    def _physics_step(self):
        d = self.drone
        state = d.get_state()[..., :13]
        c = self.cmd
        if c.thrust_pwm <= 0:
            cmds = -torch.ones(1, 1, 4)   # motors off
            self.reset_pid = True
        else:
            rate = torch.tensor([[[c.roll_rate, c.pitch_rate, c.yaw_rate]]])
            thrust = torch.tensor([[[float(min(c.thrust_pwm, 60000))]]])  # firmware MAX_THRUST
            cmds, _ = self.ctrl(state, target_rate=rate, target_thrust=thrust,
                                reset_pid=torch.tensor([[self.reset_pid]]))
            self.reset_pid = False
        d.apply_action(torch.nan_to_num(cmds, 0.0))
        d.step_physics(self.dt)
        # floor
        if d.pos[0, 0, 2] < 0.0:
            d.pos[0, 0, 2] = 0.0
            d.vel[..., :] = torch.where(d.vel[..., 2:3] < 0, torch.zeros_like(d.vel), d.vel)
            d.ang_vel_b.zero_()
            d.vel[..., 3:] = 0.0
        self.t += self.dt
        self._measure()

    def _measure(self):
        d = self.drone
        d.get_state()
        pos = d.pos[0, 0].clone() + torch.randn(3) * self.pos_noise
        quat = d.rot[0, 0].clone()
        if self.att_noise > 0:
            dv = torch.randn(3) * self.att_noise
            dq = torch.cat([torch.ones(1), dv / 2])
            quat = _qmul(quat, dq / dq.norm())
        self.buf.append((self.t, pos, quat, d.vel[0, 0, :3].clone()))

    @property
    def true_pos(self):
        return self.drone.pos[0, 0].clone()


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
