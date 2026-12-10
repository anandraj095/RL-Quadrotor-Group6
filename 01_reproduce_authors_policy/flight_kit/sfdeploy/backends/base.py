"""Backend interface + the single place where a policy action becomes a Crazyflie command.

Policy action a = tanh(mean) in [-1, 1]^4 (SimpleFlight PIDRateController convention):
    body-rate setpoint (deg/s, FLU body frame, = gyro axes) = a[0:3] * 180
    thrust setpoint (PWM, 0..65535)                         = clamp((a[3] + 1) / 2, 0, 0.9) * 2^16
This is exactly what the simulator's firmware-PID replica received in training
(omni_drones/utils/torchrl/transforms.py::PIDRateController, crazyflie.yaml: max_thrust_ratio 0.9).

How each backend turns that into a legacy RPYT packet is documented in the backend itself and checked by
tests/test_command_chain.py.
"""
from dataclasses import dataclass, field
import time
from typing import Optional

import torch

RATE_SCALE_DEG = 180.0   # target_clip = 1.0 in crazyflie.yaml
MAX_THRUST_RATIO = 0.9   # crazyflie.yaml / authors' deploy scripts
MIN_THRUST_RATIO = 0.0
MODEL_MASS = 0.0321      # kg, SysID mass used in training (crazyflie.yaml)
# PWM at which the MODEL hovers (0.6328 * 2^16; authors' comment in transforms.py, and measured with hover.pt in
# the PyTorch sim: 41470). A real drone that hovers at P PWM needs thrust_scale = P / MODEL_HOVER_PWM.
MODEL_HOVER_PWM = 0.6328 * 2 ** 16


@dataclass
class State:
    t: float                    # backend time stamp of the measurement (s)
    pos: torch.Tensor           # [3] world, m
    quat: torch.Tensor          # [4] (w, x, y, z)
    vel: torch.Tensor           # [3] world, m/s
    valid: bool = True
    age: float = 0.0            # s since this measurement arrived (staleness)
    extra: dict = field(default_factory=dict)


@dataclass
class CTBR:
    roll_rate: float    # deg/s, FLU body x (gyro.x)
    pitch_rate: float   # deg/s, FLU body y (gyro.y)
    yaw_rate: float     # deg/s, FLU body z (gyro.z)
    thrust_pwm: int     # 0..65535 (firmware additionally caps at 60000)

    def as_list(self):
        return [self.roll_rate, self.pitch_rate, self.yaw_rate, float(self.thrust_pwm)]


def action_to_ctbr(a: torch.Tensor, thrust_scale: float = 1.0) -> CTBR:
    """a: [4] policy action in [-1, 1] (already tanh'ed).

    thrust_scale = 1.0 reproduces the authors exactly. Use real_mass / 0.0321 only if your drone's take-off
    mass is clearly different from the model (see README, "Crazyflie 2.0 notes")."""
    a = a.detach().reshape(-1).float().cpu()
    rates = (a[:3].clamp(-1, 1) * RATE_SCALE_DEG).tolist()
    thr = float(((a[3] + 1.0) / 2.0).clamp(MIN_THRUST_RATIO, MAX_THRUST_RATIO)) * thrust_scale
    thr = min(max(thr, 0.0), MAX_THRUST_RATIO)
    return CTBR(rates[0], rates[1], rates[2], int(thr * 2 ** 16))


class Backend:
    """Implementations: sim.SimBackend, cflib_backend.CflibBackend, crazyswarm.CrazyswarmBackend."""
    name = "base"
    dt = 0.01  # control period (100 Hz, as in training and the authors' deploy scripts)

    def start(self):
        """Connect, put the firmware in CTBR (rate) mode, unlock thrust with zero-thrust packets."""
        raise NotImplementedError

    def get_state(self) -> State:
        raise NotImplementedError

    def send(self, cmd: CTBR):
        raise NotImplementedError

    def stop_motors(self):
        """Zero thrust / stop streaming. Called at the end and on emergencies."""
        raise NotImplementedError

    def close(self):
        pass

    def now(self) -> float:
        return time.monotonic()

    # 100 Hz pacing with absolute deadlines (no drift); returns the overrun in seconds (0 if on time)
    def wait_tick(self) -> float:
        if not hasattr(self, "_next_tick"):
            self._next_tick = time.monotonic()
        self._next_tick += self.dt
        delay = self._next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
            return 0.0
        if delay < -0.1:  # far behind: resync instead of bursting
            self._next_tick = time.monotonic()
        return -delay
