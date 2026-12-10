"""Reference trajectories for the tracking experiments.

Two parameter presets:
  * "real" (default): what the authors flew on the real Crazyflie
        crazyswarm_SimpleFlight/crazyflie_examples/fake/track.py (figure-eight)  and  fake/datt.py (poly/zigzag/star)
  * "sim": the training-repo evaluation settings (omni_drones/envs/single/track.py, use_eval=1)
They differ only for poly (scale 1.0 vs 2.5); the real preset matches the paper's "0 to 1 m/s".
Pentagram is flown at two speeds in the paper (Tab. III): pentagram_slow 0.5 m/s, pentagram_fast 1.0 m/s.

All trajectories are centred at origin (0, 0, 1) m (same as training), i.e. they fly at 1 m height around
the world origin of your motion-capture / positioning frame. Use --origin to shift if needed.
"""
from dataclasses import dataclass
import math

import torch

from .traj_utils.lemniscate import Lemniscate
from .traj_utils.chained_polynomial import ChainedPolynomial
from .traj_utils.zigzag import RandomZigzag
from .traj_utils.pointed_star import NPointedStar

FIG8_PERIOD = {"fig8_slow": 15.0, "fig8_normal": 5.5, "fig8_fast": 3.5}
NAMES = ["hover", "fig8_slow", "fig8_normal", "fig8_fast", "poly", "zigzag", "pentagram_slow", "pentagram_fast"]
# authors' real-flight durations: figure-eight 3500 steps, arbitrary trajectories 2000 steps (dt = 0.01 s)
DEFAULT_DURATION = {"hover": 10.0, "fig8_slow": 35.0, "fig8_normal": 35.0, "fig8_fast": 35.0,
                    "poly": 20.0, "zigzag": 20.0, "pentagram_slow": 20.0, "pentagram_fast": 20.0}


class _Hover:
    def __init__(self, origin):
        self.origin = origin

    def pos(self, t):
        return self.origin.expand(t.shape[0], 3).clone()


@dataclass
class Reference:
    name: str
    ref: object
    t0: float
    origin: torch.Tensor

    def pos(self, t: float) -> torch.Tensor:
        """single time -> [3]"""
        return self.ref.pos(torch.tensor([self.t0 + t], dtype=torch.float32))[0].float()

    def future(self, step: int, dt: float, steps: int = 10, step_size: int = 5) -> torch.Tensor:
        """Targets at times t0 + (step + step_size*k)*dt, k=0..steps-1 -> [steps, 3] (exact training formula)."""
        ks = step + step_size * torch.arange(steps)
        t = self.t0 + ks.float() * dt
        return torch.stack([self.ref.pos(t[i:i + 1])[0] for i in range(steps)], 0).float()

    def future_warped(self, tau: float, rate: float, dt: float, steps: int = 10, step_size: int = 5) -> torch.Tensor:
        """Like future(), but on a warped clock: current reference time t0 + tau*dt, look-ahead points spaced
        step_size*rate steps (the reference as if flown at `rate` x its speed). tau=k, rate=1 == future(k)."""
        t = self.t0 + (tau + step_size * rate * torch.arange(steps).float()) * dt
        return torch.stack([self.ref.pos(t[i:i + 1])[0] for i in range(steps)], 0).float()

    def sample(self, duration: float, dt: float = 0.01) -> torch.Tensor:
        n = int(round(duration / dt)) + 1
        return torch.stack([self.pos(i * dt) for i in range(n)], 0)


def make_reference(name: str, preset: str = "real", seed: int = 0, origin=(0.0, 0.0, 1.0)) -> Reference:
    if name not in NAMES:
        raise ValueError(f"unknown trajectory {name}; choose from {NAMES}")
    origin = torch.tensor(origin, dtype=torch.float32)
    torch.manual_seed(seed)  # poly / zigzag are random; the seed makes a flight reproducible
    t0 = 0.0
    if name == "hover":
        ref = _Hover(origin)
    elif name in FIG8_PERIOD:
        T = FIG8_PERIOD[name]
        ref = Lemniscate(T=T, origin=origin)
        t0 = T / 4.0  # starts at the origin, moving along -x (same as training eval and real flights)
    elif name == "poly":
        ref = ChainedPolynomial(num_trajs=1, scale=1.0 if preset == "real" else 2.5, use_y=True,
                                min_dt=1.5, max_dt=4.0, degree=5, origin=origin, device="cpu")
    elif name == "zigzag":
        ref = RandomZigzag(num_trajs=1, max_D=[1.0, 1.0, 0.0], min_dt=1.0, max_dt=1.5,
                           diff_axis=True, origin=origin, device="cpu")
    elif name.startswith("pentagram"):
        ref = NPointedStar(num_trajs=1, num_points=5, origin=origin,
                           speed=0.5 if name == "pentagram_slow" else 1.0, radius=0.7, device="cpu")
    return Reference(name, ref, t0, origin)


def describe(ref: Reference, duration: float, dt: float = 0.01) -> dict:
    p = ref.sample(duration, dt)
    v = (p[1:] - p[:-1]) / dt
    return {"start": p[0].tolist(), "min": p.min(0).values.tolist(), "max": p.max(0).values.tolist(),
            "max_speed": float(v.norm(dim=-1).max()), "length_m": float((p[1:] - p[:-1]).norm(dim=-1).sum())}
