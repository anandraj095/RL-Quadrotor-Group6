"""Observation builders: exact replicas of what the policies saw in training / in the authors' deploy code.

State convention (same as SimpleFlight / Isaac):
    pos  [3]  world frame (ENU / z up), metres
    quat [4]  (w, x, y, z), body -> world, Crazyflie body frame x forward, y left, z up
    vel  [3]  world-frame linear velocity, m/s

Track policy (deploy.pt), 42 dims  -- omni_drones/envs/single/track.py::_compute_state_and_obs and
crazyswarm_SimpleFlight fake/track.py::_compute_state_and_obs:
    rpos  = target_pos[k] - pos   for k = 0..9, target_pos[k] = ref(t0 + (step + 5k) * dt)   (30, flattened k-major)
    vel   world linear velocity                                                              (3)
    R     heading, lateral, up = columns 0,1,2 of the rotation matrix                       (9)

Hover policy (hover.pt), 23 dims -- crazyswarm_SimpleFlight fake/hover.py (time encoding is fed as zeros
by the authors' deploy code):
    rpos(3), quat(4), vel(3), heading/lateral/up(9), zeros(4)
"""
import torch

FUTURE_STEPS = 10
STEP_SIZE = 5  # future reference points are 5 control steps (0.05 s) apart


def quat_axes(q: torch.Tensor) -> torch.Tensor:
    """q (w,x,y,z) [..., 4] -> concat(heading, lateral, up) [..., 9] = rotation-matrix columns 0,1,2."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    c1 = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    c2 = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return torch.cat([c0, c1, c2], -1)


def canonical_quat(q: torch.Tensor) -> torch.Tensor:
    """Authors' tf_swarm.py flips q so that w >= 0 (matters only for the hover policy, which sees raw q)."""
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.where(q[..., :1] < 0, -q, q)


def track_obs(pos, quat, vel, future_targets) -> torch.Tensor:
    """pos/vel [3], quat [4], future_targets [10, 3] -> obs [1, 1, 42] (env, agent, dim)."""
    rpos = (future_targets - pos.unsqueeze(0)).reshape(-1)
    obs = torch.cat([rpos, vel, quat_axes(quat)], -1)
    return obs.reshape(1, 1, -1).float()


def yaw_of(quat) -> float:
    """Heading (rad) of the body x-axis in the world frame."""
    w, x, y, z = [float(v) for v in quat]
    import math
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotate_world_yaw(pos, quat, vel, target, yaw0):
    """Express the state in a world frame turned by yaw0 about z (gravity unchanged, so the dynamics are identical).
    A drone at heading yaw0 then looks like heading 0 to a policy that always turns back to heading 0."""
    import math
    c, s_ = math.cos(-yaw0), math.sin(-yaw0)
    R = torch.tensor([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]], dtype=pos.dtype)
    qz = torch.tensor([math.cos(-yaw0 / 2), 0.0, 0.0, math.sin(-yaw0 / 2)], dtype=quat.dtype)
    w1, x1, y1, z1 = qz.unbind(-1); w2, x2, y2, z2 = quat.unbind(-1)
    q = torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)
    return R @ pos, q, R @ vel, R @ target


def hover_obs(pos, quat, vel, target, yaw0: float = 0.0) -> torch.Tensor:
    """pos/vel/target [3], quat [4] -> obs [1, 1, 23]. yaw0 != 0: the hover policy holds heading yaw0
    instead of turning back to world heading 0 (see Flight._land)."""
    if yaw0:
        pos, quat, vel, target = rotate_world_yaw(pos, quat, vel, target, yaw0)
    q = canonical_quat(quat)
    obs = torch.cat([target - pos, q, vel, quat_axes(q), torch.zeros(4)], -1)
    return obs.reshape(1, 1, -1).float()
