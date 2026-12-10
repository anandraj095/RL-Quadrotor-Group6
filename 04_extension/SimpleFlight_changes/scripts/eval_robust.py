"""
sf_ext: robustness evaluation of a SimpleFlight policy over a thrust-coefficient grid.

For every trajectory in `trajs` one eval env is built with num_envs = len(kf_scales) * reps.
Env i gets KF = KF_0 * kf_scales[i // reps] (set at reset through TorchCrazyflie.overrides).
Rep 0 of each cell is the nominal paper eval (start level at (0,0,1), deterministic policy);
reps 1.. start with a random initial roll/pitch in +-init_tilt*pi (yaw 0) to get a crash *rate*.

Trajectories: the paper's lemniscates from track.py (slow T=15 s, normal T=5.5 s, fast T=3.5 s),
episode = 1000 steps = 10 s, dt = 0.01 s. An episode ends early ("crash") when the position error
exceeds 1 m or z < 0.1 m (the env's own done condition). After its first done an env is masked out.

Metrics per cell (averaged over the reps, error statistics over the steps each env survived):
  mean_err, max_err   position error |p - p_ref| [m]
  crash_rate          fraction of envs that terminated before 1000 steps
  flip_rate           fraction of envs whose body z-axis pointed down (up_z < 0) before termination
  sat_pct             % of steps with commanded thrust ratio > sat_thr (default 0.85; ratio = PWM / 65536
                      after the clamp to max_thrust_ratio = 0.9 used in sim and on the real drone)
  cap_pct             % of steps at the 0.9 thrust cap
  thrust_mean         mean commanded thrust ratio (x 65536 = PWM)
  z_off               mean signed z error (z - z_ref) [m], negative = sagging below the reference

Usage (from SimpleFlight/scripts, PYTHONPATH pointing at the sf_ext copy):
  gpurun python eval_robust.py wandb.mode=disabled wandb.entity=null task.use_eval=1 \
      model_dir=<ckpt> +label=<name> +out_dir=<dir> [+reps=16] [+kf_scales=[...]] [+trajs=[...]]
"""
import json
import os
import time

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from omni_drones import CONFIG_PATH
from omni_drones.learning import MAPPOPolicy
from omni_drones.utils.torch import euler_to_quaternion
from omni_drones.utils.torchrl.transforms import PIDRateController
from torchrl.envs.transforms import TransformedEnv, InitTracker, Compose
from torchrl.envs.utils import step_mdp

DEFAULT_KF = [0.70, 0.75, 0.82, 0.90, 1.00, 1.10]
DEFAULT_TRAJS = ["slow", "normal", "fast"]


def build_env(cfg, traj, num_envs, thrust_scale=1.0, max_ratio=None):
    from omni_drones.envs.torch_sim import TorchEnv
    from omni_drones.controllers import PIDRateController as _PIDRateController
    c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    c.task.use_eval = 1
    period = float(traj[1:]) if traj.startswith("T") else None   # "T4.0" = lemniscate with period 4.0 s
    star = float(traj[1:]) if traj.startswith("P") else None     # "P0.5" = pentagram with speed 0.5 (kit pentagram_slow)
    c.task.eval_traj = "fast" if period else ("pentagram" if star else traj)
    c.task.env.num_envs = num_envs
    c.env.num_envs = num_envs
    base_env = TorchEnv.REGISTRY[c.task.name](c, headless=True)
    if period:
        from omni_drones.envs.utils.lemniscate import Lemniscate
        base_env.ref = Lemniscate(T=period, origin=base_env.origin, device=base_env.device)
        base_env.traj_t0 = torch.ones(num_envs, 1, device=base_env.device) * period / 4
    if star:
        from omni_drones.envs.utils.pointed_star import NPointedStar
        base_env.ref = NPointedStar(num_trajs=num_envs, num_points=5, origin=base_env.origin, speed=star,
                                    radius=0.7, device=base_env.device)
    if max_ratio is not None:
        base_env.drone.params = dict(base_env.drone.params)
        base_env.drone.params["max_thrust_ratio"] = float(max_ratio)
    if thrust_scale != 1.0:
        # deploy-side thrust multiplier (fly.py --thrust-scale s): sent ratio = min(s * r, 0.9). Equivalent in sim:
        # KF x s (applied via the kf override in run_traj) and policy-side cap 0.9 / s.
        base_env.drone.params = dict(base_env.drone.params)
        base_env.drone.params["max_thrust_ratio"] = float(base_env.drone.params["max_thrust_ratio"]) / thrust_scale
    controller = _PIDRateController(c.sim.dt, 9.81, base_env.drone.params).to(base_env.device)
    env = TransformedEnv(base_env, Compose(InitTracker(), PIDRateController(controller))).eval()
    return base_env, env


def build_policy(cfg, env, device):
    agent_spec = env.agent_spec["drone"]
    if cfg.task.get("history_k", 0):
        cfg.algo.actor.hist_dim = 7 * int(cfg.task.history_k)
    policy = MAPPOPolicy(cfg.algo, agent_spec=agent_spec, device=device)
    policy.load_state_dict(torch.load(cfg.model_dir, map_location=device))
    return policy


@torch.no_grad()
def run_traj(cfg, traj, kf_scales, reps, init_tilt, sat_thr, seed, policy=None, thrust_scale=1.0, max_ratio=None):
    n_kf = len(kf_scales)
    E = n_kf * reps
    base_env, env = build_env(cfg, traj, E, thrust_scale, max_ratio)
    dev = base_env.device
    if policy is None:
        policy = build_policy(cfg, env, dev)
    torch.manual_seed(seed)
    kf = torch.tensor(kf_scales, device=dev, dtype=torch.float32).repeat_interleave(reps)
    base_env.drone.overrides["kf_scale"] = kf * thrust_scale
    # initial attitude: rep 0 level, others random roll/pitch
    tilt = (torch.rand(E, 2, device=dev) * 2 - 1) * init_tilt * torch.pi
    tilt[0::reps] = 0.0
    rpy = torch.cat([tilt, torch.zeros(E, 1, device=dev)], -1)
    base_env.init_rpy_dist = _FixedRPY(rpy)

    td = env.reset()
    T = base_env.max_episode_length
    alive = torch.ones(E, dtype=torch.bool, device=dev)
    flipped = torch.zeros(E, dtype=torch.bool, device=dev)
    steps = torch.zeros(E, device=dev)
    err_sum = torch.zeros(E, device=dev); err_max = torch.zeros(E, device=dev)
    zoff_sum = torch.zeros(E, device=dev)
    sat = torch.zeros(E, device=dev); cap = torch.zeros(E, device=dev); thr_sum = torch.zeros(E, device=dev)
    max_ratio = float(base_env.drone.params["max_thrust_ratio"])
    min_ratio = float(base_env.drone.params["min_thrust_ratio"])
    for t in range(T):
        td = policy(td, deterministic=True)
        td = env.step(td)
        a = td[("next", "info", "policy_action")][:, 0, 3]         # tanh thrust action applied in this step
        ratio_pol = ((a + 1) / 2).clamp(min_ratio, max_ratio)
        ratio = ratio_pol * thrust_scale                            # ratio actually sent to the motors (PWM/65536)
        rpos0 = base_env.rpos[:, 0]                                 # ref - pos (same as env tracking error)
        err = rpos0.norm(dim=-1)
        zerr = -rpos0[:, 2]                                         # z - z_ref
        up_z = base_env.drone.up[:, 0, 2]
        done = td[("next", "done")].reshape(E)
        m = alive.float()
        steps += m
        err_sum += err * m; err_max = torch.where(alive, torch.maximum(err_max, err), err_max)
        zoff_sum += zerr * m
        sat += (ratio > sat_thr).float() * m
        cap += (ratio_pol >= max_ratio - 1e-4).float() * m
        thr_sum += ratio * m
        flipped |= alive & (up_z < 0)
        alive &= ~done
        td = step_mdp(td)
        if not alive.any():
            break
    crashed = steps < T
    per_env = {
        "kf_scale": kf.cpu().numpy(), "rep": np.tile(np.arange(reps), n_kf),
        "steps": steps.cpu().numpy(), "crashed": crashed.cpu().numpy(), "flipped": flipped.cpu().numpy(),
        "mean_err": (err_sum / steps.clamp_min(1)).cpu().numpy(), "max_err": err_max.cpu().numpy(),
        "z_off": (zoff_sum / steps.clamp_min(1)).cpu().numpy(),
        "sat_pct": (100 * sat / steps.clamp_min(1)).cpu().numpy(), "cap_pct": (100 * cap / steps.clamp_min(1)).cpu().numpy(),
        "thrust_mean": (thr_sum / steps.clamp_min(1)).cpu().numpy(),
    }
    cells = []
    for i, k in enumerate(kf_scales):
        sl = slice(i * reps, (i + 1) * reps)
        g = {key: v[sl] for key, v in per_env.items()}
        cells.append({
            "traj": traj, "kf_scale": k, "reps": reps,
            "mean_err": float(g["mean_err"].mean()), "max_err": float(g["max_err"].max()),
            "mean_err_nominal": float(g["mean_err"][0]), "steps_nominal": int(g["steps"][0]),
            "crash_rate": float(g["crashed"].mean()), "flip_rate": float(g["flipped"].mean()),
            "sat_pct": float(g["sat_pct"].mean()), "cap_pct": float(g["cap_pct"].mean()),
            "thrust_mean": float(g["thrust_mean"].mean()), "z_off": float(g["z_off"].mean()),
            "mean_steps": float(g["steps"].mean()),
        })
    return cells, per_env, policy


class _FixedRPY:
    """Replaces the env's init_rpy distribution: returns the preset roll/pitch/yaw of the reset envs."""
    def __init__(self, rpy):
        self.rpy = rpy
        self.calls = 0

    def sample(self, shape):
        n = shape[0]
        if n == self.rpy.shape[0]:
            return self.rpy.clone()
        return torch.zeros(n, 3, device=self.rpy.device)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="train")
def main(cfg):
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    kf_scales = list(cfg.get("kf_scales", DEFAULT_KF))
    trajs = list(cfg.get("trajs", DEFAULT_TRAJS))
    reps = int(cfg.get("reps", 16))
    init_tilt = float(cfg.get("init_tilt", 0.1))
    sat_thr = float(cfg.get("sat_thr", 0.85))
    label = cfg.get("label", "policy")
    thrust_scale = float(cfg.get("thrust_scale", 1.0))
    max_ratio = cfg.get("max_ratio", None)   # physical thrust cap (PWM/65536), default 0.9 from crazyflie.yaml
    out_dir = cfg.get("out_dir", os.getcwd())
    os.makedirs(out_dir, exist_ok=True)
    assert cfg.model_dir is not None, "model_dir=<checkpoint> is required"
    print(f"[eval_robust] {label}: {cfg.model_dir} thrust_scale={thrust_scale}\n  kf={kf_scales} trajs={trajs} reps={reps} device={cfg.sim.device}")

    all_cells, policy = [], None
    for traj in trajs:
        t0 = time.time()
        cells, per_env, policy = run_traj(cfg, traj, kf_scales, reps, init_tilt, sat_thr, int(cfg.seed), policy, thrust_scale, max_ratio)
        for c in cells:
            c["policy"] = label
            print(f"  {label:>10s} {traj:>6s} kf={c['kf_scale']:.2f}  err={c['mean_err']:.3f}/{c['max_err']:.3f} m "
                  f"nom={c['mean_err_nominal']:.3f}({c['steps_nominal']}) crash={c['crash_rate']:.2f} "
                  f"flip={c['flip_rate']:.2f} sat>{sat_thr}={c['sat_pct']:.1f}% cap={c['cap_pct']:.1f}% "
                  f"thr={c['thrust_mean']:.3f} z_off={c['z_off']:+.3f}")
        all_cells += cells
        np.savez(os.path.join(out_dir, f"per_env_{label}_{traj}.npz"), **per_env)
        print(f"  [{traj}] {time.time() - t0:.1f} s")

    import csv
    keys = ["policy", "traj", "kf_scale", "mean_err", "max_err", "crash_rate", "flip_rate", "sat_pct", "cap_pct",
            "thrust_mean", "z_off", "mean_err_nominal", "steps_nominal", "mean_steps", "reps"]
    path = os.path.join(out_dir, f"robust_{label}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for c in all_cells:
            w.writerow({k: c[k] for k in keys})
    with open(os.path.join(out_dir, f"robust_{label}.json"), "w") as f:
        json.dump({"model_dir": cfg.model_dir, "reps": reps, "init_tilt": init_tilt, "sat_thr": sat_thr,
                   "cells": all_cells}, f, indent=1)
    print(f"[eval_robust] wrote {path}")


if __name__ == "__main__":
    main()
