"""Bit-level reference for the torch_sim simulator (speed-up regression test).

Builds the Track env exactly as train_torch.py does (InitTracker, intrinsics ravel,
PIDrate action transform), seeds everything, drives it for N steps with seeded random
(pre-tanh) policy actions and records the full 32-dim drone state after every step,
plus reward and observation.

  save:    gpurun python sim_reference.py ref.mode=save
  compare: gpurun python sim_reference.py ref.mode=compare
Options (hydra, '+' needed): +ref.mode=save|compare +ref.steps=200 +ref.path=reference/sim_ref_200.pt
Defaults: 1024 envs (task.env.num_envs=1024 set below unless given), seed 0.
"""
import os
import sys

import hydra
import torch
from omegaconf import OmegaConf

from omni_drones import CONFIG_PATH
from omni_drones.utils.torchrl.transforms import ravel_composite
from torchrl.envs.transforms import TransformedEnv, InitTracker, Compose

if not any(a.startswith("task.env.num_envs") for a in sys.argv):
    sys.argv.append("task.env.num_envs=1024")


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="train")
def main(cfg):
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    ref = cfg.get("ref", {}) or {}
    mode = ref.get("mode", "save")
    steps = int(ref.get("steps", 200))
    path = ref.get("path", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "reference", f"sim_ref_{steps}.pt"))

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    from omni_drones.envs.torch_sim import TorchEnv
    base_env = TorchEnv.REGISTRY[cfg.task.name](cfg, headless=True)

    transforms = [InitTracker()]
    if ("agents", "intrinsics") in base_env.observation_spec.keys(True):
        transforms.append(ravel_composite(base_env.observation_spec, ("agents", "intrinsics"), start_dim=-1))
    assert cfg.task.action_transform == "PIDrate"
    from omni_drones.controllers import PIDRateController as _PID
    from omni_drones.utils.torchrl.transforms import PIDRateController
    controller = _PID(cfg.sim.dt, 9.81, base_env.drone.params).to(base_env.device)
    transforms.append(PIDRateController(controller))
    env = TransformedEnv(base_env, Compose(*transforms)).train()
    env.set_seed(cfg.seed)

    gen = torch.Generator(device=base_env.device)
    gen.manual_seed(1234)
    action_key = ("agents", "action")
    act_shape = env.action_spec.shape  # leaf spec of ("agents","action"), policy side (after PIDrate)

    def policy(td):
        td.set(action_key, torch.randn(act_shape, generator=gen, device=base_env.device))
        return td

    states, rewards, obs = [], [], []

    def record(_env, _td):
        states.append(base_env.drone.get_state().clone())

    with torch.no_grad():
        traj = env.rollout(steps, policy=policy, callback=record, auto_reset=True,
                           break_when_any_done=False)
    rewards = traj[("next", "agents", "reward")].clone()
    obs = traj[("next", "agents", "observation")].clone()
    states = torch.stack(states, 1)   # [E, T, 1, 32]
    done = traj[("next", "done")].sum().item()
    cur = {"state": states.cpu(), "reward": rewards.cpu(), "obs": obs.cpu()}
    print(f"[ref] {steps} steps x {base_env.num_envs} envs, state {tuple(states.shape)}, "
          f"done events {done}, nan={torch.isnan(states).any().item()}")

    if mode == "save":
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(cur, path)
        print(f"[ref] saved {path}")
    else:
        old = torch.load(path)
        for k in ("state", "reward", "obs"):
            d = (cur[k] - old[k]).abs()
            worst = d.reshape(d.shape[0], d.shape[1], -1).amax(-1)  # [E,T]
            t_first = (worst > 1e-4).any(0).nonzero()
            print(f"[ref] {k:6s} max|diff|={d.max().item():.3e}  mean|diff|={d.mean().item():.3e}  "
                  f"first step >1e-4: {t_first[0].item() if len(t_first) else '-'}")
        ok = (cur["state"] - old["state"]).abs().max().item() < 1e-4
        print(f"[ref] STATE CHECK {'PASS' if ok else 'FAIL'} (threshold 1e-4)")


if __name__ == "__main__":
    main()
