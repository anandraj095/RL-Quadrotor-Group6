"""Verify the standalone deployment pieces against the authors' training code (run ON THE SERVER, CPU).

Checks, using the H100-port Track env (authors' observation/trajectory/controller code) and MAPPOPolicy:
  1. SimpleFlightActor(exported deploy_actor.pt) == MAPPOPolicy(deploy.pt) on the env's observations
  2. sfdeploy.obs.track_obs(pos, quat, vel, targets) == env observation
  3. sfdeploy.trajectories reference == env target positions (figure-eight presets)
  4. full closed loop: the env driven by the standalone actor reproduces the authors' eval error

    conda activate simpleflight; cd ~/projects/sf_deploy
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python scripts/verify_against_authors.py --traj normal --steps 300
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir))
SF = os.path.expanduser("~/projects/SimpleFlight_H100/SimpleFlight")

from sfdeploy.policy import load_actor  # noqa: E402
from sfdeploy.obs import track_obs  # noqa: E402
from sfdeploy.trajectories import make_reference  # noqa: E402


def build_env(eval_traj):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from omni_drones.envs.torch_sim import TorchEnv
    from omni_drones.controllers import PIDRateController as _PID
    from omni_drones.utils.torchrl.transforms import PIDRateController
    from torchrl.envs.transforms import TransformedEnv, InitTracker, Compose

    with initialize_config_dir(config_dir=os.path.join(SF, "cfg"), version_base=None):
        cfg = compose("train", overrides=[
            "task.env.num_envs=1", "task.use_eval=1", f"task.eval_traj={eval_traj}",
            "task.sim.device=cpu", "wandb.mode=disabled"])
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    base = TorchEnv.REGISTRY["Track"](cfg, headless=True)
    ctrl = _PID(cfg.sim.dt, 9.81, base.drone.params).to(base.device)
    env = TransformedEnv(base, Compose(InitTracker(), PIDRateController(ctrl))).eval()
    return cfg, base, env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="normal", choices=["slow", "normal", "fast"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--ckpt", default=os.path.join(HERE, os.pardir, "models", "deploy.pt"))
    ap.add_argument("--actor", default=os.path.join(HERE, os.pardir, "models", "deploy_actor.pt"))
    a = ap.parse_args()
    torch.manual_seed(0)

    from omni_drones.learning import MAPPOPolicy
    from torchrl.envs.utils import step_mdp

    cfg, base, env = build_env(a.traj)
    policy = MAPPOPolicy(cfg.algo, agent_spec=env.agent_spec["drone"], device="cpu")
    policy.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    actor = load_actor(a.actor)
    ref = make_reference({"slow": "fig8_slow", "normal": "fig8_normal", "fast": "fig8_fast"}[a.traj], preset="sim")

    td = env.reset()
    max_act, max_obs, max_tgt, errs = 0.0, 0.0, 0.0, []
    with torch.no_grad():
        for step in range(a.steps):
            obs_env = td[("agents", "observation")]                         # [1, 1, 42]
            st = base.root_state[0, 0]                                       # true sim state (no latency)
            tgt = ref.future(step, base.dt)
            max_tgt = max(max_tgt, (tgt - base.target_pos[0]).abs().max().item())
            obs_me = track_obs(st[:3], st[3:7], st[7:10], tgt)
            max_obs = max(max_obs, (obs_me - obs_env).abs().max().item())

            td = policy(td, deterministic=True)                             # authors' policy -> ('agents','action')
            a_auth = td[("agents", "action")].clone()
            a_me = actor(obs_env)
            max_act = max(max_act, (a_me - a_auth).abs().max().item())
            td[("agents", "action")] = a_me                                  # closed loop runs on OUR actor
            td = env.step(td)
            errs.append(torch.norm(base.rpos[0, 0]).item())
            if td[("next", "done")].any():
                print(f"episode ended at step {step}")
                break
            td = step_mdp(td)

    print(f"[1] max |actor - MAPPOPolicy|          = {max_act:.2e}")
    print(f"[2] max |track_obs - env obs|           = {max_obs:.2e}")
    print(f"[3] max |reference - env target_pos|    = {max_tgt:.2e}")
    print(f"[4] closed loop on standalone actor: {len(errs)} steps, mean tracking error {sum(errs)/len(errs):.4f} m")
    ok = max_act < 1e-4 and max_obs < 1e-4 and max_tgt < 1e-5 and len(errs) == a.steps
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
