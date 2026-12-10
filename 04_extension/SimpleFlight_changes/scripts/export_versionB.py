"""sf_ext: export a Version-B checkpoint to the standalone SimpleFlightHistActor and verify it in closed loop.
usage (CPU): python export_versionB.py <checkpoint.pt> <out_actor.pt> <K>
Check: for 4 envs (kf 0.75/0.82/1.0/1.1, fast lemniscate, 300 steps) the env is driven by the MAPPO policy while a
HistoryBuffer is maintained ONLY from the 42-d observation and the previous action (as on the drone). Asserts that
(1) the buffer equals the env's history observation and (2) the standalone actor's action equals MAPPO's."""
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from sf_history_policy import SimpleFlightHistActor, HistoryBuffer, load_hist_actor  # noqa: E402


def convert(flat):
    sd = {}
    for k, v in flat.items():
        if not k.startswith("module."):
            continue
        n = k[len("module."):]
        if n.startswith("encoder.0."):
            sd["in_norm." + n[len("encoder.0."):]] = v
        elif n.startswith("encoder.1.layers."):
            sd["mlp." + n[len("encoder.1.layers."):]] = v
        elif n.startswith("encoder.hist."):
            sd["hist." + n[len("encoder.hist."):]] = v
        elif n == "encoder.hist_scale":
            sd["hist_scale"] = v
        elif n.startswith("act_dist.fc_mean."):
            sd["fc_mean." + n[len("act_dist.fc_mean."):]] = v
    return {k: v.detach().clone().float().cpu() for k, v in sd.items()}


@torch.no_grad()
def closed_loop_check(ckpt_path, actor_path, K):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from omni_drones import CONFIG_PATH
    from torchrl.envs.utils import step_mdp
    import eval_robust as er
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(config_dir=CONFIG_PATH, version_base=None):
        cfg = compose("train", overrides=["task=Track_versionA", f"+task.history_k={K}", "task.sim.device=cpu",
                                          "task.env.num_envs=4", "wandb.mode=disabled", f"model_dir={ckpt_path}"])
    OmegaConf.resolve(cfg); OmegaConf.set_struct(cfg, False)
    base, env = er.build_env(cfg, "fast", 4)
    base.drone.overrides["kf_scale"] = torch.tensor([0.75, 0.82, 1.0, 1.1])
    policy = er.build_policy(cfg, env, "cpu")
    actor = load_hist_actor(actor_path)
    bufs = [HistoryBuffer(K) for _ in range(4)]
    td = env.reset()
    a_prev = None
    max_buf, max_act = 0.0, 0.0
    for t in range(300):
        obs = td["agents", "observation"][:, 0]
        for i in range(4):
            if t > 0:
                bufs[i].push(a_prev[i], obs[i, :42])
            max_buf = max(max_buf, (bufs[i].tensor().reshape(-1) - obs[i, 42:]).abs().max().item())
        a_sa = torch.stack([actor.act(obs[i, :42], bufs[i].tensor().reshape(-1)) for i in range(4)])
        td = policy(td, deterministic=True)
        a_ref = torch.tanh(td["agents", "action"][:, 0])
        max_act = max(max_act, (a_sa - a_ref).abs().max().item())
        td = env.step(td)
        a_prev = td["next", "info", "policy_action"][:, 0].clone()
        td = step_mdp(td)
    print(f"[export_versionB] closed loop 4 envs x 300 steps: max |buffer - env history| = {max_buf:.2e}, "
          f"max |standalone action - MAPPO action| = {max_act:.2e}")
    assert max_buf < 1e-4 and max_act < 1e-4


def main(ckpt_path, out_path, K):
    ck = torch.load(ckpt_path, map_location="cpu")
    flat = ck["actor_params"].flatten_keys(".")
    flat = {k: flat[k] for k in flat.keys()}
    sd = convert(flat)
    actor = SimpleFlightHistActor(42, K)
    actor.load_state_dict(sd)  # strict
    md5 = hashlib.md5(open(ckpt_path, "rb").read()).hexdigest()
    torch.save({"state_dict": sd, "obs_dim": 42, "hist_k": K, "kind": "track_hist", "source": os.path.abspath(ckpt_path),
                "source_md5": md5, "log_std": flat["module.act_dist.log_std"].clone(),
                "history_entry": "[a_roll,a_pitch,a_yaw,a_thrust (tanh space), vb_x,vb_y,vb_z (m/s, body)] newest first"},
               out_path)
    print(f"[export_versionB] {ckpt_path} (md5 {md5}) -> {out_path}  K={K}")
    closed_loop_check(ckpt_path, out_path, K)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
