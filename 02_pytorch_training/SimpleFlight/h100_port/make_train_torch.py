"""Generate scripts/train_torch.py from the authors' Isaac-based scripts/train.py."""
import sys
root = sys.argv[1]
src = open(f"{root}/scripts/train.py").read()
def sub(old, new):
    global src
    assert old in src, old
    src = src.replace(old, new, 1)
sub("from omni_drones import CONFIG_PATH, init_simulation_app", "from omni_drones import CONFIG_PATH")
sub("    simulation_app = init_simulation_app(cfg)\n", "")
sub("    from omni_drones.envs.isaac_env import IsaacEnv\n",
    "    from omni_drones.envs.torch_sim import TorchEnv as IsaacEnv  # PyTorch simulator instead of Isaac Sim\n")
sub('policy = algos[cfg.algo.name.lower()](cfg.algo, agent_spec=agent_spec, device="cuda")',
    'policy = algos[cfg.algo.name.lower()](cfg.algo, agent_spec=agent_spec, device=cfg.sim.device)')
sub("""            frame = env.base_env.render(mode="rgb_array")
            frames.append(frame)""", """            frame = env.base_env.render(mode="rgb_array")
            if frame is not None:
                frames.append(frame)""")
sub("    simulation_app.close()\n", "")
sub("policy.load_state_dict(torch.load(cfg.model_dir))", "policy.load_state_dict(torch.load(cfg.model_dir, map_location=cfg.sim.device))")
open(f"{root}/scripts/train_torch.py", "w").write(src)
print("ok")
