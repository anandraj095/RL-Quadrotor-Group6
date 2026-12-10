"""Generate scripts/eval_torch.py from the authors' Isaac-based scripts/eval.py.
Extra: prints the tracking error and saves the flown vs reference trajectory (eval_traj.csv + eval_traj.png)."""
import sys
root = sys.argv[1]
src = open(f"{root}/scripts/eval.py").read()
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
sub("""        ).clone()
""", """        ).clone()
        _save_trajectory(trajs, base_env)
""")
sub("""    info = {}
    info.update(evaluate())
    run.log(info)""", """    info = {}
    info.update(evaluate())
    for k in ("eval/stats.tracking_error", "eval/stats.tracking_error_ema", "eval/stats.episode_len", "eval/stats.return"):
        print(f"{k}: {info.get(k)}")
    run.log(info)""")
sub("    simulation_app.close()\n", "")
sub("""if __name__ == "__main__":""", '''def _save_trajectory(trajs, base_env):
    """Save env 0's flown position and reference position for the first episode."""
    state = trajs[("next", "stats", "drone_state")][0].cpu()   # [T, 13]
    done = trajs[("next", "done")][0].reshape(-1).cpu()
    T = int(done.long().argmax()) + 1 if done.any() else state.shape[0]
    pos = state[:T, :3].numpy()
    # reference = first future target point seen in the observation (rpos + pos)
    obs = trajs[("next", "agents", "observation")][0, :T, 0, :3].cpu().numpy()
    ref = obs + pos
    np.savetxt("eval_traj.csv", np.concatenate([pos, ref], 1), delimiter=",",
               header="x,y,z,ref_x,ref_y,ref_z", comments="")
    err = np.linalg.norm(pos - ref, axis=1)
    print(f"[eval_torch] steps={T} mean position error={err.mean():.4f} m  max={err.max():.4f} m")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].plot(ref[:, 0], ref[:, 1], "--", label="reference"); ax[0].plot(pos[:, 0], pos[:, 1], label="drone")
        ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]"); ax[0].axis("equal"); ax[0].legend(); ax[0].set_title("Top view")
        t = np.arange(T) * base_env.dt
        ax[1].plot(t, err); ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("position error [m]"); ax[1].set_title("Tracking error")
        fig.tight_layout(); fig.savefig("eval_traj.png", dpi=120)
        print("[eval_torch] saved eval_traj.csv and eval_traj.png")
    except ImportError:
        print("[eval_torch] matplotlib not installed; saved eval_traj.csv only")


if __name__ == "__main__":''')
sub("policy.load_state_dict(torch.load(cfg.model_dir))", "policy.load_state_dict(torch.load(cfg.model_dir, map_location=cfg.sim.device))")
open(f"{root}/scripts/eval_torch.py", "w").write(src)
print("ok")
