"""Profile training iterations of train_torch.py without modifying it.

Wraps (at class level, in this process only) the pieces of one PPO iteration with
torch.cuda.synchronize() timers and runs train_torch.main for a few iterations:
  physics   : TorchCrazyflie.step_physics (all substeps)
  env_rest  : TorchEnv._step minus physics (pre_sim_step incl. rotor model, obs, reward)
  pid       : PIDRateController._inv_call (action transform / rate controller)
  policy    : MAPPOPolicy.__call__ during rollout
  rollout   : SyncDataCollector.rollout total (rest = torchrl/tensordict overhead)
  train_op  : MAPPOPolicy.train_op (PPO update)
  iteration : wall time between consecutive rollout starts
Iteration PROFILE_TRACE_ITER is additionally traced with torch.profiler (no extra timers)
to count CPU<->GPU sync points.

Usage (from scripts/):
  gpurun python profile_iter.py wandb.mode=disabled wandb.entity=null max_iters=8
"""
import os
import sys
import time
from collections import defaultdict

import torch

sys.argv = [a for a in sys.argv]  # hydra reads argv
import train_torch  # noqa: E402
from omni_drones.envs.torch_sim.base_env import TorchEnv  # noqa: E402
from omni_drones.envs.torch_sim.drone import TorchCrazyflie  # noqa: E402
from omni_drones.learning.mappo import MAPPOPolicy  # noqa: E402
from omni_drones.utils.torchrl.transforms import PIDRateController  # noqa: E402

WARMUP = int(os.environ.get("PROFILE_WARMUP", 3))
TRACE_ITER = int(os.environ.get("PROFILE_TRACE_ITER", 6))
OUT = os.environ.get("PROFILE_OUT", "profile_trace")

acc = defaultdict(float)       # seconds, current iteration
per_iter = []                  # list of dicts
state = {"iter": -1, "t_iter": None, "timing": True, "prof": None, "in_rollout": False}


def timed(name, fn):
    def wrapper(*args, **kwargs):
        if not state["timing"]:
            return fn(*args, **kwargs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        torch.cuda.synchronize()
        acc[name] += time.perf_counter() - t0
        return out
    return wrapper


TorchCrazyflie.step_physics = timed("physics", TorchCrazyflie.step_physics)
TorchEnv._step = timed("env_step", TorchEnv._step)
PIDRateController._inv_call = timed("pid", PIDRateController._inv_call)

_policy_call = MAPPOPolicy.__call__
_policy_timed = timed("policy", _policy_call)


def policy_call(self, *a, **k):
    # only count inference during rollout (train_op also calls actor/critic internally)
    return (_policy_timed if state["in_rollout"] else _policy_call)(self, *a, **k)


MAPPOPolicy.__call__ = policy_call
MAPPOPolicy.train_op = timed("train_op", MAPPOPolicy.train_op)

_rollout = train_torch.SyncDataCollector.rollout


def rollout(self):
    torch.cuda.synchronize()
    now = time.perf_counter()
    # close previous iteration
    if state["t_iter"] is not None:
        rec = dict(acc)
        rec["iteration"] = now - state["t_iter"]
        rec["iter"] = state["iter"]
        rec["timed"] = state["timing"]
        per_iter.append(rec)
    if state["prof"] is not None:
        state["prof"].__exit__(None, None, None)
        export_trace(state["prof"])
        state["prof"] = None
        torch.cuda.synchronize()
        now = time.perf_counter()
    acc.clear()
    state["iter"] += 1
    state["t_iter"] = now
    # traced iteration runs without our synchronize() timers so sync counts are genuine
    state["timing"] = state["iter"] != TRACE_ITER
    if state["iter"] == TRACE_ITER:
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, with_stack=bool(int(os.environ.get("PROFILE_STACK", 0))))
        prof.__enter__()
        state["prof"] = prof
    state["in_rollout"] = True
    t0 = time.perf_counter()
    out = _rollout(self)
    torch.cuda.synchronize()
    if state["timing"]:
        acc["rollout"] += time.perf_counter() - t0
    state["in_rollout"] = False
    return out


train_torch.SyncDataCollector.rollout = rollout


def export_trace(prof):
    keys = ["cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync",
            "aten::item", "aten::_local_scalar_dense", "aten::nonzero", "aten::is_nonzero",
            "aten::to", "aten::copy_", "aten::index", "aten::masked_select"]
    ev = {e.key: e for e in prof.key_averages()}
    lines = [f"Sync-related calls in iteration {TRACE_ITER} (torch.profiler, no extra timers):"]
    for k in keys:
        if k in ev:
            e = ev[k]
            lines.append(f"  {k:32s} calls={e.count:7d}  cpu_total={e.cpu_time_total/1e3:9.1f} ms")
    lines.append("")
    lines.append("Top 25 ops by self CUDA time:")
    lines.append(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25))
    lines.append("Top 25 ops by self CPU time:")
    lines.append(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
    if int(os.environ.get("PROFILE_STACK", 0)):
        sync_ops = {"aten::item", "aten::nonzero", "aten::is_nonzero"}
        grouped = [e for e in prof.key_averages(group_by_stack_n=12) if e.key in sync_ops and e.stack]
        grouped.sort(key=lambda e: -e.count)
        lines.append("")
        lines.append("Sync ops grouped by Python call stack (top 30 by count):")
        for e in grouped[:30]:
            lines.append(f"--- {e.key}  calls={e.count}  cpu_total={e.cpu_time_total/1e3:.1f} ms")
            for fr in e.stack:
                lines.append(f"      {fr}")
    with open(OUT + ".txt", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:15]))


def report():
    rows = [r for r in per_iter if r["timed"] and r["iter"] >= WARMUP]
    traced = [r for r in per_iter if not r["timed"]]
    if not rows:
        print("[profile] no timed iterations after warm-up")
        return
    n = len(rows)
    m = lambda k: sum(r.get(k, 0.0) for r in rows) / n  # noqa: E731
    it, ro, tr = m("iteration"), m("rollout"), m("train_op")
    phys, env, pid, pol = m("physics"), m("env_step"), m("pid"), m("policy")
    table = [
        ("(a) simulator: physics integrator", phys),
        ("(a) simulator: rest of env step (rotors, obs, reward)", env - phys),
        ("(a') PID rate controller transform", pid),
        ("(b) policy inference in rollout", pol),
        ("(d) rollout overhead (torchrl/tensordict, transforms, step_mdp)", ro - env - pid - pol),
        ("(c) PPO update (train_op)", tr),
        ("(d) other (episode stats, logging, print, .item())", it - ro - tr),
    ]
    out = [f"[profile] mean over {n} iterations (iters {rows[0]['iter']}..{rows[-1]['iter']}),"
           f" with per-call cuda.synchronize timers", f"{'part':62s} {'s/iter':>8s} {'%':>6s}"]
    for name, v in table:
        out.append(f"{name:62s} {v:8.3f} {100*v/it:6.1f}")
    out.append(f"{'TOTAL iteration':62s} {it:8.3f} {100.0:6.1f}")
    if traced:
        out.append(f"[profile] traced iteration {traced[0]['iter']} (profiler on, no timers): "
                   f"{traced[0]['iteration']:.3f} s")
    untimed = [r["iteration"] for r in per_iter if r["iter"] >= WARMUP]
    out.append("[profile] all iteration times: " + ", ".join(f"{r['iteration']:.2f}" for r in per_iter))
    txt = "\n".join(out)
    print(txt)
    with open(OUT + "_table.txt", "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    try:
        train_torch.main()
    finally:
        report()
