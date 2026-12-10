"""eval_torch.py with the actor's time input normalised by the TRAINING episode length.

For the time-vector OOD test (paper Fig. 3c): run with task.env.max_episode_length=3000. The env computes
t = progress_buf / max_episode_length, so without this patch t would stay in [0, 1]. Here t = progress / 1000,
i.e. it goes beyond the training range (up to 3) as it would on a long real flight.
The patch is applied in memory only; SimpleFlight files are unchanged.
Usage: python eval_long.py <eval_torch.py hydra overrides...>   (env TIME_NORM_LEN, default 1000)
"""
import inspect, os, sys, textwrap

TRAIN_LEN = float(os.environ.get("TIME_NORM_LEN", "1000"))
SCRIPTS = os.path.expanduser("~/projects/sf_train/SimpleFlight/scripts")
sys.path.insert(0, SCRIPTS)

import omni_drones.envs.torch_sim.track as trk  # noqa: E402

OLD = "self.progress_buf / self.max_episode_length"
fn = trk.Track._compute_state_and_obs
src = textwrap.dedent(inspect.getsource(fn))
n = src.count(OLD)
assert n == 2, f"expected 2 time-normalisation sites, found {n}"
ns = {}
exec(compile(src.replace(OLD, f"self.progress_buf / {TRAIN_LEN}"), trk.__file__, "exec"), trk.__dict__, ns)
trk.Track._compute_state_and_obs = ns["_compute_state_and_obs"]
print(f"[eval_long] time input normalised by {TRAIN_LEN} (patched {n} sites)", flush=True)

sys.argv[0] = os.path.join(SCRIPTS, "eval_torch.py")
import eval_torch  # noqa: E402

eval_torch.main()
