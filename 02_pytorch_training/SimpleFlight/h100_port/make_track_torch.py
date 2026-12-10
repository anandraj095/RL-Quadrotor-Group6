"""Generate omni_drones/envs/torch_sim/track.py from the authors' Isaac-based track.py."""
import re, sys
root = sys.argv[1]
src = open(f"{root}/omni_drones/envs/single/track.py").read()

def sub(old, new, count=1):
    global src
    assert old in src, old
    src = src.replace(old, new, count)

sub("import omni.isaac.core.utils.torch as torch_utils\n", "")
sub("import omni_drones.utils.kit as kit_utils\n", "")
sub("import omni.isaac.core.utils.prims as prim_utils\n", "")
sub("from omni.isaac.debug_draw import _debug_draw\n", "")
sub("from omni_drones.envs.isaac_env import AgentSpec, IsaacEnv\n",
    "from omni_drones.envs.torch_sim.base_env import AgentSpec, TorchEnv\n")
sub("from omni_drones.robots.drone import MultirotorBase\n",
    "from omni_drones.envs.torch_sim.drone import TorchCrazyflie\n")
sub("class Track(IsaacEnv):", "class Track(TorchEnv):\n    \"\"\"SimpleFlight Track task, unchanged except that physics runs in PyTorch (no Isaac Sim).\"\"\"")
sub("self.draw = _debug_draw.acquire_debug_draw_interface()", "self.draw = None  # no Isaac viewer")

# replace _design_scene (ground plane + USD spawn) with the PyTorch drone
pat = re.compile(r"    def _design_scene\(self\):.*?(?=    def _set_specs)", re.S)
assert pat.search(src)
src = pat.sub('''    def _design_scene(self):
        assert self.cfg.task.drone_model == "Crazyflie", "PyTorch simulator implements the Crazyflie only"
        self.drone = TorchCrazyflie(
            num_envs=self.num_envs, dt=self.cfg.sim.dt, device=self.device,
            angular_damping=self.cfg.sim.get("angular_damping", 0.05),
            linear_damping=self.cfg.sim.get("linear_damping", 0.0),
        )
        return []

''', src)
open(f"{root}/omni_drones/envs/torch_sim/track.py", "w").write(src)
print("ok")
