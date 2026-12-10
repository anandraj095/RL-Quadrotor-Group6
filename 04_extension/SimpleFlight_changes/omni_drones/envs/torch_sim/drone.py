"""
Pure-PyTorch replacement for the Isaac Sim (PhysX) Crazyflie used by SimpleFlight.

Why this exists: Isaac Sim needs a GPU with RT cores, so it cannot run on
A100/H100 servers. In SimpleFlight, Isaac Sim is only used to integrate the
rigid-body motion of ONE quadrotor per environment (no contacts are needed for
the Track task). Everything that defines the drone's behaviour -- the rotor
model (RotorGroup), the PID body-rate controller, rewards and observations --
is already plain PyTorch in the authors' code. This file reproduces the
remaining piece: forces/torques -> rigid-body motion, batched on the GPU.

The class mirrors the attributes of omni_drones.robots.drone.MultirotorBase
that the Track environment and the PIDRateController transform read, so the
environment code and the policy checkpoints stay compatible with the authors'
deployment code (crazyswarm_SimpleFlight).

Physical model taken from the authors' assets:
  * crazyflie.yaml: mass 0.0321 kg, inertia diag(1.4e-5, 1.4e-5, 2.17e-5),
    force/moment constants, max rotor speed 2315 rad/s, motor time constant.
  * cf2x_pybullet.usd: rotors at (+-0.028, +-0.028, 0) m, each rotor body
    0.1 g (included in total mass and inertia, as PhysX does).
"""
import logging
from collections import defaultdict

import torch
import torch.distributions as D
import yaml
from tensordict.nn import make_functional
from torchrl.data import BoundedTensorSpec, CompositeSpec, UnboundedContinuousTensorSpec

from omni_drones.actuators.rotor_group import RotorGroup
import os
ASSET_PATH = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "robots", "assets")
from omni_drones.utils.torch import quat_axis, quat_mul, quat_rotate, quat_rotate_inverse


class _ForceBuffer:
    """Stand-in for Isaac's base_link view: lets env code add external world forces (e.g. wind)."""

    def __init__(self, drone):
        self.drone = drone

    def apply_forces(self, forces, is_global=True):
        if not is_global:
            raise NotImplementedError
        self.drone.ext_forces += forces.reshape(self.drone.ext_forces.shape)


class TorchCrazyflie:
    param_path: str = ASSET_PATH + "/usd/crazyflie.yaml"

    # rotor layout from cf2x_pybullet.usd (body frame, metres), same order as rotor_0..3
    ROTOR_POS = [[0.028, 0.028, 0.0], [-0.028, 0.028, 0.0], [-0.028, -0.028, 0.0], [0.028, -0.028, 0.0]]
    ROTOR_MASS = 1e-4  # kg, each rotor body in the USD

    def __init__(self, num_envs: int, dt: float, device, angular_damping: float = 0.05,
                 linear_damping: float = 0.0, gravity: float = 9.81):
        with open(self.param_path, "r") as f:
            self.params = yaml.safe_load(f)
        self.name = "crazyflie"
        self.device = torch.device(device)
        self.dt = dt
        self.n = 1
        self.shape = (num_envs, 1)
        self.num_rotors = self.params["rotor_configuration"]["num_rotors"]
        self.g = gravity
        # PhysX applies a small default velocity damping to rigid bodies (angular 0.05, linear 0)
        self.angular_damping = angular_damping
        self.linear_damping = linear_damping
        self.drag_coef_para = torch.tensor([self.params["drag_coef"]]).float().to(self.device)
        self.action_spec = BoundedTensorSpec(-1, 1, self.num_rotors, device=self.device)
        self.intrinsics_spec = CompositeSpec({
            "mass": UnboundedContinuousTensorSpec(1),
            "inertia": UnboundedContinuousTensorSpec(3),
            "KF": UnboundedContinuousTensorSpec(self.num_rotors),
            "KM": UnboundedContinuousTensorSpec(self.num_rotors),
            "tau_up": UnboundedContinuousTensorSpec(self.num_rotors),
            "tau_down": UnboundedContinuousTensorSpec(self.num_rotors),
            "drag_coef": UnboundedContinuousTensorSpec(1),
        }).to(self.device)
        self.randomization = defaultdict(dict)
        # sf_ext: optional fixed per-env physical scales, applied at every reset after randomisation
        # (used by scripts/eval_robust.py). keys: "kf_scale", "tau_scale", "mass_scale" -> tensor [num_envs]
        self.overrides = {}
        self.initialized = False
        self.base_link = _ForceBuffer(self)

    # ------------------------------------------------------------------ setup
    def initialize(self):
        shape, dev = self.shape, self.device
        rotor_config = self.params["rotor_configuration"]
        self.rotors = RotorGroup(rotor_config, dt=self.dt).to(dev)
        rotor_params = make_functional(self.rotors)
        self.KF_0 = rotor_params["KF"].clone()
        self.KM_0 = rotor_params["KM"].clone()
        self.MAX_ROT_VEL = torch.as_tensor(rotor_config["max_rotation_velocities"]).float().to(dev)
        self.rotor_params = rotor_params.expand(shape).clone()
        self.tau_up = self.rotor_params["tau_up"]
        self.tau_down = self.rotor_params["tau_down"]
        self.KF = self.rotor_params["KF"]
        self.KM = self.rotor_params["KM"]
        self.throttle = self.rotor_params["throttle"]
        self.TAU_0 = float(self.tau_up.reshape(-1)[0])
        self.directions = self.rotor_params["directions"]

        self.rotor_pos = torch.tensor(self.ROTOR_POS, device=dev)  # [4, 3]
        base_mass = float(self.params["mass"])
        total_mass = base_mass + self.num_rotors * self.ROTOR_MASS
        I = torch.tensor([self.params["inertia"]["xx"], self.params["inertia"]["yy"],
                          self.params["inertia"]["zz"]], device=dev)
        r = self.rotor_pos
        I = I + self.ROTOR_MASS * torch.stack([
            (r[:, 1] ** 2 + r[:, 2] ** 2).sum(), (r[:, 0] ** 2 + r[:, 2] ** 2).sum(),
            (r[:, 0] ** 2 + r[:, 1] ** 2).sum()])

        self.masses = torch.full((*shape, 1), total_mass, device=dev)
        self.inertias = I.expand(*shape, 3).clone()
        self.gravity = self.masses * self.g
        self.MASS_0 = self.masses[0].clone()
        self.INERTIA_0 = self.inertias[0].clone()
        self.THRUST2WEIGHT_0 = self.KF_0 / (self.MASS_0 * 9.81)
        self.FORCE2MOMENT_0 = torch.broadcast_to(self.KF_0 / self.KM_0, self.THRUST2WEIGHT_0.shape)

        # rigid-body state (world frame, relative to env origin); quaternion is (w, x, y, z)
        self.pos = torch.zeros(*shape, 3, device=dev)
        self.rot = torch.zeros(*shape, 4, device=dev)
        self.rot[..., 0] = 1.0
        self.vel = self.vel_w = torch.zeros(*shape, 6, device=dev)  # [lin_world, ang_world]
        self.vel_b = torch.zeros_like(self.vel_w)
        self.ang_vel_b = torch.zeros(*shape, 3, device=dev)
        self.acc = torch.zeros(*shape, 6, device=dev)
        self.jerk = torch.zeros(*shape, 6, device=dev)
        self.heading = torch.zeros(*shape, 3, device=dev)
        self.lateral = torch.zeros(*shape, 3, device=dev)
        self.up = torch.zeros(*shape, 3, device=dev)

        self.thrusts = torch.zeros(*shape, self.num_rotors, 3, device=dev)
        self.torques = torch.zeros(*shape, 3, device=dev)
        self.forces = torch.zeros(*shape, 3, device=dev)
        self.ext_forces = torch.zeros(*shape, 3, device=dev)
        self.throttle_difference = torch.zeros(self.throttle.shape[:-1], device=dev)
        self.drag_coef = torch.ones(*shape, 1, device=dev) * self.drag_coef_para
        self.intrinsics = self.intrinsics_spec.expand(shape).zero()
        self.initialized = True
        logging.info(f"TorchCrazyflie: mass={total_mass:.5f} kg, inertia={I.tolist()}")

    def setup_randomization(self, cfg):
        """Same config keys as MultirotorBase.setup_randomization (train/eval phases)."""
        if not self.initialized:
            raise RuntimeError("call initialize() first")
        dev = self.device
        for phase in ("train", "eval"):
            if phase not in cfg:
                continue
            c = cfg[phase]
            if c.get("mass_scale") is not None:
                s = c["mass_scale"]
                self.randomization[phase]["mass"] = D.Uniform(self.MASS_0 * s[0], self.MASS_0 * s[1])
            if c.get("inertia_scale") is not None:
                s = c["inertia_scale"]
                self.randomization[phase]["inertia"] = D.Uniform(
                    self.INERTIA_0 * torch.as_tensor(s[0], device=dev), self.INERTIA_0 * torch.as_tensor(s[1], device=dev))
            if c.get("kf_scale") is not None:
                # sf_ext: thrust coefficient scale (SysID-style kf randomisation), KF = KF_0 * U(a, b), same for all rotors
                s = c["kf_scale"]
                self.randomization[phase]["kf_scale"] = D.Uniform(torch.tensor(float(s[0]), device=dev),
                                                                  torch.tensor(float(s[1]) + 1e-12, device=dev))
            if c.get("kf_rotor_spread") is not None:
                # sf_ext Version C: independent per-rotor thrust coefficient factor U(1-s, 1+s) (unbalanced motors),
                # applied on top of kf_scale (or of the nominal KF if kf_scale is not randomised)
                s = float(c["kf_rotor_spread"])
                self.randomization[phase]["kf_rotor"] = D.Uniform(torch.tensor(1.0 - s, device=dev),
                                                                  torch.tensor(1.0 + s + 1e-12, device=dev))
            if c.get("t2w_scale") is not None:
                s = c["t2w_scale"]
                self.randomization[phase]["thrust2weight"] = D.Uniform(
                    self.THRUST2WEIGHT_0 * torch.as_tensor(s[0], device=dev), self.THRUST2WEIGHT_0 * torch.as_tensor(s[1], device=dev))
            if c.get("f2m_scale") is not None:
                s = c["f2m_scale"]
                self.randomization[phase]["force2moment"] = D.Uniform(
                    self.FORCE2MOMENT_0 * torch.as_tensor(s[0], device=dev), self.FORCE2MOMENT_0 * torch.as_tensor(s[1], device=dev))
            if c.get("drag_coef_scale") is not None:
                s = c["drag_coef_scale"]
                self.randomization[phase]["drag_coef"] = D.Uniform(
                    torch.tensor(self.drag_coef_para.item() * s[0], device=dev),
                    torch.tensor(self.drag_coef_para.item() * s[1] + 1e-12, device=dev))
            for k in ("tau_up", "tau_down"):
                if c.get(k) is not None:
                    self.randomization[phase][k] = D.Uniform(torch.tensor(c[k][0], device=dev), torch.tensor(c[k][1], device=dev))
            if c.get("tau_scale") is not None:
                s = c["tau_scale"]
                t0 = self.tau_up[0, 0, 0].item()
                self.randomization[phase]["tau"] = D.Uniform(torch.tensor(t0 * s[0], device=dev), torch.tensor(t0 * s[1] + 1e-12, device=dev))
            unknown = set(c.keys()) - {"mass_scale", "inertia_scale", "t2w_scale", "f2m_scale", "drag_coef_scale",
                                       "tau_up", "tau_down", "tau_scale", "kf_scale", "kf_rotor_spread"}
            if unknown:
                raise ValueError(f"Unsupported randomization keys in TorchCrazyflie: {unknown}")

    def _randomize(self, env_ids, dist):
        shape = env_ids.shape
        if "mass" in dist:
            m = dist["mass"].sample(shape)
            self.masses[env_ids] = m
            self.gravity[env_ids] = m * self.g
            self.intrinsics["mass"][env_ids] = m / self.MASS_0
        if "inertia" in dist:
            i = dist["inertia"].sample(shape)
            self.inertias[env_ids] = i
            self.intrinsics["inertia"][env_ids] = i / self.INERTIA_0
        if "kf_scale" in dist:
            k = dist["kf_scale"].sample(shape).reshape(-1, 1, 1)
            KF = self.KF_0 * k
            self.KF[env_ids] = KF
            self.intrinsics["KF"][env_ids] = KF / self.KF_0
        if "kf_rotor" in dist:
            base = self.KF[env_ids] if "kf_scale" in dist else (self.KF_0 * torch.ones_like(self.KF[env_ids]))
            r = dist["kf_rotor"].sample(base.shape)
            KF = base * r
            self.KF[env_ids] = KF
            self.intrinsics["KF"][env_ids] = KF / self.KF_0
        if "thrust2weight" in dist:
            KF = dist["thrust2weight"].sample(shape) * self.masses[env_ids] * 9.81
            self.KF[env_ids] = KF
            self.intrinsics["KF"][env_ids] = KF / self.KF_0
        if "force2moment" in dist:
            KM = self.KF[env_ids] / dist["force2moment"].sample(shape)
            self.KM[env_ids] = KM
            self.intrinsics["KM"][env_ids] = KM / self.KM_0
        if "drag_coef" in dist:
            d = dist["drag_coef"].sample(shape).reshape(-1, 1, 1)
            self.drag_coef[env_ids] = d
            self.intrinsics["drag_coef"][env_ids] = d
        nr = (1, self.num_rotors)
        if "tau_up" in dist:
            t = dist["tau_up"].sample(shape + nr); self.tau_up[env_ids] = t; self.intrinsics["tau_up"][env_ids] = t
        if "tau_down" in dist:
            t = dist["tau_down"].sample(shape + nr); self.tau_down[env_ids] = t; self.intrinsics["tau_down"][env_ids] = t
        if "tau" in dist:
            t = dist["tau"].sample(shape + nr)
            self.tau_up[env_ids] = t; self.tau_down[env_ids] = t
            self.intrinsics["tau_up"][env_ids] = t; self.intrinsics["tau_down"][env_ids] = t

    def _apply_overrides(self, env_ids):
        o = self.overrides
        if "mass_scale" in o:
            m = (self.MASS_0 * o["mass_scale"][env_ids].reshape(-1, 1)).reshape(-1, 1, 1)
            self.masses[env_ids] = m
            self.gravity[env_ids] = m * self.g
            self.intrinsics["mass"][env_ids] = m / self.MASS_0
        if "kf_scale" in o:
            KF = self.KF_0 * o["kf_scale"][env_ids].reshape(-1, 1, 1)
            self.KF[env_ids] = KF
            self.intrinsics["KF"][env_ids] = KF / self.KF_0
        if "tau_scale" in o:
            t = (self.tau_up.new_tensor(0.0) + self.TAU_0 * o["tau_scale"][env_ids]).reshape(-1, 1, 1).expand(-1, 1, self.num_rotors)
            self.tau_up[env_ids] = t; self.tau_down[env_ids] = t
            self.intrinsics["tau_up"][env_ids] = t; self.intrinsics["tau_down"][env_ids] = t

    # ------------------------------------------------------- state setters
    def set_world_poses(self, positions, orientations, env_indices):
        self.pos[env_indices] = positions.reshape(-1, 1, 3)
        self.rot[env_indices] = orientations.reshape(-1, 1, 4)

    def set_velocities(self, velocities, env_indices):
        v = velocities.reshape(-1, 1, 6)
        self.vel[env_indices] = v
        q = self.rot[env_indices].reshape(-1, 4)
        self.ang_vel_b[env_indices] = quat_rotate_inverse(q, v[:, 0, 3:]).reshape(-1, 1, 3)

    def _reset_idx(self, env_ids, train: bool = True):
        self.thrusts[env_ids] = 0.0
        self.torques[env_ids] = 0.0
        self.vel[env_ids] = 0.0
        self.ang_vel_b[env_ids] = 0.0
        self.acc[env_ids] = 0.0
        self.jerk[env_ids] = 0.0
        self.ext_forces[env_ids] = 0.0
        if train and "train" in self.randomization:
            self._randomize(env_ids, self.randomization["train"])
        elif "eval" in self.randomization:
            self._randomize(env_ids, self.randomization["eval"])
        self._apply_overrides(env_ids)
        init_throttle = self.gravity[env_ids] / self.KF[env_ids].sum(-1, keepdim=True)
        self.throttle[env_ids] = self.rotors.f_inv(init_throttle)
        self.throttle_difference[env_ids] = 0.0
        return env_ids

    # ------------------------------------------------------------ dynamics
    def apply_action(self, actions: torch.Tensor) -> torch.Tensor:
        """Motor commands in [-1, 1] -> rotor thrusts/moments (identical rotor model to the paper)."""
        from functorch import vmap
        rotor_cmds = actions.expand(*self.shape, self.num_rotors)
        last_throttle = self.throttle.clone()
        thrusts, moments = vmap(vmap(self.rotors, randomness="different"), randomness="same")(
            rotor_cmds, self.rotor_params)
        self.thrusts.zero_()
        self.thrusts[..., 2] = thrusts                     # along each rotor's (= body) z axis
        self.rotor_moments = moments                       # yaw reaction torque per rotor (body z)
        self.forces.zero_()
        self.forces += (self.drag_coef * self.masses) * self.vel[..., :3]   # same (sign) as the original code
        self.ext_forces.zero_()
        self.throttle_difference[:] = torch.norm(self.throttle - last_throttle, dim=-1)
        return self.throttle.sum(-1)

    def step_physics(self, dt: float):
        """Semi-implicit Euler step of the 6-DoF rigid body (as PhysX does with 1 substep)."""
        T = self.thrusts[..., 2]                                       # [E,1,4]
        r = self.rotor_pos                                             # [4,3]
        f_body = torch.zeros_like(self.forces)
        f_body[..., 2] = T.sum(-1)
        tau_b = torch.stack([(r[:, 1] * T).sum(-1), (-r[:, 0] * T).sum(-1), self.rotor_moments.sum(-1)], -1)

        q = self.rot.reshape(-1, 4)
        f_world = quat_rotate(q, f_body.reshape(-1, 3)).reshape_as(f_body) + self.forces + self.ext_forces
        acc = f_world / self.masses
        acc[..., 2] -= self.g
        lin_v = self.vel[..., :3] + acc * dt
        if self.linear_damping > 0:
            lin_v = lin_v / (1.0 + dt * self.linear_damping)

        w = self.ang_vel_b
        I = self.inertias
        w_dot = (tau_b - torch.cross(w, I * w, dim=-1)) / I
        w = w + w_dot * dt
        if self.angular_damping > 0:
            w = w / (1.0 + dt * self.angular_damping)

        self.pos = self.pos + lin_v * dt
        # q_{t+1} = q_t * exp(0.5 * w_b * dt)
        wb = w.reshape(-1, 3)
        angle = torch.norm(wb, dim=-1, keepdim=True) * dt
        axis = wb / torch.norm(wb, dim=-1, keepdim=True).clamp_min(1e-9)
        dq = torch.cat([torch.cos(angle / 2), axis * torch.sin(angle / 2)], -1)
        q_new = quat_mul(q, dq)
        q_new = q_new / q_new.norm(dim=-1, keepdim=True)
        self.rot = q_new.reshape(*self.shape, 4)
        self.ang_vel_b = w
        ang_w = quat_rotate(q_new, wb).reshape_as(w)
        self.vel = self.vel_w = torch.cat([lin_v, ang_w], -1)

    def get_state(self, check_nan: bool = False):
        q = self.rot.reshape(-1, 4)
        v = self.vel.reshape(-1, 6)
        self.vel_b = torch.cat([quat_rotate_inverse(q, v[:, :3]), quat_rotate_inverse(q, v[:, 3:])], -1).reshape(*self.shape, 6)
        self.heading = quat_axis(q, axis=0).reshape(*self.shape, 3)
        self.lateral = quat_axis(q, axis=1).reshape(*self.shape, 3)
        self.up = quat_axis(q, axis=2).reshape(*self.shape, 3)
        # same 32-dim layout as MultirotorBase.get_state:
        # pos(3) rot(4) vel_w(6) vel_b(6) heading(3) lateral(3) up(3) throttle(4)
        state = torch.cat([self.pos, self.rot, self.vel, self.vel_b, self.heading, self.lateral, self.up,
                           self.throttle * 2 - 1], dim=-1)
        if check_nan:
            assert not torch.isnan(state).any()
        return state
