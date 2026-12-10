"""
TorchEnv: drop-in replacement for omni_drones.envs.isaac_env.IsaacEnv that needs no Isaac Sim.
It keeps the same TorchRL EnvBase interface (_reset/_step, specs, agent_spec, progress_buf),
and steps the drone with TorchCrazyflie.step_physics instead of PhysX.
"""
import abc
from typing import Dict, Optional, Type

import torch
from tensordict.tensordict import TensorDict, TensorDictBase
from torchrl.envs import EnvBase

from omni_drones.utils.torchrl import AgentSpec  # noqa: F401  (re-exported for env files)


class TorchEnv(EnvBase):
    REGISTRY: Dict[str, Type["TorchEnv"]] = {}

    def __init__(self, cfg, headless=True):
        super().__init__(device=cfg.sim.device, batch_size=[cfg.env.num_envs], run_type_checks=False)
        self.cfg = cfg
        self.enable_render(False)
        self.num_envs = cfg.env.num_envs
        self.max_episode_length = cfg.env.max_episode_length
        self.substeps = cfg.sim.substeps
        self.use_local_usd = True
        self.dt = cfg.sim.dt
        # every env has its own origin at (0,0,0); there are no shared objects to collide with
        self.envs_positions = torch.zeros(self.num_envs, 3, device=self.device)
        self.central_env_idx = torch.tensor(0, device=self.device)
        self._design_scene()
        self._tensordict = TensorDict({"progress": torch.zeros(self.num_envs, device=self.device)}, self.batch_size)
        self.progress_buf = self._tensordict["progress"]
        self._set_specs()
        # IsaacEnv calls fake_tensordict() here, which also creates TorchRL's default "done" spec
        # that the transforms (InitTracker etc.) rely on. Keep that behaviour.
        _ = self.done_spec
        self.fake_tensordict()

    @classmethod
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not cls.__name__.startswith("_"):
            TorchEnv.REGISTRY[cls.__name__] = cls
            TorchEnv.REGISTRY[cls.__name__.lower()] = cls

    @property
    def agent_spec(self):
        if not hasattr(self, "_agent_spec"):
            self._agent_spec = {}
        return _AgentSpecView(self)

    @abc.abstractmethod
    def _design_scene(self): ...

    @abc.abstractmethod
    def _set_specs(self): ...

    @abc.abstractmethod
    def _reset_idx(self, env_ids: torch.Tensor): ...

    @abc.abstractmethod
    def _compute_state_and_obs(self) -> TensorDictBase: ...

    @abc.abstractmethod
    def _compute_reward_and_done(self) -> TensorDictBase: ...

    def _pre_sim_step(self, tensordict):
        pass

    def _post_sim_step(self, tensordict):
        pass

    def _reset(self, tensordict: TensorDictBase, **kwargs) -> TensorDictBase:
        if tensordict is not None:
            env_mask = tensordict.get("_reset").reshape(self.num_envs)
        else:
            env_mask = torch.ones(self.num_envs, dtype=bool, device=self.device)
        env_ids = env_mask.nonzero().squeeze(-1)
        last_stats = self.stats.clone()
        self._reset_idx(env_ids)
        self.progress_buf[env_ids] = 0.0
        td = TensorDict({}, self.batch_size, device=self.device)
        td.update(self._compute_state_and_obs())
        td["stats"] = last_stats
        td.set("truncated", (self.progress_buf > self.max_episode_length).unsqueeze(1))
        return td

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        self._pre_sim_step(tensordict)
        for _ in range(self.substeps):
            self.drone.step_physics(self.dt / self.substeps)
        self._post_sim_step(tensordict)
        self.progress_buf += 1
        td = TensorDict({"next": {}}, self.batch_size)
        td["next"].update(self._compute_state_and_obs())
        td["next"].update(self._compute_reward_and_done())
        return td

    def _set_seed(self, seed: Optional[int] = -1):
        torch.manual_seed(seed)

    def enable_render(self, enable=True):
        # no 3D viewer without Isaac Sim; trajectories are logged/plotted instead
        self._should_render = lambda substep: False

    def render(self, mode: str = "human"):
        return None

    def close(self):
        return

    def to(self, device):
        if torch.device(device) != self.device:
            raise RuntimeError("TorchEnv cannot be moved after construction")
        return self


class _AgentSpecView(dict):
    def __init__(self, env):
        super().__init__(env._agent_spec)
        self.env = env

    def __setitem__(self, k, v):
        v._env = self.env
        return self.env._agent_spec.__setitem__(k, v)
