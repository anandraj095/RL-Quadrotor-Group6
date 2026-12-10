"""Standalone SimpleFlight actor (torch only, no tensordict/torchrl/omni_drones).

The authors' checkpoints (models/deploy.pt, models/hover.pt) are MAPPOPolicy state dicts whose
`actor_params` is a tensordict TensorDictParams. Unpickling them needs tensordict, so on the GPU
server we export the actor weights once to a plain state dict (scripts/export_policy.py).
The flight laptop then only needs torch.

Architecture (omni_drones/learning/mappo.py::make_ppo_actor, common.py::make_encoder, cfg/algo/mappo.yaml):
    LayerNorm(obs_dim)
    -> [Linear(., 256), ELU, LayerNorm(256)] x 3          (MLP with layer_norm=true)
    -> DiagGaussian.fc_mean: Linear(256, 4)               (deterministic action = mean)
The environment transform (PIDRateController) then applies tanh, so the CTBR action in [-1, 1]^4 is
    tanh(mean) = [roll_rate, pitch_rate, yaw_rate, thrust]   (rates * 180 deg/s, thrust (a+1)/2 * 2^16)
"""
from typing import Dict, Tuple

import torch
import torch.nn as nn


class SimpleFlightActor(nn.Module):
    def __init__(self, obs_dim: int, hidden=(256, 256, 256), act_dim: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.in_norm = nn.LayerNorm(obs_dim)
        layers = []
        d = obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU(), nn.LayerNorm(h)]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.fc_mean = nn.Linear(d, act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs [..., obs_dim] -> pre-tanh action mean [..., 4] (what MAPPOPolicy writes to ('agents','action'))."""
        return self.fc_mean(self.mlp(self.in_norm(obs)))

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic CTBR action in [-1, 1]: tanh(mean), exactly as the authors' deploy scripts do."""
        return torch.tanh(self.forward(obs))


# mapping: authors' flat key (module.encoder...) -> our state-dict key
def _key_map(n_hidden: int = 3) -> Dict[str, str]:
    m = {
        "module.encoder.0.weight": "in_norm.weight",
        "module.encoder.0.bias": "in_norm.bias",
        "module.act_dist.fc_mean.weight": "fc_mean.weight",
        "module.act_dist.fc_mean.bias": "fc_mean.bias",
    }
    # authors' MLP.layers indices: Linear 0, ELU 1, LN 2, Linear 3, ELU 4, LN 5, Linear 6, ELU 7, LN 8
    # ours (self.mlp) uses the same indices
    for i in range(n_hidden):
        for j in (3 * i, 3 * i + 2):
            for p in ("weight", "bias"):
                m[f"module.encoder.1.layers.{j}.{p}"] = f"mlp.{j}.{p}"
    return m


def convert_authors_actor(flat: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], int]:
    """flat: {'module.encoder.0.weight': tensor, ...} from TensorDictParams.flatten_keys('.')."""
    km = _key_map()
    missing = [k for k in km if k not in flat]
    if missing:
        raise KeyError(f"checkpoint is missing actor keys: {missing}")
    sd = {km[k]: flat[k].detach().clone().float().cpu() for k in km}
    obs_dim = sd["in_norm.weight"].shape[0]
    return sd, obs_dim


def load_actor(path: str, device: str = "cpu") -> SimpleFlightActor:
    """Load an exported actor (scripts/export_policy.py output). Needs only torch."""
    blob = torch.load(path, map_location=device)
    if not (isinstance(blob, dict) and "state_dict" in blob and "obs_dim" in blob):
        raise ValueError(
            f"{path} is not an exported actor. Raw authors' checkpoints (deploy.pt/hover.pt) need tensordict: "
            f"export them first with scripts/export_policy.py on the server.")
    actor = SimpleFlightActor(blob["obs_dim"])
    actor.load_state_dict(blob["state_dict"])
    actor.eval().to(device)
    actor.meta = {k: v for k, v in blob.items() if k != "state_dict"}
    return actor
