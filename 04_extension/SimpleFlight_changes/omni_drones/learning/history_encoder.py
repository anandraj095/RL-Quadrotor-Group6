"""
sf_ext Version B: actor encoder with an additive history branch.

Input  obs = [o (obs_dim original values, unchanged path) | h (hist_dim = K*7 history values)]
Output features exactly like the original encoder, except that the first hidden layer gets an extra
additive term before its activation:

    x1 = ELU( W0 LN(o) + b0 + g(h * scale) );  x1 -> LayerNorm -> [Linear, ELU, LayerNorm] x 2   (original)
    g  = Linear(hist_dim, 64) - ELU - Linear(64, 64) - ELU - Linear(64, hidden0)      (last layer zero-init)

Because the last layer of g is zero at initialisation, the policy is EXACTLY the original (Version A) policy
before fine-tuning. Submodule names "0" (LayerNorm) and "1" (MLP) match nn.Sequential in make_encoder, so all
original parameters keep their checkpoint keys (module.encoder.0.*, module.encoder.1.layers.*); the new ones
are module.encoder.hist.*.

History entry layout (7 values, newest first, K entries): [a_roll, a_pitch, a_yaw, a_thrust, vb_x, vb_y, vb_z]
  a  = previous policy action after tanh (in [-1, 1], before the thrust clamp / any thrust_scale)
  vb = linear velocity in the body frame [m/s]; scaled by 1/VEL_SCALE inside this module.
"""
import torch
import torch.nn as nn

from omni_drones.learning.common import MLP

VEL_SCALE = 2.0


class HistoryEncoder(nn.Module):
    def __init__(self, cfg, total_dim: int, hist_dim: int, hist_hidden=(64, 64)):
        super().__init__()
        assert hist_dim % 7 == 0 and total_dim > hist_dim
        self.obs_dim = total_dim - hist_dim
        self.hist_dim = hist_dim
        self.add_module("0", nn.LayerNorm(self.obs_dim))
        self.add_module("1", MLP(num_units=[self.obs_dim] + list(cfg.hidden_units),
                                 normalization=nn.LayerNorm if cfg.get("layer_norm", False) else None))
        h0 = cfg.hidden_units[0]
        layers, d = [], hist_dim
        for h in hist_hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        last = nn.Linear(d, h0)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.hist = nn.Sequential(*layers)
        scale = torch.ones(7)
        scale[4:] = 1.0 / VEL_SCALE
        self.register_buffer("hist_scale", scale.repeat(hist_dim // 7))
        self.output_shape = torch.Size((cfg.hidden_units[-1],))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        o, h = obs[..., : self.obs_dim], obs[..., self.obs_dim:]
        layers = self._modules["1"].layers
        x = layers[0](self._modules["0"](o)) + self.hist(h * self.hist_scale)
        for layer in layers[1:]:
            x = layer(x)
        return x
