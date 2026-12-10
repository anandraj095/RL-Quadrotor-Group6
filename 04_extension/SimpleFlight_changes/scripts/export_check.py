"""sf_ext: check that an exported plain actor (<name>_actor.pt) reproduces the MAPPOPolicy checkpoint exactly.
usage: python export_check.py <checkpoint.pt> <exported_actor.pt>   (CPU, needs the simpleflight env)"""
import os
import sys

import torch

sys.path.insert(0, os.path.expanduser("~/projects/sf_deploy"))
from sfdeploy.policy import load_actor  # noqa: E402


def main(ckpt_path, actor_path):
    ck = torch.load(ckpt_path, map_location="cpu")
    flat = ck["actor_params"].flatten_keys(".")
    actor = load_actor(actor_path)
    obs = torch.randn(4096, actor.obs_dim) * torch.tensor([0.5] * 30 + [1.0] * 3 + [0.6] * 9)[: actor.obs_dim]
    # reference forward pass straight from the raw checkpoint tensors (authors' layout)
    x = torch.nn.functional.layer_norm(obs, (actor.obs_dim,), flat["module.encoder.0.weight"], flat["module.encoder.0.bias"])
    idx = sorted({int(k.split(".")[4]) for k in flat.keys() if k.startswith("module.encoder.1.layers.")})
    for i in idx:
        w, b = flat[f"module.encoder.1.layers.{i}.weight"], flat[f"module.encoder.1.layers.{i}.bias"]
        if w.dim() == 2:
            x = torch.nn.functional.elu(x @ w.T + b)
        else:
            x = torch.nn.functional.layer_norm(x, (w.shape[0],), w, b)
    ref = torch.tanh(x @ flat["module.act_dist.fc_mean.weight"].T + flat["module.act_dist.fc_mean.bias"])
    out = actor.act(obs)
    err = (out - ref).abs().max().item()
    print(f"[export_check] {actor_path}: obs_dim={actor.obs_dim} max |exported - checkpoint| = {err:.2e}")
    assert err < 1e-5, "exported actor does not match the checkpoint"


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
