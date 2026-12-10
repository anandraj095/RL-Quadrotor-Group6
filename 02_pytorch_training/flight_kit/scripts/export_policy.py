"""Export the authors' MAPPOPolicy checkpoints to plain torch actor files (run ON THE SERVER, CPU is fine).

    conda activate simpleflight
    cd ~/projects/sf_deploy
    CUDA_VISIBLE_DEVICES= python scripts/export_policy.py models/deploy.pt models/deploy_actor.pt --kind track
    CUDA_VISIBLE_DEVICES= python scripts/export_policy.py models/hover.pt  models/hover_actor.pt  --kind hover

Also works for your own checkpoints (checkpoint_*.pt from train_torch.py): same format as deploy.pt.
"""
import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from sfdeploy.policy import convert_authors_actor, SimpleFlightActor  # noqa: E402

EXPECTED_OBS = {"track": 42, "hover": 23}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--kind", choices=["track", "hover"], required=True)
    a = ap.parse_args()

    ckpt = torch.load(a.src, map_location="cpu")  # needs tensordict (simpleflight env)
    flat = ckpt["actor_params"].flatten_keys(".")
    flat = {k: flat[k] for k in flat.keys()}
    sd, obs_dim = convert_authors_actor(flat)
    if obs_dim != EXPECTED_OBS[a.kind]:
        raise SystemExit(f"obs_dim {obs_dim} != expected {EXPECTED_OBS[a.kind]} for kind={a.kind}. "
                         f"(time_encoding / action history / abs-pos policies need a matching obs builder)")
    actor = SimpleFlightActor(obs_dim)
    actor.load_state_dict(sd)  # strict: proves the architecture matches
    md5 = hashlib.md5(open(a.src, "rb").read()).hexdigest()
    torch.save({"state_dict": sd, "obs_dim": obs_dim, "kind": a.kind,
                "source": os.path.abspath(a.src), "source_md5": md5,
                "log_std": flat["module.act_dist.log_std"].clone()}, a.dst)
    print(f"exported {a.src} (md5 {md5}) -> {a.dst}  kind={a.kind} obs_dim={obs_dim}")


if __name__ == "__main__":
    main()
