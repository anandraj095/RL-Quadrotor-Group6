"""
Standalone Version-B policy (SimpleFlight track policy + action/velocity history) — needs only torch.
Copy this file next to fly.py on the laptop. Exported weights: export/versionB/versionB_actor.pt.

    policy = load_hist_actor("versionB_actor.pt")          # SimpleFlightHistActor
    hist   = HistoryBuffer(policy.hist_k)                   # call hist.reset() when the TRACK phase starts
    for every 100 Hz control tick k of the TRACK phase:
        st   = backend.get_state()                          # pos, quat (w,x,y,z), world linear velocity
        obs  = track_obs(st.pos, st.quat, st.vel, fut)      # the ORIGINAL 42-d observation, unchanged
        if k > 0:
            hist.push(a_prev, obs)                          # a_prev = action applied at tick k-1 (tanh space)
        a    = policy.act(obs, hist.tensor())[0, 0]         # [4] in [-1, 1]
        send(action_to_ctbr(a, thrust_scale=1.0))           # NO 1.22 factor
        a_prev = a
"""
import torch
import torch.nn as nn

HOVER_ACTION_THRUST = 0.2655763626098633   # 2 * (m g / sum KF) - 1 of the sim model (0.0325 kg, KF 0.12596 N/rotor)
VEL_SCALE = 2.0                            # body velocity is divided by this inside the network


class SimpleFlightHistActor(nn.Module):
    """LayerNorm(42) -> [Linear(42,256) (+ hist branch) , ELU, LayerNorm] -> [Linear, ELU, LayerNorm] x 2 -> mean(4) -> tanh
    hist branch: Linear(7K,64) - ELU - Linear(64,64) - ELU - Linear(64,256), input = history * hist_scale."""

    def __init__(self, obs_dim: int = 42, hist_k: int = 10, hidden=(256, 256, 256), hist_hidden=(64, 64), act_dim: int = 4):
        super().__init__()
        self.obs_dim, self.hist_k = obs_dim, hist_k
        self.in_norm = nn.LayerNorm(obs_dim)
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU(), nn.LayerNorm(h)]
            d = h
        self.mlp = nn.Sequential(*layers)
        hl, e = [], 7 * hist_k
        for h in hist_hidden:
            hl += [nn.Linear(e, h), nn.ELU()]
            e = h
        hl.append(nn.Linear(e, hidden[0]))
        self.hist = nn.Sequential(*hl)
        scale = torch.ones(7)
        scale[4:] = 1.0 / VEL_SCALE
        self.register_buffer("hist_scale", scale.repeat(hist_k))
        self.fc_mean = nn.Linear(d, act_dim)

    def forward(self, obs: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        """obs [..., 42], hist [..., 7K] -> pre-tanh action mean [..., 4]."""
        x = self.mlp[0](self.in_norm(obs)) + self.hist(hist * self.hist_scale)
        for layer in self.mlp[1:]:
            x = layer(x)
        return self.fc_mean(x)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.forward(obs, hist))


class HistoryBuffer:
    """K entries, NEWEST FIRST, each [a_roll, a_pitch, a_yaw, a_thrust, vb_x, vb_y, vb_z]:
       a  = action applied at the previous tick, in policy (tanh) space [-1, 1], NOT clamped, before thrust_scale
       vb = body-frame linear velocity [m/s] of the CURRENT state = R^T v_world (raw m/s; the net scales it).
    reset(): all K entries = [0, 0, 0, HOVER_ACTION_THRUST, 0, 0, 0] (exactly the sim's state at episode start)."""

    def __init__(self, k: int):
        self.k = k
        self.init = torch.tensor([0., 0., 0., HOVER_ACTION_THRUST, 0., 0., 0.])
        self.reset()

    def reset(self):
        self.buf = self.init.repeat(self.k, 1)            # [K, 7]

    @staticmethod
    def body_velocity(obs42: torch.Tensor) -> torch.Tensor:
        """obs = [rpos(30), v_world(3), heading(3), lateral(3), up(3)] -> vb = [heading.v, lateral.v, up.v]."""
        o = obs42.reshape(-1)
        v, R = o[30:33], o[33:42].reshape(3, 3)            # rows of this reshape = columns of the rotation matrix
        return R @ v

    def push(self, a_prev: torch.Tensor, obs42: torch.Tensor):
        new = torch.cat([a_prev.reshape(4).float(), self.body_velocity(obs42)])
        self.buf = torch.cat([new.unsqueeze(0), self.buf[:-1]], 0)

    def tensor(self) -> torch.Tensor:
        return self.buf.reshape(1, 1, -1)                 # [1, 1, 7K] like track_obs' [1, 1, 42]


def load_hist_actor(path: str, device: str = "cpu") -> SimpleFlightHistActor:
    blob = torch.load(path, map_location=device)
    actor = SimpleFlightHistActor(blob["obs_dim"], blob["hist_k"])
    actor.load_state_dict(blob["state_dict"])
    actor.meta = {k: v for k, v in blob.items() if k != "state_dict"}
    return actor.eval().to(device)
