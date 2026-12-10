"""Flight arena derived from the Loco Positioning anchor file (updated_lps_anchor_coordinates.txt).

    anchors bounding box  ->  soft fence = box shrunk by `wall_margin` in x/y,  z in [-0.1, min(2.0, z_top - ceil_margin)]
                              hard fence = soft fence + SafetyConfig.hard_margin (0.3 m)  -> still inside the anchor box
                          ->  trajectory origin = (x centre, y centre, 1.0)

Staying inside the anchor box keeps the drone where UWB positioning is accurate (inside the anchors' convex hull)
and away from the walls the anchors are mounted on.
"""
import re
from dataclasses import dataclass

import torch


@dataclass
class Arena:
    anchors: torch.Tensor   # [N, 3]
    fence_min: tuple
    fence_max: tuple
    origin: tuple
    source: str

    def describe(self) -> str:
        lo, hi = self.anchors.min(0).values.tolist(), self.anchors.max(0).values.tolist()
        f = lambda v: "(" + ", ".join(f"{x:.2f}" for x in v) + ")"  # noqa: E731
        return (f"arena {self.source}: {len(self.anchors)} anchors, box {f(lo)}..{f(hi)}; "
                f"fence {f(self.fence_min)}..{f(self.fence_max)}; origin {f(self.origin)}")


def parse_anchor_file(path: str) -> torch.Tensor:
    rows = []
    for line in open(path):
        m = re.match(r"^\s*(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$", line)
        if m:
            rows.append([float(m.group(i)) for i in (2, 3, 4)])
    if len(rows) < 4:
        raise ValueError(f"{path}: expected >= 4 anchor rows 'id x y z', found {len(rows)}")
    return torch.tensor(rows)


def load_arena(path: str, wall_margin: float = 0.7, ceil_margin: float = 0.6, height: float = 1.0) -> Arena:
    a = parse_anchor_file(path)
    lo, hi = a.min(0).values, a.max(0).values
    fmin = (float(lo[0]) + wall_margin, float(lo[1]) + wall_margin, -0.1)
    fmax = (float(hi[0]) - wall_margin, float(hi[1]) - wall_margin, min(2.0, float(hi[2]) - ceil_margin))
    if fmin[0] >= fmax[0] or fmin[1] >= fmax[1] or fmax[2] <= height + 0.3:
        raise ValueError(f"anchor box {lo.tolist()}..{hi.tolist()} too small for a fence with margin {wall_margin} m")
    origin = (round((float(lo[0]) + float(hi[0])) / 2, 3), round((float(lo[1]) + float(hi[1])) / 2, 3), height)
    return Arena(a, fmin, fmax, origin, path)
