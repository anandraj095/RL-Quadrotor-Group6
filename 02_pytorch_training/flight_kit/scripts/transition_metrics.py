"""Start-of-tracking transient from flight logs: max error / command jumps in the first --window s of TRACK.
Usage: python scripts/transition_metrics.py logs/*.npz [--window 2.0]"""
import argparse
import json

import numpy as np


def metrics(path, window):
    z = np.load(path, allow_pickle=True)
    d, cols = z["data"], [str(c) for c in z["columns"]]
    c = {n: i for i, n in enumerate(cols)}
    meta = json.loads(str(z["meta"]))
    tr = d[:, c["track_step"]] >= 0
    if tr.sum() == 0:
        return None
    p, t = d[tr][:, [c["x"], c["y"], c["z"]]], d[tr][:, [c["tx"], c["ty"], c["tz"]]]
    e = np.linalg.norm(p - t, axis=1)
    n = int(round(window / 0.01))
    i0 = np.argmax(tr)                       # include the last hover tick -> first tracking tick jump
    seg = d[i0 - 1:i0 + n]
    thr = seg[:, c["cmd_thrust_pwm"]]
    rates = seg[:, [c["cmd_roll_dps"], c["cmd_pitch_dps"]]]
    return {"log": path.split("/")[-1], "result": meta["result"].split(":")[0],
            "MED_xy": float(np.linalg.norm((p - t)[:, :2], axis=1).mean()), "mean_err": float(e.mean()),
            f"max_err_first_{window:g}s": float(e[:n].max()), "max_err_after": float(e[n:].max()) if len(e) > n else float("nan"),
            "max_thrust_jump_pwm": float(np.abs(np.diff(thr)).max()),
            "max_rp_rate_dps": float(np.abs(rates).max()),
            "radio_gaps": meta.get("radio_gaps", 0)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--window", type=float, default=2.0)
    a = ap.parse_args()
    rows = [m for m in (metrics(p, a.window) for p in a.logs) if m]
    keys = list(rows[0].keys())
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys))
