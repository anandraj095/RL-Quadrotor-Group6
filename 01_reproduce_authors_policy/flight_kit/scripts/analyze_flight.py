"""Metrics + plots for one or more flight logs (sim or real).

    python scripts/analyze_flight.py logs/20261208_101500_fig8_slow_cflib.npz [more.npz ...] [--csv results.csv]

MED_xy (the paper's metric, Tab. I-III): mean Euclidean distance in x-y between the drone and its target over the
whole TRACK phase. Paper, Crazyflie 2.1 @100 Hz: fig8 slow/normal/fast 0.016/0.028/0.051, poly 0.032,
pentagram slow/fast 0.024/0.045, zigzag 0.052 m.
3-D tracking error = || p(t) - ref(t) || over the TRACK phase, where ref(t) is the reference point the policy was
chasing at that step (first future point), i.e. the same metric as the training eval (distance in track.py).
The first --skip seconds are excluded from the "steady" numbers (transient after the switch from hover).
"""
import argparse
import csv
import json
import os

import numpy as np

MODEL_HOVER_PWM = 0.6328 * 2 ** 16  # same as sfdeploy.backends.base.MODEL_HOVER_PWM


def load(path):
    z = np.load(path, allow_pickle=False)
    cols = [str(c) for c in z["columns"]]
    d = {c: z["data"][:, i] for i, c in enumerate(cols)}
    return d, z["ref"], json.loads(str(z["meta"]))


def metrics(d, skip_s=1.0, dt=0.01):
    tr = d["phase"] == 3
    if not tr.any():
        return None
    p = np.stack([d["x"], d["y"], d["z"]], 1)[tr]
    r = np.stack([d["tx"], d["ty"], d["tz"]], 1)[tr]
    e = np.linalg.norm(p - r, axis=1)
    k = int(skip_s / dt)
    es = e[k:] if len(e) > k else e
    ov = d["overrun"][tr]
    med_xy = float(np.linalg.norm((p - r)[:, :2], axis=1).mean())
    return {"steps": int(tr.sum()), "MED_xy": med_xy, "mean_err": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "max_err": float(e.max()), "mean_err_steady": float(es.mean()),
            "mean_abs_xyz": np.abs(p - r).mean(0).round(4).tolist(),
            "late_ticks_pct": float((ov > 0.002).mean() * 100), "max_state_age_ms": float(d["state_age"][tr].max() * 1e3)}


def hover_calibration(d, meta):
    """For --hover-only logs: steady-state hover PWM -> suggested --thrust-scale.
    At a steady hover the thrust SENT must equal the weight whatever the policy's offset, so the real drone's
    hover PWM is measured directly; the policy expects MODEL_HOVER_PWM."""
    hold = np.where(d["phase"] == 2)[0]
    if len(hold) < 200:
        return None
    idx = hold[len(hold) // 3:]  # skip the first third (transient)
    pwm = d["cmd_thrust_pwm"][idx]
    used = meta["cfg"].get("thrust_scale", 1.0)
    return {"hover_pwm": float(pwm.mean()), "hover_pwm_std": float(pwm.std()), "z_offset": float((d["z"] - d["tz"])[idx].mean()),
            "xy_rms": float(np.sqrt(((d["x"] - d["tx"]) ** 2 + (d["y"] - d["ty"]) ** 2)[idx].mean())),
            "thrust_scale_used": used, "suggested_thrust_scale": float(pwm.mean() / MODEL_HOVER_PWM)}


def plot(d, ref, meta, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ph = d["phase"]
    tr = ph == 3
    t = d["t"] - d["t"][0]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    a.plot(ref[:, 0], ref[:, 1], "k--", lw=1, label="reference")
    a.plot(d["x"][~tr], d["y"][~tr], ".", ms=1, color="0.7", label="take-off / landing")
    a.plot(d["x"][tr], d["y"][tr], lw=1.2, label="flight (track)")
    a.set_aspect("equal"); a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.legend(fontsize=8)
    a.set_title(f"{meta['traj']} - {meta['backend']} - {meta['result']}", fontsize=9)
    a = ax[0, 1]
    for c, col in zip("xyz", ("C0", "C1", "C2")):
        a.plot(t, d[c], col, lw=1, label=c)
        a.plot(t, d["t" + c], col + "--", lw=0.8)
    a.set_xlabel("t [s]"); a.set_ylabel("position [m] (dashed = target)"); a.legend(fontsize=8)
    a = ax[1, 0]
    e = np.linalg.norm(np.stack([d["x"] - d["tx"], d["y"] - d["ty"], d["z"] - d["tz"]], 1), axis=1)
    a.plot(t, e, lw=1); a.set_xlabel("t [s]"); a.set_ylabel("|p - target| [m]")
    for k, name in ((1, "TAKEOFF"), (2, "GOTO"), (3, "TRACK"), (4, "LAND")):
        if (ph == k).any():
            a.axvspan(t[ph == k][0], t[ph == k][-1], alpha=0.08, color=f"C{k}")
            a.text(t[ph == k][0], a.get_ylim()[1] * 0.95, name, fontsize=7)
    a = ax[1, 1]
    for c in ("a_roll", "a_pitch", "a_yaw", "a_thrust"):
        a.plot(t, d[c], lw=0.8, label=c)
    a.set_xlabel("t [s]"); a.set_ylabel("policy action (tanh)"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--skip", type=float, default=1.0)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    rows = []
    for path in a.logs:
        d, ref, meta = load(path)
        m = metrics(d, a.skip)
        print(f"== {os.path.basename(path)}  [{meta['backend']}, {meta['traj']}, result: {meta['result']}]")
        if m:
            print("   " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
            rows.append({"log": os.path.basename(path), "backend": meta["backend"], "traj": meta["traj"],
                         "result": meta["result"], **m})
        else:
            print("   no TRACK phase in this log")
        if meta["cfg"].get("hover_only"):
            c = hover_calibration(d, meta)
            if c:
                print("   hover calibration: " + ", ".join(f"{k}={v:.4f}" for k, v in c.items()))
                print(f"   -> fly the next experiments with  --thrust-scale {c['suggested_thrust_scale']:.3f}"
                      f"   (model hovers at {MODEL_HOVER_PWM:.0f} PWM, this drone at {c['hover_pwm']:.0f})")
        if not a.no_plot and len(d["t"]) > 1:
            out = os.path.splitext(path)[0] + ".png"
            plot(d, ref, meta, out)
            print(f"   plot: {out}")
    if a.csv and rows:
        with open(a.csv, "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
        print(f"table: {a.csv}")


if __name__ == "__main__":
    main()
