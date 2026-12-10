"""sf_ext: combine robust_<label>.csv files into one CSV + heat-map figure.
usage: python plot_robust.py <out_prefix> <csv1> [<csv2> ...]"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE)
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f08a7e", "#b3261e"])
METRICS = [("mean_err", "mean error [m]", SEQ, (0, 0.6), "{:.3f}"),
           ("crash_rate", "crash rate", SEQ, (0, 1), "{:.2f}"),
           ("sat_pct", "% steps thrust > 0.85", SEQ, (0, 100), "{:.0f}"),
           ("z_off", "mean z offset [m]", DIV, (-0.4, 0.4), "{:+.2f}")]
TRAJ_ORDER = ["slow", "normal", "fast"]


def main(prefix, paths):
    rows = []
    for p in paths:
        rows += list(csv.DictReader(open(p)))
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    kfs = sorted({float(r["kf_scale"]) for r in rows})
    trajs = [t for t in TRAJ_ORDER if any(r["traj"] == t for r in rows)]
    fig, axes = plt.subplots(len(policies), len(METRICS), figsize=(4.2 * len(METRICS), 2.0 * len(policies) + 0.8),
                             squeeze=False)
    for i, pol in enumerate(policies):
        for j, (key, title, cmap, lim, fmt) in enumerate(METRICS):
            M = np.full((len(trajs), len(kfs)), np.nan)
            for r in rows:
                if r["policy"] == pol:
                    M[trajs.index(r["traj"]), kfs.index(float(r["kf_scale"]))] = float(r[key])
            ax = axes[i, j]
            norm = TwoSlopeNorm(0, lim[0], lim[1]) if cmap is DIV else None
            im = ax.imshow(np.clip(M, *lim), cmap=cmap, norm=norm, vmin=None if norm else lim[0],
                           vmax=None if norm else lim[1], aspect="auto")
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    v = np.clip(M[a, b], *lim)
                    dark = (abs(v) / max(abs(lim[0]), abs(lim[1])) > 0.55) if norm else ((v - lim[0]) / (lim[1] - lim[0]) > 0.55)
                    ax.text(b, a, fmt.format(M[a, b]), ha="center", va="center", fontsize=8,
                            color="white" if dark else "#1a1a1a")
            ax.set_xticks(range(len(kfs)), [f"{k:.2f}" for k in kfs], fontsize=8)
            ax.set_yticks(range(len(trajs)), trajs, fontsize=8)
            # mark the column closest to our real drone (kf 0.82)
            if 0.82 in kfs:
                c = kfs.index(0.82)
                ax.add_patch(plt.Rectangle((c - 0.5, -0.5), 1, len(trajs), fill=False, lw=1.5, ec="#1a1a1a"))
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(pol, fontsize=10, fontweight="bold")
            if i == len(policies) - 1:
                ax.set_xlabel("kf_scale (boxed: 0.82 ≈ our drone)", fontsize=8)
            for s in ax.spines.values():
                s.set_visible(False)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(prefix + "_heatmap.png", dpi=130)
    plot_lines(prefix, rows, policies, kfs, trajs)
    print("wrote", prefix + ".csv", prefix + "_heatmap.png", prefix + "_lines.png")


CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]


def plot_lines(prefix, rows, policies, kfs, trajs):
    """mean error vs kf_scale (crashed cells drawn hollow), one panel per trajectory, fixed colour per policy."""
    fig, axes = plt.subplots(1, len(trajs), figsize=(4.6 * len(trajs), 3.8), sharey=True, squeeze=False)
    for j, tr in enumerate(trajs):
        ax = axes[0, j]
        for i, pol in enumerate(policies):
            pts = sorted((float(r["kf_scale"]), float(r["mean_err"]), float(r["crash_rate"]))
                         for r in rows if r["policy"] == pol and r["traj"] == tr)
            x = [q[0] for q in pts]; y = [q[1] for q in pts]
            ax.plot(x, y, color=CAT[i % 8], lw=2, label=pol, zorder=2)
            for xx, yy, cr in pts:
                ax.plot(xx, yy, MARK[i % 8], ms=8, mew=1.5, zorder=3,
                        color="white" if cr > 0 else CAT[i % 8], markeredgecolor=CAT[i % 8] if cr > 0 else "white")
        ax.axvline(0.82, color="#888888", lw=1, ls="--", zorder=1)
        ax.text(0.822, 0.97, "our drone", transform=ax.get_xaxis_transform(), fontsize=8, color="#555555", va="top")
        ax.set_title(f"{tr} lemniscate", fontsize=10)
        ax.set_xlabel("kf_scale")
        ax.set_ylim(0, 0.65)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("mean tracking error [m]")
    axes[0, -1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.text(0.5, 0.005, "hollow marker = at least one of 16 runs crashed (error > 1 m or z < 0.1 m)",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(prefix + "_lines.png", dpi=130)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
