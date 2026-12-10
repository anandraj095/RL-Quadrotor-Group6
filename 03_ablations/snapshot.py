"""Periodic progress snapshot of the main run and the ablations (CPU only, no GPU).

Every INTERVAL seconds: parse each training log, append a row per run to results/progress.csv
(gives learning curves even if a run is stopped), copy the newest checkpoint to
results/<name>/latest.pt, and rewrite docs/ABLATION_PROGRESS.md.
Usage: python snapshot.py [interval_seconds]   (0 = run once)
"""
import csv, os, re, shutil, sys, time
from datetime import datetime

ROOT = os.path.expanduser("~/projects/sf_train")
LOGS, RES = f"{ROOT}/logs", f"{ROOT}/ablations/results"
RUNS = ["main_seed0", "A1_nosmooth", "A2_offset_t2w130", "A3_dr_t2w30", "A4_time_actor", "A5_batch2048"]
KEYS = ["tracking_error", "tracking_error_ema", "episode_len", "return"]
INTERVAL = int(sys.argv[1]) if len(sys.argv) > 1 else 1800


def tail_text(path, nbytes=4_000_000):
    with open(path, "rb") as f:
        f.seek(0, 2); size = f.tell(); f.seek(max(0, size - nbytes))
        return f.read().decode("utf-8", "replace")


def parse(name):
    log = f"{LOGS}/train_seed0.log" if name == "main_seed0" else f"{LOGS}/abl_{name}.log"
    if not os.path.exists(log):
        return None
    txt = tail_text(log)
    row = {"run": name, "time": datetime.now().strftime("%Y-%m-%d %H:%M")}
    its = re.findall(r"(\d+)it \[", txt)
    row["iteration"] = int(its[-1]) if its else 0
    for k in KEYS:
        m = re.findall(rf"train/stats\.{k}: (\S+)", txt)
        row[k] = float(m[-1]) if m else ""
    if row["tracking_error"] != "":
        row["tracking_error"] = abs(row["tracking_error"])  # logged as a negative reward
    ck = re.findall(r"Save checkpoint to (\S+)", txt)
    # paths are logged relative to SimpleFlight/scripts (the training cwd)
    row["checkpoint"] = os.path.join(f"{ROOT}/SimpleFlight/scripts", ck[-1]) if ck else ""
    return row


def once():
    rows = [r for r in (parse(n) for n in RUNS) if r]
    path = f"{RES}/progress.csv"
    new = not os.path.exists(path)
    os.makedirs(RES, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "run", "iteration", *KEYS, "checkpoint"])
        if new:
            w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["checkpoint"] and os.path.exists(r["checkpoint"]):
            os.makedirs(f"{RES}/{r['run']}", exist_ok=True)
            shutil.copy2(r["checkpoint"], f"{RES}/{r['run']}/latest.pt")
    status = open(f"{RES}/queue_status.txt").read() if os.path.exists(f"{RES}/queue_status.txt") else "(queue not started)\n"
    evals = ""
    for n in RUNS[1:]:
        s = f"{RES}/{n}/eval/summary.txt"
        if os.path.exists(s):
            evals += f"\n**{n}**\n```\n{open(s).read().strip()}\n```\n"
    md = [f"# Ablation progress (auto-generated {rows[0]['time'] if rows else ''}, every {INTERVAL//60} min)\n",
          "Training metrics are the latest logged values (tracking_error in m, from training episodes).",
          "Baseline for A1–A5 = main_seed0 at the same iteration (3,000). Latest checkpoints copied to "
          "`ablations/results/<run>/latest.pt`; full history in `ablations/results/progress.csv`.\n",
          "| run | iteration | tracking_error | ema | episode_len | return |", "|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
        md.append(f"| {r['run']} | {r['iteration']} | " + " | ".join(f(r[k]) for k in KEYS) + " |")
    md += ["\n## Queue status\n```", status.strip(), "```", "\n## Sim evaluation (final checkpoints, 6 trajectories)", evals or "(none yet)"]
    with open(f"{ROOT}/docs/ABLATION_PROGRESS.md", "w") as fh:
        fh.write("\n".join(md) + "\n")


if __name__ == "__main__":
    while True:
        try:
            once()
        except Exception as e:  # never let the snapshot loop die
            print(datetime.now(), "snapshot error:", e, flush=True)
        if INTERVAL <= 0:
            break
        time.sleep(INTERVAL)
