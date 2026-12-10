import re, json, sys
def parse(path):
    it, out, cur = 0, [], {}
    rx_it = re.compile(r"(\d+)it \[")
    with open(path, errors="ignore") as f:
        data = f.read()
    for line in re.split(r"[\r\n]", data):
        m = rx_it.findall(line)
        if m: it = int(m[-1])
        s = line.strip()
        for key in ("train/stats.tracking_error:", "train/stats.episode_len:", "train/stats.tracking_error_ema:"):
            if s.startswith(key):
                cur[key.split(".")[1][:-1]] = float(s.split()[-1])
        if "tracking_error" in cur and "episode_len" in cur and "tracking_error_ema" in cur:
            out.append((it, -cur["tracking_error"], cur["episode_len"], cur["tracking_error_ema"])); cur = {}
    return out
L = "/home/rl-group6/projects/sf_train/logs/"
runs = {"main_seed0": L + "train_seed0.log", "main_aborted": L + "train_seed0_aborted_iter649.log",
        "A1_nosmooth": L + "abl_A1_nosmooth.log", "A2_offset_t2w130": L + "abl_A2_offset_t2w130.log",
        "A3_dr_t2w30": L + "abl_A3_dr_t2w30.log", "A4_time_actor": L + "abl_A4_time_actor.log",
        "A5_batch2048": L + "abl_A5_batch2048.log"}
res = {k: parse(v) for k, v in runs.items()}
for k, v in res.items():
    print(k, len(v), v[:1], v[-1:])
json.dump(res, open("/home/rl-group6/projects/report_work/curves.json", "w"))
