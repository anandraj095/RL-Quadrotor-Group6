"""Timeline of the last seconds before a flight ended: was it the radio, the laptop, or the battery?

    python scripts/diagnose_gap.py                 # newest log in logs/
    python scripts/diagnose_gap.py logs/<file>.npz
"""
import glob
import json
import sys

import numpy as np

f = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("logs/*.npz"))[-1]
z = np.load(f)
c = [str(x) for x in z["columns"]]
d = z["data"]
meta = json.loads(str(z["meta"]))
col = lambda k: d[:, c.index(k)] if k in c else np.full(len(d), np.nan)  # noqa: E731
t, age, ov, thr, zz = col("t"), col("state_age") * 1e3, col("overrun") * 1e3, col("cmd_thrust_pwm"), col("z")
vb = col("vbat")
print(f"{f}\nresult: {meta.get('result')}   radio gaps bridged: {meta.get('radio_gaps')}   rows: {len(d)}")
print(f"whole flight: data age median {np.median(age):.0f} ms, max {age.max():.0f} ms; "
      f"ticks with age > 50 ms: {(age > 50).sum()}; laptop overruns > 20 ms: {(ov > 20).sum()} (max {ov.max():.0f} ms)")
if np.isfinite(vb).any():
    print(f"battery during flight: start {vb[np.isfinite(vb)][0]:.2f} V, min {np.nanmin(vb):.2f} V, "
          f"last {vb[np.isfinite(vb)][-1]:.2f} V")
print("\nlast 2 s (every 10th tick):")
print("   t[s]   age[ms]  laptop_overrun[ms]  thrust_pwm   z[m]   vbat[V]")
for i in range(max(0, len(d) - 200), len(d), 10):
    print(f"{t[i] - t[0]:7.2f} {age[i]:8.0f} {ov[i]:12.1f} {thr[i]:14.0f} {zz[i]:8.2f} {vb[i]:8.2f}")
last_ok = np.where(age < 50)[0]
if len(last_ok):
    i = last_ok[-1]
    print(f"\nlast fresh data at t={t[i] - t[0]:.2f} s: thrust {thr[i]:.0f} PWM, z {zz[i]:.2f} m, vbat {vb[i]:.2f} V")
print("\nreading it:  laptop_overrun large at the gap      -> the LAPTOP stalled (CPU / USB power saving)\n"
      "             overrun ~0, age climbing, vbat ok    -> RADIO link lost (channel, antenna, distance)\n"
      "             thrust near 58982 or vbat < ~3.1 V  -> BATTERY sagged / drone browned out")
