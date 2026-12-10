import numpy as np, json, sys, glob, os
def ang(a): return (a+180)%360-180
for f in sys.argv[1:]:
    z=np.load(f,allow_pickle=True); d=z["data"]; c={str(n):i for i,n in enumerate(z["columns"])}; m=json.loads(str(z["meta"])); cfg=m["cfg"]
    tr=d[:,c["track_step"]]>=0
    if not tr.any(): print(os.path.basename(f), m["result"]); continue
    t=d[tr,c["t"]]; T=t[-1]-t[0]
    exy=np.hypot(d[tr,c["x"]]-d[tr,c["tx"]],d[tr,c["y"]]-d[tr,c["ty"]]); dz=d[tr,c["z"]]-d[tr,c["tz"]]
    pwm=d[tr,c["cmd_thrust_pwm"]]; cap=(pwm>=0.9*65536-50).mean()*100
    yawc=[k for k in c if "yaw" in k]; yd=None
    if yawc:
        y=np.unwrap(np.radians(d[tr,c[yawc[0]]])); yd=np.degrees(y[-1]-y[0])
    age=d[tr,c["state_age_ms"]].max() if "state_age_ms" in c else float('nan')
    vb=[e[2] for e in m["events"] if "battery" in e[2]][:1]
    print(f"{os.path.basename(f)[:30]:30s} S={cfg['thrust_scale']} model={os.path.basename(str(cfg.get('track_model','')))[:18]:18s} trk {T:5.1f}s MED {exy.mean():.3f} z {dz.mean():+.3f}/{dz.min():+.2f} cap {cap:4.1f}% yaw {yd if yd is None else round(yd)} age {age:.0f} | {m['result'][:55]}")
