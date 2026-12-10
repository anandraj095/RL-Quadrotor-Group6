import numpy as np, json, sys, os
def eul(d,c):
    w,x,y,z=[d[:,c[k]] for k in ("qw","qx","qy","qz")]
    yaw=np.degrees(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))
    tilt=np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
    return yaw,tilt
for f in sys.argv[1:]:
    z=np.load(f,allow_pickle=True); d=z["data"]; c={str(n):i for i,n in enumerate(z["columns"])}; m=json.loads(str(z["meta"]))
    yaw,tilt=eul(d,c); tr=d[:,c["track_step"]]>=0; i0=np.argmax(tr); t=d[:,c["t"]]-d[i0,c["t"]]
    idx=np.where(tr)[0]; i1=idx[-1]
    e=np.sqrt(sum((d[:,c[a]]-d[:,c["t"+a]])**2 for a in "xyz"))
    rr=np.hypot(d[:,c["cmd_roll_dps"]],d[:,c["cmd_pitch_dps"]])
    print(f"== {os.path.basename(f)} | {m['result'][:60]}")
    print(f"   yaw start {yaw[i0]:+.0f}  end-track {yaw[i1]:+.0f}  (drift {yaw[i1]-yaw[i0]:+.0f} deg); max yaw-rate cmd {np.abs(d[tr,c['cmd_yaw_dps']]).max():.0f} dps, mean {d[tr,c['cmd_yaw_dps']].mean():+.1f}")
    print(f"   tilt during track: p50 {np.percentile(tilt[tr],50):.0f}, p99 {np.percentile(tilt[tr],99):.0f}, max {tilt[tr].max():.0f} deg; roll/pitch rate cmd p99 {np.percentile(rr[tr],99):.0f} max {rr[tr].max():.0f} dps")
    # last 1.5 s before end of tracking / end of log
    j=np.where((t>t[i1]-1.2)&(np.arange(len(t))<=min(i1+60,len(t)-1)))[0][::10]
    for k in j: print(f"   t={t[k]:6.2f} ph={int(d[k,c['phase']])} err={e[k]:.2f} z={d[k,c['z']]:.2f} tilt={tilt[k]:5.1f} yaw={yaw[k]:+6.0f} v=({d[k,c['vx']]:+.1f},{d[k,c['vy']]:+.1f},{d[k,c['vz']]:+.1f}) a=[{d[k,c['a_roll']]:+.2f} {d[k,c['a_pitch']]:+.2f} {d[k,c['a_yaw']]:+.2f} {d[k,c['a_thrust']]:+.2f}] rates=({d[k,c['cmd_roll_dps']]:+5.0f},{d[k,c['cmd_pitch_dps']]:+5.0f},{d[k,c['cmd_yaw_dps']]:+4.0f}) pwm={d[k,c['cmd_thrust_pwm']]:.0f} age={d[k,c['state_age']]*1000 if d[k,c['state_age']]<5 else d[k,c['state_age']]:.0f}")
